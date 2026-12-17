"""Convert Deadly Premonition models and textures to standard formats.

Models (``XMD``/``XZP1``) become ``.gltf`` files, and texture packages
(``XPC2``) or loose DDS files become PNG images.
"""

from __future__ import annotations

import base64
import io
import os
import re
import struct
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import LastPNGImagePlugin  # noqa: F401  (registers the LASTPNG save format)
import numpy as np
from PIL import Image

from gltflib import (
    GLTFModel,
    Accessor,
    Asset,
    Attributes,
    Buffer,
    BufferView,
    Image as GLTFImage,
    Material,
    Mesh,
    Node,
    NormalTextureInfo,
    PBRMetallicRoughness,
    Primitive,
    Scene,
    Skin,
    Texture,
    TextureInfo,
)

from .xmd import MeshData, XMDModel, XMDFormatError
from .xpc import XPCArchive, XPCFormatError, XPCResource

__all__ = [
    "ConversionError",
    "MaterialSpec",
    "convert_dds_to_png",
    "convert_paths",
    "convert_xmd_to_gltf",
    "convert_xpc_to_images",
    "decode_dds",
    "dds_to_png",
]

_DDS_MAGIC = b"DDS "
_XMD_MAGICS = (b"XMD2", b"XMD3", b"XZP1")
_XPC_MAGICS = (b"XPC1", b"XPC2")

# LastPNG level 2 is much faster than zlib compression while producing
# smaller PNGs than Pillow's default level 6.
_PNG_LEVEL = 2

_COMPONENT_FLOAT = 5126
_COMPONENT_UNSIGNED_BYTE = 5121
_COMPONENT_UNSIGNED_SHORT = 5123
_COMPONENT_UNSIGNED_INT = 5125


class ConversionError(RuntimeError):
    """Raised when a supported asset cannot be converted."""


@dataclass(frozen=True)
class MaterialSpec:
    """Name and external texture URIs for one generated glTF material."""

    name: str
    base_color: str | None = None
    normal: str | None = None
    specular: str | None = None
    emissive: str | None = None


def decode_dds(data: bytes) -> Image.Image:
    """Decode DDS bytes into a Pillow image."""
    if data[:4] != _DDS_MAGIC:
        raise ConversionError(f"not a DDS image (magic {data[:4]!r})")
    # Some game DDS files carry a bogus header-size field but are otherwise
    # standard headers that Pillow decodes once the size is corrected.
    if len(data) >= 128 and struct.unpack_from("<I", data, 4)[0] != 124:
        patched = bytearray(data)
        struct.pack_into("<I", patched, 4, 124)
        data = bytes(patched)
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.copy()
    except Exception as exc:  # Pillow raises a variety of plugin errors
        raise ConversionError(f"cannot decode DDS image: {exc}") from exc


def dds_to_png(data: bytes) -> bytes:
    """Convert DDS bytes to PNG bytes."""
    image = decode_dds(data)
    out = io.BytesIO()
    image.save(out, format="LASTPNG", level=_PNG_LEVEL)
    return out.getvalue()


def convert_dds_to_png(
    source: str | os.PathLike[str] | bytes, destination: str | os.PathLike[str]
) -> Path:
    """Convert a DDS file or byte string and write a PNG."""
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    png = dds_to_png(bytes(data))
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png)
    return target


# -- glTF writing ---------------------------------------------------------


class _GLTFBuilder:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.buffer_views: list[BufferView] = []
        self.accessors: list[Accessor] = []

    def add_view(self, raw: bytes, target: int | None = None) -> int:
        while len(self.buffer) % 4:
            self.buffer.append(0)
        offset = len(self.buffer)
        self.buffer.extend(raw)
        self.buffer_views.append(
            BufferView(buffer=0, byteOffset=offset, byteLength=len(raw), target=target)
        )
        return len(self.buffer_views) - 1

    def add_accessor(
        self,
        raw: bytes,
        *,
        count: int,
        component_type: int,
        type_name: str,
        normalized: bool | None = None,
        minimum: list[float] | None = None,
        maximum: list[float] | None = None,
        target: int | None = None,
    ) -> int:
        view = self.add_view(raw, target=target)
        accessor = Accessor(
            bufferView=view,
            byteOffset=0,
            componentType=component_type,
            count=count,
            type=type_name,
            normalized=normalized,
            min=minimum,
            max=maximum,
        )
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def _contiguous_bytes(array: np.ndarray, dtype: str) -> bytes:
    return np.ascontiguousarray(array, dtype=dtype).tobytes()


def _add_mesh_primitives(
    builder: _GLTFBuilder, mesh: MeshData, material_index: int | None
) -> Primitive | None:
    if mesh.triangle_count == 0 or mesh.vertex_count == 0:
        return None

    count = mesh.vertex_count
    attributes = Attributes()

    positions = np.ascontiguousarray(mesh.positions, dtype="<f4")
    attributes.POSITION = builder.add_accessor(
        positions.tobytes(),
        count=count,
        component_type=_COMPONENT_FLOAT,
        type_name="VEC3",
        minimum=[float(v) for v in positions.min(axis=0)],
        maximum=[float(v) for v in positions.max(axis=0)],
        target=34962,
    )

    if mesh.normals is not None and np.isfinite(mesh.normals).all():
        attributes.NORMAL = builder.add_accessor(
            _contiguous_bytes(mesh.normals, "<f4"),
            count=count,
            component_type=_COMPONENT_FLOAT,
            type_name="VEC3",
            target=34962,
        )

    if mesh.tangents is not None and np.isfinite(mesh.tangents).all():
        tangent4 = np.empty((count, 4), dtype="<f4")
        tangent4[:, :3] = mesh.tangents
        tangent4[:, 3] = 1.0
        attributes.TANGENT = builder.add_accessor(
            tangent4.tobytes(),
            count=count,
            component_type=_COMPONENT_FLOAT,
            type_name="VEC4",
            target=34962,
        )

    if mesh.uvs is not None:
        attributes.TEXCOORD_0 = builder.add_accessor(
            _contiguous_bytes(mesh.uvs, "<f4"),
            count=count,
            component_type=_COMPONENT_FLOAT,
            type_name="VEC2",
            target=34962,
        )

    if mesh.colors is not None:
        attributes.COLOR_0 = builder.add_accessor(
            _contiguous_bytes(mesh.colors, "u1"),
            count=count,
            component_type=_COMPONENT_UNSIGNED_BYTE,
            type_name="VEC4",
            normalized=True,
            target=34962,
        )

    if mesh.joints is not None and mesh.weights is not None:
        attributes.JOINTS_0 = builder.add_accessor(
            _contiguous_bytes(mesh.joints, "<u2"),
            count=count,
            component_type=_COMPONENT_UNSIGNED_SHORT,
            type_name="VEC4",
            target=34962,
        )
        attributes.WEIGHTS_0 = builder.add_accessor(
            _contiguous_bytes(mesh.weights, "<f4"),
            count=count,
            component_type=_COMPONENT_FLOAT,
            type_name="VEC4",
            target=34962,
        )

    triangles = np.asarray(mesh.indices, dtype=np.uint32).reshape(-1, 3)
    max_index = int(triangles.max()) if triangles.size else 0
    if max_index <= 0xFFFF:
        index_bytes = _contiguous_bytes(triangles, "<u2")
        index_component = _COMPONENT_UNSIGNED_SHORT
    else:
        index_bytes = _contiguous_bytes(triangles, "<u4")
        index_component = _COMPONENT_UNSIGNED_INT
    indices = builder.add_accessor(
        index_bytes,
        count=int(triangles.size),
        component_type=index_component,
        type_name="SCALAR",
        target=34963,
    )

    return Primitive(
        attributes=attributes,
        indices=indices,
        material=material_index,
        mode=4,  # TRIANGLES
    )


def _build_materials(
    model: XMDModel,
    textures: Mapping[str, str] | None,
    material_specs: Sequence[MaterialSpec] | None = None,
) -> tuple[list[Material], list[GLTFImage], list[Texture]]:
    material_list: list[Material] = []
    images: list[GLTFImage] = []
    texture_list: list[Texture] = []
    image_by_uri: dict[str, int] = {}
    texture_by_uri: dict[str, int] = {}

    def texture_index(uri: str) -> int:
        if uri in texture_by_uri:
            return texture_by_uri[uri]
        if uri not in image_by_uri:
            image_by_uri[uri] = len(images)
            images.append(GLTFImage(uri=uri, name=Path(uri).stem))
        texture = Texture(source=image_by_uri[uri], name=Path(uri).stem)
        texture_list.append(texture)
        index = len(texture_list) - 1
        texture_by_uri[uri] = index
        return index

    def make_material(
        name: str,
        diffuse: str | None,
        normal: str | None,
        specular: str | None,
        emissive: str | None,
    ) -> Material:
        pbr = PBRMetallicRoughness(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.8,
        )
        if diffuse:
            pbr.baseColorTexture = TextureInfo(index=texture_index(diffuse))
        material = Material(
            name=name,
            pbrMetallicRoughness=pbr,
            alphaMode="MASK",
            alphaCutoff=0.8,
        )
        if normal:
            material.normalTexture = NormalTextureInfo(index=texture_index(normal))
        if specular:
            material.extensions = {
                "KHR_materials_specular": {
                    "specularColorTexture": {"index": texture_index(specular)}
                }
            }
        if emissive:
            material.emissiveTexture = TextureInfo(index=texture_index(emissive))
            material.emissiveFactor = [1.0, 1.0, 1.0]
        return material

    if material_specs is not None:
        for index, spec in enumerate(material_specs):
            name = spec.name or f"material_{index}"
            material_list.append(
                make_material(
                    name,
                    spec.base_color,
                    spec.normal,
                    spec.specular,
                    spec.emissive,
                )
            )
        return material_list, images, texture_list

    lookup: dict[str, str] = {}
    if textures:
        for key, value in textures.items():
            lookup[str(key).upper()] = os.fspath(value).replace(os.sep, "/")

    for raw_name in model.material_names:
        name = raw_name or f"material_{len(material_list)}"
        diffuse = lookup.get(name.upper())
        normal = lookup.get((name + "_N").upper())
        specular = lookup.get((name + "_S").upper())
        emissive = lookup.get((name + "_E").upper())
        material_list.append(make_material(name, diffuse, normal, specular, emissive))

    return material_list, images, texture_list


def convert_xmd_to_gltf(
    source: XMDModel | str | os.PathLike[str] | bytes,
    destination: str | os.PathLike[str],
    *,
    textures: Mapping[str, str] | None = None,
    materials: Sequence[MaterialSpec] | None = None,
    material_map: Mapping[int, int] | None = None,
    generator: str = "dptool",
) -> Path:
    """Convert an XMD model to a self-contained ``.gltf`` file.

    ``textures`` optionally maps texture names (resource stems such as
    ``CPL0111``, ``CPL0111_N``, ``CPL0111_S``) to image URIs to reference from
    the generated materials.  ``materials`` and ``material_map`` allow the
    caller to supply an explicit material list and shape material-ID mapping.
    """
    if isinstance(source, XMDModel):
        model = source
    elif isinstance(source, (bytes, bytearray)):
        model = XMDModel.from_bytes(bytes(source))
    else:
        model = XMDModel.from_file(source)

    builder = _GLTFBuilder()
    material_list, images, texture_list = _build_materials(
        model, textures, materials
    )

    meshes: list[Mesh] = []
    pending_nodes: list[tuple[str, int, bool]] = []

    for shape in model.shapes:
        mesh_data = model.mesh_data(shape)
        if material_map is not None:
            material_index = (
                material_map.get(shape.material_index)
                if shape.material_index is not None
                else None
            )
        else:
            material_index = model.material_index_for_id(shape.material_index)
        if material_index is not None and not 0 <= material_index < len(material_list):
            material_index = None
        primitive = _add_mesh_primitives(builder, mesh_data, material_index)
        if primitive is None:
            continue
        mesh_name = shape.name or f"shape_{len(meshes)}"
        meshes.append(Mesh(name=mesh_name, primitives=[primitive]))
        pending_nodes.append(
            (
                mesh_name,
                len(meshes) - 1,
                mesh_data.joints is not None and mesh_data.weights is not None,
            )
        )

    nodes: list[Node] = []
    roots: list[int] = []
    children: list[list[int]] = [[] for _ in model.bones]

    for index, bone in enumerate(model.bones):
        nodes.append(
            Node(
                name=bone.name or f"bone_{index}",
                matrix=[float(v) for v in bone.local_matrix],
            )
        )
        if bone.parent is None:
            roots.append(index)
        else:
            children[bone.parent].append(index)
    for index, node in enumerate(nodes):
        if children[index]:
            node.children = children[index]

    skin_index: int | None = None
    skin: Skin | None = None
    if model.bones:
        inverse_binds = np.asarray(
            [bone.inverse_bind_matrix for bone in model.bones], dtype="<f4"
        ).tobytes()
        inverse_accessor = builder.add_accessor(
            inverse_binds,
            count=len(model.bones),
            component_type=_COMPONENT_FLOAT,
            type_name="MAT4",
        )
        skin = Skin(
            name="skeleton",
            inverseBindMatrices=inverse_accessor,
            skeleton=roots[0] if roots else None,
            joints=list(range(len(model.bones))),
        )
        skin_index = 0

    for name, mesh_index, skinned in pending_nodes:
        nodes.append(
            Node(
                name=name,
                mesh=mesh_index,
                skin=skin_index if skinned and skin_index is not None else None,
            )
        )
        roots.append(len(nodes) - 1)

    buffer_bytes = bytes(builder.buffer)
    buffers: list[Buffer] | None = None
    if buffer_bytes:
        encoded = base64.b64encode(buffer_bytes).decode("ascii")
        buffers = [
            Buffer(
                uri=f"data:application/octet-stream;base64,{encoded}",
                byteLength=len(buffer_bytes),
            )
        ]

    gltf_model = GLTFModel(
        asset=Asset(version="2.0", generator=generator),
        scene=0,
        scenes=[Scene(name="Scene", nodes=roots)],
        nodes=nodes or None,
        meshes=meshes or None,
        materials=material_list or None,
        accessors=builder.accessors or None,
        bufferViews=builder.buffer_views or None,
        buffers=buffers,
        skins=[skin] if skin is not None else None,
        textures=texture_list or None,
        images=images or None,
        extensionsUsed=(
            ["KHR_materials_specular"]
            if any(m.extensions for m in material_list)
            else None
        ),
    )

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(gltf_model.to_json(), encoding="utf-8")
    return target


# -- XPC extraction -------------------------------------------------------


def _sanitise_component(value: str) -> str:
    value = re.sub(r"[\\/]", "_", value)
    value = value.replace("\0", "").strip()
    if value in {"", ".", ".."}:
        value = "resource"
    return value


_SLOT_SUFFIXES = {0: "", 1: "_N", 2: "_S", 3: "_E"}


def _resource_output_stem(archive: XPCArchive, resource: XPCResource) -> str:
    if archive.material_count and resource.material_index is not None:
        base = archive.material_names[resource.material_index]
        if not base:
            base = resource.stem or f"material_{resource.material_index}"
        base = _sanitise_component(base)
        if resource.slot is None:
            suffix = ""
        else:
            suffix = _SLOT_SUFFIXES.get(resource.slot, f"_{resource.slot}")
        return base + suffix
    return _sanitise_component(resource.stem or f"resource_{resource.index}")


def _convert_xpc_resource(
    source: Path, resource: XPCResource, target: Path
) -> Path:
    try:
        payload = XPCArchive.from_file(source).read(resource)
    except XPCFormatError as exc:
        raise ConversionError(f"{source}: {exc}") from exc
    target.write_bytes(dds_to_png(payload))
    return target


def _plan_xpc_resources(
    archive: XPCArchive,
    resources: Sequence[XPCResource],
    out_dir: Path,
    used_names: set[str],
    *,
    by_slot: dict[tuple[int, int], Path] | None = None,
    by_stem: dict[str, Path] | None = None,
) -> list[tuple[XPCResource, Path]]:
    jobs: list[tuple[XPCResource, Path]] = []
    for resource in resources:
        try:
            prefix = archive.read_prefix(resource, len(_DDS_MAGIC))
        except XPCFormatError as exc:
            raise ConversionError(str(exc)) from exc
        if prefix != _DDS_MAGIC:
            continue
        stem = _resource_output_stem(archive, resource)
        filename = f"{stem}.png"
        counter = 2
        while filename.lower() in used_names:
            filename = f"{stem}_{counter}.png"
            counter += 1
        used_names.add(filename.lower())

        target = out_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((resource, target))
        if (
            by_slot is not None
            and resource.material_index is not None
            and resource.slot is not None
        ):
            by_slot[(resource.material_index, resource.slot)] = target
        if by_stem is not None:
            by_stem.setdefault(resource.stem, target)
    return jobs


def _write_xpc_resources(
    archive: XPCArchive,
    resources: Sequence[XPCResource],
    out_dir: Path,
    used_names: set[str],
    *,
    by_slot: dict[tuple[int, int], Path] | None = None,
    by_stem: dict[str, Path] | None = None,
) -> list[Path]:
    written: list[Path] = []
    for resource, target in _plan_xpc_resources(
        archive,
        resources,
        out_dir,
        used_names,
        by_slot=by_slot,
        by_stem=by_stem,
    ):
        try:
            payload = archive.read(resource)
        except XPCFormatError as exc:
            raise ConversionError(str(exc)) from exc
        target.write_bytes(dds_to_png(payload))
        written.append(target)
    return written


def _convert_xpc_impl(
    archive: XPCArchive, out_dir: Path
) -> tuple[list[Path], dict[str, Path]]:
    stems: dict[str, Path] = {}
    written = _write_xpc_resources(
        archive, archive.resources, out_dir, set(), by_stem=stems
    )
    return written, stems


def convert_xpc_to_images(
    source: XPCArchive | str | os.PathLike[str] | bytes,
    out_dir: str | os.PathLike[str],
) -> list[Path]:
    """Convert every texture in an XPC package to PNG files in ``out_dir``."""
    if isinstance(source, XPCArchive):
        archive = source
    elif isinstance(source, (bytes, bytearray)):
        archive = XPCArchive.from_bytes(bytes(source))
    else:
        archive = XPCArchive.from_file(source)
    written, _stems = _convert_xpc_impl(archive, Path(out_dir))
    return written


# -- high-level conversion ------------------------------------------------


def _detect_kind(path: Path, data: bytes | None = None) -> str | None:
    if data is None:
        try:
            with open(path, "rb") as handle:
                data = handle.read(4)
        except OSError:
            return None
    magic = data[:4]
    if magic in _XMD_MAGICS:
        return "xmd"
    if magic in _XPC_MAGICS:
        return "xpc"
    if magic == _DDS_MAGIC:
        return "dds"
    return None


@dataclass(frozen=True)
class _XPCMetadata:
    path: Path
    material_names: tuple[str, ...]
    name_set: frozenset[str]
    stem: str
    path_parts: tuple[str, ...]


@dataclass
class _XPCState:
    by_slot: dict[tuple[int, int], Path] = field(default_factory=dict)
    by_stem: dict[str, Path] = field(default_factory=dict)
    blocks: set[int] = field(default_factory=set)
    flat_done: bool = False
    written: list[Path] = field(default_factory=list)


def _common_suffix_len(left: Sequence[str], right: Sequence[str]) -> int:
    count = 0
    for a, b in zip(reversed(left), reversed(right)):
        if a != b:
            break
        count += 1
    return count


def _relative_uri(path: Path, base_dir: Path) -> str:
    return os.path.relpath(path, base_dir).replace(os.sep, "/")


class _Converter:
    def __init__(
        self,
        output_root: Path,
        submit: Callable[..., None],
        xpc_paths: Sequence[Path] = (),
    ) -> None:
        self.output_root = output_root
        self._submit = submit
        self.written: list[Path] = []
        self._seen: set[Path] = set()
        self._xpc_meta: dict[Path, _XPCMetadata] = {}
        self._material_name_index: dict[str, list[Path]] = {}
        self._xpc_state: dict[tuple[Path, Path], _XPCState] = {}
        self._xpc_archives: dict[Path, XPCArchive] = {}
        self._used_names: dict[Path, set[str]] = {}
        self._source_out_dirs: dict[Path, Path] = {}
        self._dir_files: dict[Path, list[Path]] = {}
        for path in xpc_paths:
            self._index_xpc(path)

    def _record(self, path: Path) -> None:
        key = path.resolve()
        if key not in self._seen:
            self._seen.add(key)
            self.written.append(path)

    def register_source_output(self, source: Path, out_dir: Path) -> None:
        self._source_out_dirs[source.resolve()] = out_dir

    def _index_xpc(self, path: Path) -> _XPCMetadata | None:
        try:
            resolved = path.resolve()
        except OSError:
            return None
        meta = self._xpc_meta.get(resolved)
        if meta is not None:
            return meta
        try:
            names = XPCArchive.read_material_names(resolved)
        except (OSError, XPCFormatError):
            return None
        upper_names = frozenset(name.upper() for name in names if name)
        meta = _XPCMetadata(
            path=resolved,
            material_names=tuple(names),
            name_set=upper_names,
            stem=resolved.stem.lower(),
            path_parts=tuple(part.lower() for part in resolved.with_suffix("").parts),
        )
        self._xpc_meta[resolved] = meta
        for name in upper_names:
            self._material_name_index.setdefault(name, []).append(resolved)
        return meta

    def _used_names_for(self, out_dir: Path) -> set[str]:
        return self._used_names.setdefault(out_dir.resolve(), set())

    def _state_for(self, xpc_path: Path, out_dir: Path) -> _XPCState:
        key = (xpc_path.resolve(), out_dir.resolve())
        state = self._xpc_state.get(key)
        if state is None:
            state = _XPCState()
            self._xpc_state[key] = state
        return state

    def _archive_for(self, xpc_path: Path) -> XPCArchive:
        key = xpc_path.resolve()
        archive = self._xpc_archives.get(key)
        if archive is None:
            archive = XPCArchive.from_file(key)
            self._xpc_archives[key] = archive
        return archive

    def _ensure_xpc(
        self, xpc_path: Path, out_dir: Path, blocks: set[int] | None
    ) -> _XPCState:
        state = self._state_for(xpc_path, out_dir)
        if state.flat_done:
            return state
        if blocks is not None and blocks <= state.blocks:
            return state

        archive = self._archive_for(xpc_path)
        partial = bool(archive.material_count and archive.slots_per_material)
        if partial:
            if blocks is None:
                todo = set(range(archive.material_count))
            else:
                todo = set(blocks)
            todo &= set(range(archive.material_count))
            todo -= state.blocks
            if not todo:
                return state
            resources = [
                resource
                for resource in archive.resources
                if resource.material_index in todo
            ]
        else:
            resources = archive.resources

        jobs = _plan_xpc_resources(
            archive,
            resources,
            out_dir,
            self._used_names_for(out_dir),
            by_slot=state.by_slot,
            by_stem=state.by_stem,
        )
        if partial:
            state.blocks |= todo
        else:
            state.flat_done = True
        for resource, target in jobs:
            self._submit(_convert_xpc_resource, xpc_path, resource, target)
            state.written.append(target)
            self._record(target)
        return state

    def _files_in(self, directory: Path) -> list[Path]:
        files = self._dir_files.get(directory)
        if files is None:
            try:
                with os.scandir(directory) as entries:
                    files = [Path(entry.path) for entry in entries if entry.is_file()]
            except OSError:
                files = []
            self._dir_files[directory] = files
        return files

    def _select_xpc(self, source: Path, model: XMDModel) -> Path | None:
        stem = source.stem.upper()
        entries = self._files_in(source.parent)
        for entry in entries:
            if entry.suffix.lower() == ".xpc" and entry.stem.upper() == stem:
                resolved = entry.resolve()
                self._index_xpc(resolved)
                return resolved

        names = {name.upper() for name in model.material_names if name}
        if not names:
            return None

        candidates: set[Path] = set()
        for entry in entries:
            if entry.suffix.lower() == ".xpc":
                resolved = entry.resolve()
                if self._index_xpc(resolved) is not None:
                    candidates.add(resolved)
        for name in names:
            candidates.update(self._material_name_index.get(name, ()))

        source_parts = tuple(
            part.lower() for part in source.resolve().with_suffix("").parts
        )
        source_stem = source.stem.lower()
        best: Path | None = None
        best_key: tuple[int, bool, int] | None = None
        for path in sorted(candidates):
            meta = self._xpc_meta.get(path)
            if meta is None:
                continue
            overlap = len(names & meta.name_set)
            if overlap == 0:
                continue
            key = (
                overlap,
                meta.stem == source_stem,
                _common_suffix_len(source_parts, meta.path_parts),
            )
            if best_key is None or key > best_key:
                best_key = key
                best = path
        return best

    def _local_material_name(self, model: XMDModel, material_id: int) -> str:
        index = model.material_index_for_id(material_id)
        if index is not None and 0 <= index < len(model.material_names):
            name = model.material_names[index]
            if name:
                return name
        return f"material_{material_id}"

    def convert_xpc(
        self, source: Path, out_dir: Path
    ) -> tuple[list[Path], dict[str, Path]]:
        state = self._ensure_xpc(source, out_dir, blocks=None)
        return state.written, state.by_stem

    def convert_xmd(
        self, source: Path, out_dir: Path, destination: Path | None = None
    ) -> Path:
        model = XMDModel.from_file(source)
        target = destination or (out_dir / f"{source.stem}.gltf")
        textures: dict[str, str] = {}
        material_specs: Sequence[MaterialSpec] | None = None
        material_map: dict[int, int] | None = None

        xpc_path = self._select_xpc(source, model)
        if xpc_path is not None:
            meta = self._xpc_meta.get(xpc_path) or self._index_xpc(xpc_path)
            material_count = len(meta.material_names) if meta is not None else 0
            xpc_out_dir = self._source_out_dirs.get(xpc_path, out_dir)
            if material_count > 0 and meta is not None:
                used_ids = sorted(
                    {
                        shape.material_index
                        for shape in model.shapes
                        if shape.material_index is not None
                    }
                )
                if used_ids:
                    needed_blocks = {
                        material_id
                        for material_id in used_ids
                        if material_id < material_count
                    }
                    state = self._state_for(xpc_path, xpc_out_dir)
                    if needed_blocks:
                        state = self._ensure_xpc(
                            xpc_path, xpc_out_dir, blocks=needed_blocks
                        )
                    specs: list[MaterialSpec] = []
                    mapping: dict[int, int] = {}
                    for material_id in used_ids:
                        raw_name = (
                            meta.material_names[material_id]
                            if material_id < material_count
                            else ""
                        )
                        name = raw_name or self._local_material_name(
                            model, material_id
                        )
                        base = state.by_slot.get((material_id, 0))
                        normal = state.by_slot.get((material_id, 1))
                        specular = state.by_slot.get((material_id, 2))
                        emissive = state.by_slot.get((material_id, 3))
                        specs.append(
                            MaterialSpec(
                                name=name,
                                base_color=(
                                    _relative_uri(base, target.parent)
                                    if base is not None
                                    else None
                                ),
                                normal=(
                                    _relative_uri(normal, target.parent)
                                    if normal is not None
                                    else None
                                ),
                                specular=(
                                    _relative_uri(specular, target.parent)
                                    if specular is not None
                                    else None
                                ),
                                emissive=(
                                    _relative_uri(emissive, target.parent)
                                    if emissive is not None
                                    else None
                                ),
                            )
                        )
                        mapping[material_id] = len(specs) - 1
                    material_specs = specs
                    material_map = mapping
            else:
                state = self._ensure_xpc(xpc_path, xpc_out_dir, blocks=None)
                for stem, path in state.by_stem.items():
                    textures[stem] = _relative_uri(path, target.parent)

        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(
            convert_xmd_to_gltf,
            source,
            target,
            textures=textures or None,
            materials=material_specs,
            material_map=material_map,
        )
        self._record(target)
        return target

    def convert_dds(self, source: Path, out_dir: Path, destination: Path | None = None) -> Path:
        target = destination or (out_dir / f"{_sanitise_component(source.stem)}.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(convert_dds_to_png, source, target)
        self._record(target)
        return target

    def convert_file(self, source: Path, out_dir: Path, *, destination: Path | None = None) -> Path:
        kind = _detect_kind(source)
        if kind == "xmd":
            return self.convert_xmd(source, out_dir, destination)
        if kind == "xpc":
            self.convert_xpc(source, out_dir)
            return out_dir
        if kind == "dds":
            return self.convert_dds(source, out_dir, destination)
        raise ConversionError(f"{source}: unsupported file format")


class _TaskPool:
    def __init__(
        self,
        executor: ProcessPoolExecutor,
        max_pending: int,
        on_done: Callable[[Path], None] | None = None,
    ) -> None:
        self._executor = executor
        self._max_pending = max_pending
        self._on_done = on_done
        self._pending: set[Future] = set()

    def submit(
        self, fn: Callable[..., Path], *args: object, **kwargs: object
    ) -> None:
        self._collect_done()
        while len(self._pending) >= self._max_pending:
            self._wait_one()
        self._pending.add(self._executor.submit(fn, *args, **kwargs))

    def _finish(self, future: Future) -> None:
        self._pending.discard(future)
        path = future.result()
        if self._on_done is not None:
            self._on_done(path)

    def _collect_done(self) -> None:
        for future in [future for future in self._pending if future.done()]:
            self._finish(future)

    def _wait_one(self) -> None:
        done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
        for future in done:
            self._finish(future)

    def wait(self) -> None:
        while self._pending:
            self._collect_done()
            if self._pending:
                self._wait_one()

    def cancel(self) -> None:
        for future in self._pending:
            future.cancel()
        self._pending.clear()


def convert_paths(
    inputs: Sequence[str | os.PathLike[str]],
    output: str | os.PathLike[str],
    *,
    on_file: Callable[[Path], None] | None = None,
    jobs: int | None = None,
) -> list[Path]:
    """Convert files or directories into ``output``.

    Directories are processed recursively.  Models become ``.gltf`` files and
    textures become PNG files; the output tree mirrors the input tree.
    ``on_file`` is called with each output path as it is written.
    """
    if jobs is None:
        workers = os.cpu_count() or 1
    elif jobs < 1:
        raise ValueError("jobs must be at least 1")
    else:
        workers = jobs

    input_paths = [Path(item) for item in inputs]
    output_path = Path(output)

    directory_mode = output_path.is_dir() or not output_path.suffix
    if any(path.is_dir() for path in input_paths):
        directory_mode = True

    single_file_output: Path | None = None
    expanded_files: list[tuple[Path, Path]] = []  # (source, relative parent)

    for item in input_paths:
        if not item.exists():
            raise ConversionError(f"no such file or directory: {item}")
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if not child.is_file():
                    continue
                if child.suffix.upper() not in {".XMD", ".XPC", ".DDS"} and _detect_kind(child) is None:
                    continue
                expanded_files.append((child, child.relative_to(item).parent))
        else:
            expanded_files.append((item, Path()))

    if not expanded_files:
        raise ConversionError("no convertible files found")

    if len(expanded_files) == 1 and not directory_mode:
        source = expanded_files[0][0]
        kind = _detect_kind(source)
        suffix = output_path.suffix.lower()
        if kind == "xmd" and suffix == ".gltf":
            single_file_output = output_path
        elif kind == "dds" and suffix == ".png":
            single_file_output = output_path

    xpc_paths = [
        source
        for source, _relative_parent in expanded_files
        if source.suffix.lower() == ".xpc" or _detect_kind(source) == "xpc"
    ]
    reported: set[Path] = set()

    def report(path: Path) -> None:
        if on_file is not None and path not in reported:
            reported.add(path)
            on_file(path)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        pool = _TaskPool(executor, max(4, workers * 2), on_done=report)
        converter = _Converter(output_path, pool.submit, xpc_paths=xpc_paths)
        try:
            if single_file_output is not None:
                single_file_output.parent.mkdir(parents=True, exist_ok=True)
                if expanded_files:
                    converter.register_source_output(
                        expanded_files[0][0], single_file_output.parent
                    )
            else:
                output_path.mkdir(parents=True, exist_ok=True)
                for source, relative_parent in expanded_files:
                    converter.register_source_output(
                        source, output_path / relative_parent
                    )

            for source, relative_parent in expanded_files:
                destination = (
                    single_file_output
                    if single_file_output is not None and len(expanded_files) == 1
                    else None
                )
                if destination is not None:
                    converter.convert_file(
                        source, destination.parent, destination=destination
                    )
                else:
                    out_dir = output_path / relative_parent
                    converter.convert_file(source, out_dir, destination=None)

            pool.wait()
        except BaseException:
            pool.cancel()
            raise

    return converter.written
