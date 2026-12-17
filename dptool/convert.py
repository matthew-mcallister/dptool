"""Convert Deadly Premonition models and textures to standard formats.

Models (``XMD``/``XZP1``) become ``.gltf`` files, and texture packages
(``XPC2``) or loose DDS files become PNG images.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from gltflib import (
    GLTF,
    GLTFModel,
    Accessor,
    Asset,
    Attributes,
    Base64Resource,
    Buffer,
    BufferView,
    ExternalResource,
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
from .xpc import XPCArchive, XPCFormatError

__all__ = [
    "ConversionError",
    "convert_dds_to_png",
    "convert_paths",
    "convert_xmd_to_gltf",
    "convert_xpc_to_images",
    "decode_dds",
    "dds_to_png",
]

_DDS_MAGIC = b"DDS "
_XMD_MAGICS = (b"XMD3", b"XZP1")
_XPC_MAGIC = b"XPC2"

_COMPONENT_FLOAT = 5126
_COMPONENT_UNSIGNED_BYTE = 5121
_COMPONENT_UNSIGNED_SHORT = 5123
_COMPONENT_UNSIGNED_INT = 5125


class ConversionError(RuntimeError):
    """Raised when a supported asset cannot be converted."""


def decode_dds(data: bytes) -> Image.Image:
    """Decode DDS bytes into a Pillow image."""
    if data[:4] != _DDS_MAGIC:
        raise ConversionError(f"not a DDS image (magic {data[:4]!r})")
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
    image.save(out, format="PNG")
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
    model: XMDModel, textures: Mapping[str, str] | None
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

    lookup: dict[str, str] = {}
    if textures:
        for key, value in textures.items():
            lookup[str(key).upper()] = os.fspath(value).replace(os.sep, "/")

    for raw_name in model.material_names:
        name = raw_name or f"material_{len(material_list)}"
        diffuse = lookup.get(name.upper())
        normal = lookup.get((name + "_N").upper())
        emissive = lookup.get((name + "_E").upper())

        pbr = PBRMetallicRoughness(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.8,
        )
        if diffuse:
            pbr.baseColorTexture = TextureInfo(index=texture_index(diffuse))

        material = Material(name=name, pbrMetallicRoughness=pbr)
        if normal:
            material.normalTexture = NormalTextureInfo(index=texture_index(normal))
        if emissive:
            material.emissiveTexture = TextureInfo(index=texture_index(emissive))
            material.emissiveFactor = [1.0, 1.0, 1.0]
        material_list.append(material)

    return material_list, images, texture_list


def convert_xmd_to_gltf(
    source: XMDModel | str | os.PathLike[str] | bytes,
    destination: str | os.PathLike[str],
    *,
    textures: Mapping[str, str] | None = None,
    generator: str = "dptool",
) -> Path:
    """Convert an XMD model to a self-contained ``.gltf`` file.

    ``textures`` optionally maps texture names (resource stems such as
    ``CPL0111``, ``CPL0111_N``, ``CPL0111_S``) to image URIs to reference from
    the generated materials.
    """
    if isinstance(source, XMDModel):
        model = source
    elif isinstance(source, (bytes, bytearray)):
        model = XMDModel.from_bytes(bytes(source))
    else:
        model = XMDModel.from_file(source)

    builder = _GLTFBuilder()
    materials, images, texture_list = _build_materials(model, textures)

    meshes: list[Mesh] = []
    pending_nodes: list[tuple[str, int, bool]] = []

    for shape in model.shapes:
        mesh_data = model.mesh_data(shape)
        material_index = (
            shape.material_index
            if shape.material_index is not None
            and shape.material_index < len(materials)
            else None
        )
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
    resources = []
    if buffer_bytes:
        resource = Base64Resource(buffer_bytes)
        buffers = [Buffer(uri=resource.uri, byteLength=len(buffer_bytes))]
        resources.append(resource)
    for image in images:
        if image.uri:
            resources.append(ExternalResource(image.uri))

    gltf_model = GLTFModel(
        asset=Asset(version="2.0", generator=generator),
        scene=0,
        scenes=[Scene(name="Scene", nodes=roots)],
        nodes=nodes or None,
        meshes=meshes or None,
        materials=materials or None,
        accessors=builder.accessors or None,
        bufferViews=builder.buffer_views or None,
        buffers=buffers,
        skins=[skin] if skin is not None else None,
        textures=texture_list or None,
        images=images or None,
    )

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    gltf = GLTF(model=gltf_model, resources=resources)
    gltf.export_gltf(str(target))
    return target


# -- XPC extraction -------------------------------------------------------


def _sanitise_component(value: str) -> str:
    value = re.sub(r"[\\/]", "_", value)
    value = value.replace("\0", "").strip()
    if value in {"", ".", ".."}:
        value = "resource"
    return value


def _convert_xpc_impl(
    archive: XPCArchive, out_dir: Path
) -> tuple[list[Path], dict[str, Path]]:
    written: list[Path] = []
    stems: dict[str, Path] = {}
    used_names: set[str] = set()

    for resource in archive.resources:
        try:
            payload = archive.read(resource)
        except XPCFormatError as exc:
            raise ConversionError(str(exc)) from exc
        if payload[:4] != _DDS_MAGIC:
            continue
        stem = _sanitise_component(resource.stem or f"resource_{resource.index}")
        filename = f"{stem}.png"
        counter = 2
        while filename.lower() in used_names:
            filename = f"{stem}_{counter}.png"
            counter += 1
        used_names.add(filename.lower())

        target = out_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(dds_to_png(payload))
        written.append(target)
        stems.setdefault(resource.stem, target)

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


def _find_sibling_xpc(source: Path) -> Path | None:
    stem = source.stem.upper()
    try:
        entries = list(source.parent.iterdir())
    except OSError:
        return None
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() == ".xpc" and entry.stem.upper() == stem:
            return entry
    return None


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
    if magic == _XPC_MAGIC:
        return "xpc"
    if magic == _DDS_MAGIC:
        return "dds"
    return None


class _Converter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.written: list[Path] = []
        self._seen: set[Path] = set()
        self._xpc_cache: dict[Path, tuple[list[Path], dict[str, Path]]] = {}

    def _record(self, path: Path) -> None:
        key = path.resolve()
        if key not in self._seen:
            self._seen.add(key)
            self.written.append(path)

    def convert_xpc(self, source: Path, out_dir: Path) -> tuple[list[Path], dict[str, Path]]:
        key = source.resolve()
        if key in self._xpc_cache:
            return self._xpc_cache[key]
        archive = XPCArchive.from_file(source)
        written, stems = _convert_xpc_impl(archive, out_dir)
        for path in written:
            self._record(path)
        self._xpc_cache[key] = (written, stems)
        return written, stems

    def convert_xmd(self, source: Path, out_dir: Path, destination: Path | None = None) -> Path:
        model = XMDModel.from_file(source)
        target = destination or (out_dir / f"{source.stem}.gltf")
        textures: dict[str, str] = {}
        sibling = _find_sibling_xpc(source)
        if sibling is not None:
            _written, stems = self.convert_xpc(sibling, out_dir)
            for stem, path in stems.items():
                relative = os.path.relpath(path, target.parent)
                textures[stem] = relative.replace(os.sep, "/")
        convert_xmd_to_gltf(model, target, textures=textures or None)
        self._record(target)
        return target

    def convert_dds(self, source: Path, out_dir: Path, destination: Path | None = None) -> Path:
        target = destination or (out_dir / f"{_sanitise_component(source.stem)}.png")
        convert_dds_to_png(source, target)
        self._record(target)
        return target

    def convert_file(self, source: Path, out_dir: Path, *, destination: Path | None = None) -> Path:
        data = source.read_bytes()
        kind = _detect_kind(source, data)
        if kind == "xmd":
            return self.convert_xmd(source, out_dir, destination)
        if kind == "xpc":
            self.convert_xpc(source, out_dir)
            return out_dir
        if kind == "dds":
            return self.convert_dds(source, out_dir, destination)
        raise ConversionError(f"{source}: unsupported file format")


def convert_paths(
    inputs: Sequence[str | os.PathLike[str]],
    output: str | os.PathLike[str],
    *,
    on_file: Callable[[Path], None] | None = None,
) -> list[Path]:
    """Convert files or directories into ``output``.

    Directories are processed recursively.  Models become ``.gltf`` files and
    textures become PNG files; the output tree mirrors the input tree.
    """
    input_paths = [Path(item) for item in inputs]
    output_path = Path(output)
    converter = _Converter(output_path)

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

    if single_file_output is not None:
        single_file_output.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path.mkdir(parents=True, exist_ok=True)

    for source, relative_parent in expanded_files:
        destination = (
            single_file_output
            if single_file_output is not None and len(expanded_files) == 1
            else None
        )
        if destination is not None:
            converter.convert_file(source, destination.parent, destination=destination)
        else:
            out_dir = output_path / relative_parent
            converter.convert_file(source, out_dir, destination=None)

    if on_file is not None:
        for path in converter.written:
            on_file(path)
    return converter.written
