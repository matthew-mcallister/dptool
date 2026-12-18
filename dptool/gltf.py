"""glTF export for Deadly Premonition models."""

from __future__ import annotations

import base64
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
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

from .xmd import MeshData, XMDModel, XMD_UNIT_SCALE

__all__ = [
    "MaterialSpec",
    "convert_xmd_to_gltf",
]

_COMPONENT_FLOAT = 5126
_COMPONENT_UNSIGNED_BYTE = 5121
_COMPONENT_UNSIGNED_SHORT = 5123
_COMPONENT_UNSIGNED_INT = 5125


@dataclass(frozen=True)
class MaterialSpec:
    """Name and external texture URIs for one generated glTF material."""

    name: str
    base_color: str | None = None
    normal: str | None = None
    specular: str | None = None
    emissive: str | None = None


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


def _scaled_matrix(values: Sequence[float]) -> list[float]:
    matrix = [float(value) for value in values]
    matrix[12] *= XMD_UNIT_SCALE
    matrix[13] *= XMD_UNIT_SCALE
    matrix[14] *= XMD_UNIT_SCALE
    return matrix


def _add_mesh_primitives(
    builder: _GLTFBuilder, mesh: MeshData, material_index: int | None
) -> Primitive | None:
    if mesh.triangle_count == 0 or mesh.vertex_count == 0:
        return None

    count = mesh.vertex_count
    attributes = Attributes()

    positions = np.ascontiguousarray(
        mesh.positions * XMD_UNIT_SCALE, dtype="<f4"
    )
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
            alphaMode="BLEND",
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
    check_resources: bool = True,
) -> Path:
    """Convert an XMD model to a self-contained ``.gltf`` file.

    ``textures`` optionally maps texture names (resource stems such as
    ``CPL0111``, ``CPL0111_N``, ``CPL0111_S``) to image URIs to reference from
    the generated materials.  ``materials`` and ``material_map`` allow the
    caller to supply an explicit material list and shape material-ID mapping.
    Each mesh and its node record its LoD index in ``extras.lod``, and mesh
    nodes are grouped under one ``LODn`` node per level.  Geometry and skeleton
    transforms are scaled to metres.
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
    if check_resources:
        base_dir = Path(destination).parent
        for image in images:
            if not image.uri:
                continue
            path = Path(image.uri)
            if not path.is_absolute():
                path = base_dir / path
            if not path.is_file():
                print(
                    f"dptool: warning: referenced resource does not exist: "
                    f"{image.uri}",
                    file=sys.stderr,
                )

    meshes: list[Mesh] = []
    pending_nodes: list[tuple[str, int, bool, int]] = []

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
        meshes.append(
            Mesh(name=mesh_name, primitives=[primitive], extras={"lod": shape.lod})
        )
        pending_nodes.append(
            (
                mesh_name,
                len(meshes) - 1,
                mesh_data.joints is not None and mesh_data.weights is not None,
                shape.lod,
            )
        )

    nodes: list[Node] = []
    roots: list[int] = []
    children: list[list[int]] = [[] for _ in model.bones]

    for index, bone in enumerate(model.bones):
        nodes.append(
            Node(
                name=bone.name or f"bone_{index}",
                matrix=_scaled_matrix(bone.local_matrix),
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
            [_scaled_matrix(bone.inverse_bind_matrix) for bone in model.bones],
            dtype="<f4",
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

    lod_nodes: dict[int, list[int]] = {}
    for name, mesh_index, skinned, lod in pending_nodes:
        nodes.append(
            Node(
                name=name,
                mesh=mesh_index,
                skin=skin_index if skinned and skin_index is not None else None,
                extras={"lod": lod},
            )
        )
        lod_nodes.setdefault(lod, []).append(len(nodes) - 1)
    for lod in sorted(lod_nodes):
        nodes.append(
            Node(
                name=f"LOD{lod}",
                children=lod_nodes[lod],
                extras={"lod": lod},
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
