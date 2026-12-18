"""Tests for XMD/XPC parsing and the ``dptool convert`` command."""

from __future__ import annotations

import base64
import io
import json
import struct
import zlib
from pathlib import Path

import pytest
from PIL import Image

from dptool import (
    ConversionError,
    ConversionSettings,
    ModelOutputFormat,
    XMDBone,
    XMDFormatError,
    XMDModel,
    XPCArchive,
    XPCFormatError,
    convert_paths,
    convert_xmd_to_blend,
    convert_xmd_to_gltf,
    convert_xpc_to_images,
    decode_dds,
    dds_to_png,
    parse_xmd,
    parse_xpc,
)
from dptool.cli import main


def make_dds(width: int = 2, height: int = 2) -> bytes:
    pixels = [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 255, 255)]
    pixel_data = bytearray()
    for r, g, b, a in (pixels * ((width * height + 3) // 4))[: width * height]:
        pixel_data += bytes([b, g, r, a])
    header = bytearray(128)
    header[0:4] = b"DDS "
    struct.pack_into("<I", header, 4, 124)
    struct.pack_into("<I", header, 8, 0x1007)
    struct.pack_into("<I", header, 12, height)
    struct.pack_into("<I", header, 16, width)
    struct.pack_into("<I", header, 20, width * 4)
    struct.pack_into("<I", header, 76, 32)
    struct.pack_into("<I", header, 80, 0x41)
    struct.pack_into("<I", header, 88, 32)
    struct.pack_into("<I", header, 92, 0x00FF0000)
    struct.pack_into("<I", header, 96, 0x0000FF00)
    struct.pack_into("<I", header, 100, 0x000000FF)
    struct.pack_into("<I", header, 104, 0xFF000000)
    struct.pack_into("<I", header, 108, 0x1000)
    return bytes(header) + bytes(pixel_data)


def make_xpc(resources: list[tuple[str, bytes, bool]]) -> bytes:
    definition_offset = 64
    data_offset = definition_offset + len(resources) * 32
    definitions = bytearray()
    payloads = bytearray()
    for name, data, compressed in resources:
        encoded = zlib.compress(data) if compressed else data
        name_bytes = name.encode("cp932")[:16].ljust(16, b"\0")
        offset = data_offset + len(payloads)
        definitions += name_bytes
        definitions += struct.pack(
            "<IIHHI", offset if encoded else 0, len(encoded), 3, int(compressed), 0
        )
        if encoded:
            payloads += encoded
    total_size = definition_offset + len(definitions) + len(payloads)
    header = bytearray(definition_offset)
    header[0:4] = b"XPC2"
    struct.pack_into("<I", header, 4, total_size)
    struct.pack_into("<H", header, 8, len(resources))
    struct.pack_into("<I", header, 32, definition_offset)
    struct.pack_into("<I", header, 36, definition_offset + len(definitions))
    return bytes(header) + bytes(definitions) + bytes(payloads)



def make_xpc_materials(
    blocks: list[list[tuple[str, bytes, bool]]], *, slots: int = 5
) -> bytes:
    material_count = len(blocks)
    definition_offset = 64
    data_offset = definition_offset + material_count * slots * 32
    definitions = bytearray(material_count * slots * 32)
    payloads = bytearray()
    resource_count = 0
    for block, resources in enumerate(blocks):
        for slot, (name, data, compressed) in enumerate(resources):
            if not name:
                continue
            encoded = zlib.compress(data) if compressed else data
            entry = definition_offset + (block * slots + slot) * 32
            definitions[entry - definition_offset : entry - definition_offset + 16] = name.encode(
                "cp932"
            )[:16].ljust(16, b"\0")
            offset = data_offset + len(payloads)
            struct.pack_into(
                "<IIHHI",
                definitions,
                entry - definition_offset + 16,
                offset if encoded else 0,
                len(encoded),
                3,
                int(compressed),
                0,
            )
            payloads += encoded
            resource_count += 1
    total_size = data_offset + len(payloads)
    header = bytearray(definition_offset)
    header[0:4] = b"XPC2"
    struct.pack_into("<I", header, 4, total_size)
    struct.pack_into("<HHH", header, 8, resource_count, material_count, slots)
    struct.pack_into("<II", header, 32, definition_offset, data_offset)
    return bytes(header) + bytes(definitions) + bytes(payloads)


def make_xpc1(resources: list[tuple[str, bytes]]) -> bytes:
    slots = 4
    material_count = len(resources)
    definition_offset = 48
    data_offset = definition_offset + material_count * slots * 32
    definitions = bytearray(material_count * slots * 32)
    payloads = bytearray()
    for block, (name, data) in enumerate(resources):
        for slot in range(slots):
            entry = (block * slots + slot) * 32
            if slot == 0:
                definitions[entry : entry + 16] = name.encode("cp932")[:16].ljust(
                    16, b"\0"
                )
            elif slot not in (2, 3):
                continue
            offset = data_offset + len(payloads)
            struct.pack_into(
                "<IIHHI", definitions, entry + 16, offset, len(data), 0, 0, 0
            )
            payloads += data
    total_size = data_offset + len(payloads)
    header = bytearray(definition_offset)
    header[0:4] = b"XPC1"
    struct.pack_into("<I", header, 4, total_size)
    struct.pack_into("<HH", header, 8, material_count, slots)
    struct.pack_into("<II", header, 32, definition_offset, data_offset)
    return bytes(header) + bytes(definitions) + bytes(payloads)


def _pack_name(name: str, width: int) -> bytes:
    return name.encode("cp932")[:width].ljust(width, b"\0")


def make_xmd(
    *,
    layout: str = "half20",
    compressed: bool = False,
    material_name: str = "MAT",
    material_names: list[str] | None = None,
    shape_name: str = "TRI",
    material_id: int = 0,
    lods: list[int] | None = None,
) -> bytes:
    names = material_names if material_names is not None else [material_name]
    element_stride = {"half20": 20, "float24": 24, "float20": 20}[layout]
    if layout == "half20":
        element = bytearray()
        for x, y, z, u, v, joint in (
            (0.0, 0.0, 0.0, 0.0, 0.0, 1),
            (1.0, 0.0, 0.0, 1.0, 0.0, 0),
            (0.0, 1.0, 0.0, 0.0, 1.0, 0),
            (1.0, 1.0, 0.0, 1.0, 1.0, 1),
        ):
            element += struct.pack("<3e", x, y, z)
            element += b"\0\0"
            element += struct.pack("<2e", u, v)
            element += bytes([joint, 0, 0, 0, 100, 0, 0, 0])
    else:
        element = bytearray()
        for x, y, z, u, v, joint in (
            (0.0, 0.0, 0.0, 0.0, 0.0, 1),
            (1.0, 0.0, 0.0, 1.0, 0.0, 0),
            (0.0, 1.0, 0.0, 0.0, 1.0, 0),
            (1.0, 1.0, 0.0, 1.0, 1.0, 1),
        ):
            element += struct.pack("<3f", x, y, z)
            element += struct.pack("<2e", u, v)
            if layout == "float24":
                element += bytes([joint, 0, 0, 0, 100, 0, 0, 0])
            else:
                element += bytes([joint, 0, 0, 0])

    indices = struct.pack("<4H", 0, 1, 2, 3)

    normal_skin = bytearray()
    for _ in range(4):
        normal_skin += struct.pack("<3e", 0.0, 0.0, 1.0)
        normal_skin += struct.pack("<3e", 1.0, 0.0, 0.0)

    materials = b"".join(_pack_name(name, 16) for name in names)

    bones = bytearray()
    identity = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    local_child = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 2.0, 0.0, 1.0,
    )
    inv_child = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, -2.0, 0.0, 1.0,
    )
    for name, parent, local, inverse in (
        ("M_ROOT", 0xFF, identity, identity),
        ("M_CHILD", 0, local_child, inv_child),
    ):
        bones += _pack_name(name, 15) + bytes([parent])
        bones += struct.pack("<16f", *local)
        bones += struct.pack("<16f", *inverse)

    lod_values = lods if lods is not None else [0]
    shape_table = bytearray()
    for index, lod in enumerate(lod_values):
        shape = bytearray(80)
        name = shape_name if len(lod_values) == 1 else f"{shape_name}{index}"
        shape[0:14] = _pack_name(name, 14)
        struct.pack_into("<HhhI", shape, 14, material_id, -1, 1, lod << 12)
        struct.pack_into("<7f", shape, 24, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 1.0)
        struct.pack_into("<5I", shape, 52, 4, 4, 0, 0, 0x100)
        shape_table += shape

    palette = bytearray(80)
    struct.pack_into("<HH", palette, 0, 0, 2)
    palette[4] = 0
    palette[5] = 1
    palette[6:80] = b"\xff" * 74

    sections = [
        materials,
        bytes(bones),
        bytes(shape_table),
        bytes(palette),
        indices,
        bytes(element),
        bytes(normal_skin),
    ]
    offsets = []
    cursor = 172
    for section in sections:
        offsets.append(cursor)
        cursor += len(section)
    (
        material_offset,
        bone_offset,
        shape_offset,
        palette_offset,
        index_base,
        element_base,
        normal_skin_base,
    ) = offsets

    header = bytearray(172)
    header[0:4] = b"XMD3"
    struct.pack_into("<II", header, 4, cursor, 4)
    struct.pack_into("<I", header, 12, 4)
    struct.pack_into("<HH", header, 40, len(names), 2)
    struct.pack_into("<I", header, 44, len(lod_values))
    header[52] = 0 if layout == "float20" else 1
    header[57] = element_stride
    header[58] = 12
    struct.pack_into("<H", header, 90, 1)
    struct.pack_into("<I", header, 92, 2)
    struct.pack_into("<III", header, 100, material_offset, bone_offset, shape_offset)
    struct.pack_into("<III", header, 140, index_base, element_base, normal_skin_base)
    struct.pack_into("<I", header, 168, palette_offset)

    payload = bytes(header) + b"".join(sections)
    if not compressed:
        return payload

    compressed_payload = zlib.compress(payload)
    wrapper = bytearray(16)
    wrapper[0:4] = b"XZP1"
    struct.pack_into("<III", wrapper, 4, 16 + len(compressed_payload), len(compressed_payload), len(payload))
    return bytes(wrapper) + compressed_payload


def _decode_gltf_buffer(gltf_data: dict) -> bytes:
    uri = gltf_data["buffers"][0]["uri"]
    assert uri.startswith("data:")
    return base64.b64decode(uri.split(",", 1)[1])


# -- XMD ------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["half20", "float24", "float20"])
def test_parse_xmd_layouts(layout: str) -> None:
    model = parse_xmd(make_xmd(layout=layout))
    assert model.vertex_layout == layout
    assert [bone.name for bone in model.bones] == ["M_ROOT", "M_CHILD"]
    assert model.bones[0].parent is None
    assert model.bones[1].parent == 0
    assert model.material_names == ["MAT"]
    shape = model.shapes[0]
    assert shape.name == "TRI"
    assert shape.material_index == 0
    assert shape.palette_index == 0

    mesh = model.mesh_data(shape)
    assert mesh.vertex_count == 4
    assert mesh.triangle_count == 2
    assert mesh.positions.tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    assert mesh.uvs.tolist() == [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    assert mesh.normals is not None
    assert mesh.normals[0].tolist() == [0.0, 0.0, 1.0]
    assert mesh.tangents is not None
    assert mesh.tangents[0].tolist() == [1.0, 0.0, 0.0]
    assert mesh.colors is None
    assert mesh.joints is not None
    assert mesh.weights is not None
    assert mesh.joints[:, 0].tolist() == [1, 0, 0, 1]
    assert mesh.weights[:, 0].tolist() == [1.0, 1.0, 1.0, 1.0]
    # triangle strip (0, 1, 2, 3) becomes (0, 1, 2) and (2, 1, 3)
    assert mesh.indices.tolist() == [[0, 1, 2], [2, 1, 3]]


def test_parse_xmd_compressed_wrapper() -> None:
    model = parse_xmd(make_xmd(compressed=True))
    mesh = model.mesh_data(0)
    assert mesh.positions[1].tolist() == [1.0, 0.0, 0.0]


def test_parse_xmd_rejects_bad_magic() -> None:
    with pytest.raises(XMDFormatError):
        parse_xmd(b"nope" * 64)


def test_xmd_shape_material_ids_are_xpc_ids() -> None:
    data = bytearray(make_xmd())
    shape_offset = struct.unpack_from("<I", data, 108)[0]
    struct.pack_into("<H", data, shape_offset + 14, 97)
    model = parse_xmd(bytes(data))
    assert model.shapes[0].material_index == 97
    assert model.material_index_for_id(97) == 0


def test_xmd_material_id_lookup_sparse() -> None:
    from dptool.xmd import XMDModel, XMDShape

    def shape(material_id: int) -> XMDShape:
        return XMDShape(
            name="S",
            material_index=material_id,
            primary_bone=0,
            center=(0.0, 0.0, 0.0),
            half_extents=(0.0, 0.0, 0.0),
            radius=0.0,
            index_count=0,
            element_count=0,
            index_offset=0,
            element_offset=0,
            flags=0,
        )

    model = XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="float20",
        material_names=["A", "B"],
        bones=[],
        shapes=[shape(11), shape(12)],
        bone_palettes=[],
    )
    assert model.material_index_for_id(11) == 0
    assert model.material_index_for_id(12) == 1
    assert model.material_index_for_id(99) is None


def test_convert_xmd_to_gltf(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd())
    output = tmp_path / "model.gltf"
    convert_xmd_to_gltf(model, output)

    data = json.loads(output.read_text())
    assert data["asset"]["version"] == "2.0"
    assert data["meshes"][0]["name"] == "TRI"
    primitive = data["meshes"][0]["primitives"][0]
    assert primitive["mode"] == 4
    attributes = primitive["attributes"]
    for key in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"):
        assert key in attributes
    assert "COLOR_0" not in attributes
    assert data["materials"][0]["name"] == "MAT"

    # bone nodes come first; shape node references the skin
    assert [node["name"] for node in data["nodes"][:2]] == ["M_ROOT", "M_CHILD"]
    assert data["nodes"][0]["children"] == [1]
    assert data["nodes"][1]["matrix"][12:15] == [0.0, 0.2, 0.0]
    shape_node = data["nodes"][2]
    assert shape_node["name"] == "TRI"
    assert shape_node["skin"] == 0

    skin = data["skins"][0]
    assert skin["joints"] == [0, 1]
    assert skin["skeleton"] == 0
    assert len(data["accessors"]) == 8
    inverse_accessor = data["accessors"][skin["inverseBindMatrices"]]
    assert inverse_accessor["type"] == "MAT4"
    assert inverse_accessor["count"] == 2

    buffer = _decode_gltf_buffer(data)
    position_view = data["bufferViews"][attributes["POSITION"]]
    start = position_view["byteOffset"]
    positions = struct.unpack_from("<12f", buffer, start)
    assert positions[:3] == (0.0, 0.0, 0.0)
    assert positions[3:6] == pytest.approx((0.1, 0.0, 0.0))


def test_xmd_gltf_records_and_groups_lods(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd(lods=[0, 2, 1, 0]))
    assert [shape.lod for shape in model.shapes] == [0, 2, 1, 0]
    output = tmp_path / "model.gltf"
    convert_xmd_to_gltf(model, output)

    data = json.loads(output.read_text())
    assert [mesh["extras"]["lod"] for mesh in data["meshes"]] == [0, 2, 1, 0]
    mesh_nodes = data["nodes"][2:6]
    assert [node["name"] for node in mesh_nodes] == ["TRI0", "TRI1", "TRI2", "TRI3"]
    assert [node["extras"]["lod"] for node in mesh_nodes] == [0, 2, 1, 0]

    groups = data["nodes"][6:]
    assert [group["name"] for group in groups] == ["LOD0", "LOD1", "LOD2"]
    assert [group["extras"]["lod"] for group in groups] == [0, 1, 2]
    assert [group["children"] for group in groups] == [[2, 5], [4], [3]]
    assert data["scenes"][0]["nodes"] == [0, 6, 7, 8]


def test_xmd_gltf_links_textures(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd())
    output = tmp_path / "model.gltf"
    convert_xmd_to_gltf(
        model,
        output,
        textures={
            "MAT": "mat.png",
            "MAT_N": "mat_n.png",
            "MAT_S": "mat_s.png",
            "MAT_E": "mat_e.png",
        },
    )
    gltf = json.loads(output.read_text())
    assert [image["uri"] for image in gltf["images"]] == [
        "mat.png",
        "mat_n.png",
        "mat_s.png",
        "mat_e.png",
    ]
    assert gltf["extensionsUsed"] == ["KHR_materials_specular"]
    material = gltf["materials"][0]
    assert material["alphaMode"] == "BLEND"
    assert "alphaCutoff" not in material
    assert material["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert material["normalTexture"]["index"] == 1
    assert material["emissiveTexture"]["index"] == 3
    assert material["emissiveFactor"] == [0.0, 0.0, 0.0]
    specular = material["extensions"]["KHR_materials_specular"]
    assert specular["specularColorTexture"]["index"] == 2


# -- blend ----------------------------------------------------------------


def _open_blend(path: Path):
    bpy = pytest.importorskip("bpy")
    bpy.ops.wm.open_mainfile(filepath=str(path))
    return bpy


def _write_png(path: Path, color=(255, 0, 0, 255)) -> None:
    Image.new("RGBA", (2, 2), color).save(path)


def test_convert_xmd_to_blend_geometry_and_armature(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd())
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output)
    assert output.is_file()

    bpy = _open_blend(output)
    assert sorted(bpy.data.collections.keys()) == ["LOD0"]

    obj = bpy.data.objects["TRI"]
    assert [collection.name for collection in obj.users_collection] == ["LOD0"]
    mesh = obj.data
    assert len(mesh.vertices) == 4
    assert [tuple(polygon.vertices) for polygon in mesh.polygons] == [
        (0, 1, 2),
        (2, 1, 3),
    ]
    # Y-up game decimetres become Z-up Blender metres.
    assert [tuple(round(v, 4) for v in vert.co) for vert in mesh.vertices] == [
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.0, 0.0, 0.1),
        (0.1, 0.0, 0.1),
    ]
    uvs = [tuple(round(v, 4) for v in data.uv) for data in mesh.uv_layers[0].data]
    assert uvs == [
        (0.0, 1.0),
        (1.0, 1.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (1.0, 1.0),
        (1.0, 0.0),
    ]
    assert mesh.has_custom_normals
    for corner in mesh.corner_normals:
        assert tuple(round(v, 4) for v in corner.vector) == (0.0, -1.0, 0.0)
    assert [material.name for material in mesh.materials] == ["MAT"]

    armature = bpy.data.objects["skeleton"]
    assert armature.type == "ARMATURE"
    assert armature.show_in_front is True
    assert armature.display_type == "WIRE"
    assert armature.data.display_type == "OCTAHEDRAL"
    bones = armature.data.bones
    assert [bone.name for bone in bones] == ["M_ROOT", "M_CHILD"]
    assert bones["M_ROOT"].parent is None
    assert bones["M_CHILD"].parent.name == "M_ROOT"
    assert tuple(round(v, 4) for v in bones["M_CHILD"].head_local) == (
        0.0,
        0.0,
        0.2,
    )
    assert tuple(round(v, 4) for v in bones["M_ROOT"].tail_local) == (
        0.0,
        0.0,
        0.2,
    )
    assert tuple(round(v, 4) for v in bones["M_CHILD"].tail_local) == (
        0.0,
        0.0,
        0.4,
    )

    groups = {group.index: group.name for group in obj.vertex_groups}
    weights = {
        (vertex.index, groups[group.group]): round(group.weight, 4)
        for vertex in mesh.vertices
        for group in vertex.groups
    }
    assert weights == {
        (0, "M_CHILD"): 1.0,
        (1, "M_ROOT"): 1.0,
        (2, "M_ROOT"): 1.0,
        (3, "M_CHILD"): 1.0,
    }
    modifier = obj.modifiers[0]
    assert modifier.type == "ARMATURE"
    assert modifier.object is armature


def _bone_matrix(x: float, y: float, z: float) -> tuple[float, ...]:
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        x, y, z, 1.0,
    )


def test_xmd_blend_bone_tail_at_children(tmp_path: Path) -> None:
    identity = _bone_matrix(0.0, 0.0, 0.0)
    model = XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="float20",
        material_names=[],
        bones=[
            XMDBone("ROOT", None, identity, identity),
            XMDBone("A", 0, _bone_matrix(0.0, 1.0, 0.0), identity),
            XMDBone("B", 0, _bone_matrix(1.0, 2.0, 0.0), identity),
        ],
        shapes=[],
        bone_palettes=[],
    )
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output)

    bpy = _open_blend(output)
    bones = bpy.data.objects["skeleton"].data.bones
    assert tuple(round(v, 4) for v in bones["ROOT"].tail_local) == (
        0.05,
        0.0,
        0.15,
    )
    assert tuple(round(v, 4) for v in bones["A"].head_local) == (0.0, 0.0, 0.1)
    assert tuple(round(v, 4) for v in bones["B"].head_local) == (0.1, 0.0, 0.2)


def test_xmd_blend_leaf_bone_follows_parent_direction(tmp_path: Path) -> None:
    identity = _bone_matrix(0.0, 0.0, 0.0)
    model = XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="float20",
        material_names=[],
        bones=[
            XMDBone("ROOT", None, identity, identity),
            XMDBone("LEAF", 0, _bone_matrix(1.0, 0.0, 0.0), identity),
        ],
        shapes=[],
        bone_palettes=[],
    )
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output)

    bpy = _open_blend(output)
    bones = bpy.data.objects["skeleton"].data.bones
    assert tuple(round(v, 4) for v in bones["ROOT"].tail_local) == (
        0.1,
        0.0,
        0.0,
    )
    assert tuple(round(v, 4) for v in bones["LEAF"].tail_local) == (
        0.2,
        0.0,
        0.0,
    )


def test_xmd_blend_groups_lods_into_collections(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd(lods=[0, 2, 1, 0]))
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output)

    bpy = _open_blend(output)
    collections = {
        collection.name: sorted(obj.name for obj in collection.objects)
        for collection in bpy.data.collections
    }
    assert collections == {
        "LOD0": ["TRI0", "TRI3"],
        "LOD1": ["TRI2"],
        "LOD2": ["TRI1"],
    }


def test_xmd_blend_opens_framed_in_material_preview(tmp_path: Path) -> None:
    model = parse_xmd(make_xmd(lods=[0, 1]))
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output)

    bpy = _open_blend(output)
    assert bpy.data.collections["LOD0"].hide_viewport is False
    assert bpy.data.collections["LOD1"].hide_viewport is True
    assert bpy.data.objects["skeleton"].hide_get() is True

    area = next(
        area for area in bpy.context.screen.areas if area.type == "VIEW_3D"
    )
    view = area.spaces.active
    assert view.shading.type == "MATERIAL"
    region = view.region_3d
    assert region.view_perspective == "PERSP"
    assert tuple(round(value, 4) for value in region.view_location) == (
        0.05,
        0.0,
        0.05,
    )
    aspect = min(area.width, area.height) / max(area.width, area.height)
    expected_distance = 0.07071 / (36.0 / (2.0 * view.lens) * aspect) * 1.1
    assert region.view_distance == pytest.approx(expected_distance, rel=1e-2)


def test_xmd_blend_links_textures(tmp_path: Path) -> None:
    for name in ("mat", "mat_n", "mat_s", "mat_e"):
        _write_png(tmp_path / f"{name}.png")
    model = parse_xmd(make_xmd())
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(
        model,
        output,
        textures={
            "MAT": "mat.png",
            "MAT_N": "mat_n.png",
            "MAT_S": "mat_s.png",
            "MAT_E": "mat_e.png",
        },
    )

    bpy = _open_blend(output)
    material = bpy.data.materials["MAT"]
    assert material.use_backface_culling
    if hasattr(material, "surface_render_method"):
        assert material.surface_render_method == "DITHERED"
    else:
        assert material.blend_method == "HASHED"
    nodes = {
        node.label: node
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE"
    }
    assert set(nodes) == {"Base Color", "Normal", "Specular", "Emissive"}
    assert nodes["Base Color"].image.filepath == "//mat.png"
    assert nodes["Base Color"].image.colorspace_settings.name == "sRGB"
    assert nodes["Normal"].image.filepath == "//mat_n.png"
    assert nodes["Normal"].image.colorspace_settings.name == "Non-Color"
    assert nodes["Specular"].image.filepath == "//mat_s.png"
    assert nodes["Emissive"].image.filepath == "//mat_e.png"

    links = {
        (link.from_node.type, link.from_socket.name, link.to_socket.name)
        for link in material.node_tree.links
    }
    assert ("TEX_IMAGE", "Color", "Base Color") in links
    assert ("TEX_IMAGE", "Alpha", "Alpha") in links
    assert ("TEX_IMAGE", "Color", "Color") in links
    assert ("NORMAL_MAP", "Normal", "Normal") in links
    assert ("TEX_IMAGE", "Color", "Specular Tint") in links
    assert ("TEX_IMAGE", "Color", "Emission Color") in links
    bsdf = next(
        node
        for node in material.node_tree.nodes
        if node.type == "BSDF_PRINCIPLED"
    )
    assert bsdf.inputs["Emission Strength"].default_value == 0.0


def test_xmd_blend_references_missing_texture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = parse_xmd(make_xmd())
    output = tmp_path / "model.blend"
    convert_xmd_to_blend(model, output, textures={"MAT": "mat.png"})
    err = capsys.readouterr().err
    assert "does not exist" in err
    assert "mat.png" in err

    bpy = _open_blend(output)
    material = bpy.data.materials["MAT"]
    node = next(
        node for node in material.node_tree.nodes if node.type == "TEX_IMAGE"
    )
    assert node.image.filepath == "//mat.png"

    _write_png(tmp_path / "mat.png")
    bpy.ops.wm.open_mainfile(filepath=str(output))
    material = bpy.data.materials["MAT"]
    node = next(
        node for node in material.node_tree.nodes if node.type == "TEX_IMAGE"
    )
    assert tuple(node.image.size) == (2, 2)
    assert node.image.has_data


# -- XPC / DDS ------------------------------------------------------------


def test_parse_xpc_and_read_resources() -> None:
    dds = make_dds()
    container = make_xpc(
        [
            ("FIRST.DDS", dds, True),
            ("", b"", False),
            ("SECOND_N", dds, False),
        ]
    )
    archive = parse_xpc(container)
    assert [resource.name for resource in archive] == ["FIRST.DDS", "SECOND_N"]
    assert archive[0].compressed and not archive[1].compressed
    assert archive.read(0) == dds
    assert archive.read("FIRST") == dds
    assert archive.read("SECOND_N") == dds
    assert archive[0].stem == "FIRST"


def test_parse_xpc_material_blocks() -> None:
    dds = make_dds()
    container = make_xpc_materials(
        [
            [("FIRST.DDS", dds, False)],
            [("SECOND.DDS", dds, False), ("SECOND_N.DDS", dds, True)],
            [("", b"", False), ("THIRD.DDS", dds, False)],
        ]
    )
    archive = parse_xpc(container)
    assert archive.material_count == 3
    assert archive.slots_per_material == 5
    assert [resource.name for resource in archive] == [
        "FIRST.DDS",
        "SECOND.DDS",
        "SECOND_N.DDS",
        "THIRD.DDS",
    ]
    assert [resource.material_index for resource in archive] == [0, 1, 1, 2]
    assert archive.material_names == ["FIRST", "SECOND", "THIRD"]
    assert archive.read(archive[0]) == dds
    assert archive.read(archive[2]) == dds


def test_parse_legacy_xpc1_material_blocks() -> None:
    dds = make_dds()
    container = make_xpc1([("FIRST.DDS", dds), ("SECOND.DDS", dds)])
    archive = parse_xpc(container)
    assert archive.material_count == 2
    assert archive.slots_per_material == 4
    assert archive.material_names == ["FIRST", "SECOND"]
    assert [resource.name for resource in archive] == ["FIRST.DDS", "SECOND.DDS"]
    assert [resource.slot for resource in archive] == [0, 0]
    assert archive.read(archive[0]) == dds
    assert archive.read(archive[1]) == dds


def test_parse_xpc_rejects_bad_file() -> None:
    with pytest.raises(XPCFormatError):
        XPCArchive.from_bytes(b"not an xpc" * 16)


def test_xpc_archive_reads_file_backed_resources(tmp_path: Path) -> None:
    dds = make_dds()
    path = tmp_path / "T.XPC"
    path.write_bytes(
        make_xpc(
            [
                ("PACKED.DDS", dds, True),
                ("RAW.BIN", b"12345", False),
            ]
        )
    )
    archive = XPCArchive.from_file(path)
    assert archive.read_prefix(archive[0]) == b"DDS "
    assert archive.read_prefix(archive[0], len(dds) + 10) == dds
    assert archive.read(archive[0]) == dds
    assert archive.read_prefix(archive[1]) == b"1234"
    assert archive.read(archive[1]) == b"12345"


def test_dds_conversion() -> None:
    dds = make_dds(3, 2)
    image = decode_dds(dds)
    assert image.size == (3, 2)
    png = dds_to_png(dds)
    decoded = Image.open(io.BytesIO(png))
    assert decoded.format == "PNG"
    assert decoded.size == (3, 2)
    assert decoded.convert("RGBA").tobytes() == image.convert("RGBA").tobytes()
    with pytest.raises(ConversionError):
        decode_dds(b"not dds")


def test_dds_conversion_repairs_bogus_header_size() -> None:
    dds = bytearray(make_dds(3, 2))
    struct.pack_into("<I", dds, 4, 24)
    assert decode_dds(bytes(dds)).size == (3, 2)


def test_convert_xpc_to_images(tmp_path: Path) -> None:
    dds = make_dds()
    container = make_xpc(
        [
            ("FIRST.DDS", dds, True),
            ("", b"", False),
            ("SECOND_N.DDS", dds, False),
        ]
    )
    written = convert_xpc_to_images(container, tmp_path)
    assert [path.name for path in written] == ["FIRST.png", "SECOND_N.png"]
    for path in written:
        assert Image.open(path).size == (2, 2)


# -- high-level paths -----------------------------------------------------


def test_convert_paths_model_with_sibling_textures(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(make_xmd(compressed=True, material_name="MAT"))
    (source / "MODEL.XPC").write_bytes(
        make_xpc(
            [
                ("MAT.DDS", make_dds(), True),
                ("MAT_N.DDS", make_dds(), True),
                ("MAT_S.DDS", make_dds(), True),
            ]
        )
    )

    out = tmp_path / "out"
    written = convert_paths([source / "MODEL.XMD"], out)
    names = sorted(path.name for path in written)
    assert names == ["MAT.png", "MAT_N.png", "MAT_S.png", "MODEL.gltf"]
    gltf = json.loads((out / "MODEL.gltf").read_text())
    assert [image["uri"] for image in gltf["images"]] == [
        "MAT.png",
        "MAT_N.png",
        "MAT_S.png",
    ]
    specular = gltf["materials"][0]["extensions"]["KHR_materials_specular"]
    assert specular["specularColorTexture"]["index"] == 2


def test_convert_paths_model_output_format_gltf(tmp_path: Path) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "out"
    written = convert_paths(
        [xmd], out, settings=ConversionSettings(output_format_model="gltf")
    )
    assert [path.name for path in written] == ["MODEL.gltf"]
    assert (out / "MODEL.gltf").is_file()


def test_convert_paths_model_output_format_blend(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "out"
    written = convert_paths(
        [xmd], out, settings=ConversionSettings(output_format_model="blend")
    )
    assert [path.name for path in written] == ["MODEL.blend"]
    assert (out / "MODEL.blend").is_file()


def test_convert_paths_blend_with_sibling_textures(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(make_xmd(compressed=True, material_name="MAT"))
    (source / "MODEL.XPC").write_bytes(
        make_xpc(
            [
                ("MAT.DDS", make_dds(), True),
                ("MAT_N.DDS", make_dds(), True),
                ("MAT_S.DDS", make_dds(), True),
            ]
        )
    )

    out = tmp_path / "out"
    written = convert_paths(
        [source / "MODEL.XMD"],
        out,
        settings=ConversionSettings(output_format_model="blend"),
    )
    assert sorted(path.name for path in written) == [
        "MAT.png",
        "MAT_N.png",
        "MAT_S.png",
        "MODEL.blend",
    ]

    bpy = _open_blend(out / "MODEL.blend")
    assert sorted(obj.name for obj in bpy.data.objects) == ["TRI", "skeleton"]
    material = bpy.data.materials["MAT"]
    nodes = {
        node.label: node
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE"
    }
    assert set(nodes) == {"Base Color", "Normal", "Specular"}
    assert nodes["Base Color"].image.filepath == "//MAT.png"
    assert tuple(nodes["Base Color"].image.size) == (2, 2)
    assert nodes["Normal"].image.filepath == "//MAT_N.png"
    assert nodes["Specular"].image.filepath == "//MAT_S.png"


def test_convert_settings_rejects_unknown_model_format() -> None:
    assert ConversionSettings().output_format_model is ModelOutputFormat.GLTF
    assert ConversionSettings("blend").output_format_model is ModelOutputFormat.BLEND
    with pytest.raises(ValueError):
        ConversionSettings(output_format_model="obj")


def test_convert_paths_jobs(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "A.XPC").write_bytes(make_xpc([("A.DDS", make_dds(), True)]))
    (source / "B.XPC").write_bytes(make_xpc([("B.DDS", make_dds(), True)]))

    out = tmp_path / "out"
    written = convert_paths([source], out, jobs=2)
    assert {path.name for path in written} == {"A.png", "B.png"}
    assert (out / "A.png").is_file()
    assert (out / "B.png").is_file()
    with pytest.raises(ValueError):
        convert_paths([source], tmp_path / "invalid", jobs=0)


def test_convert_paths_reports_files_as_written(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "A.XPC").write_bytes(make_xpc([("A.DDS", make_dds(), True)]))
    (source / "B.DDS").write_bytes(make_dds())

    out = tmp_path / "out"
    seen: list[Path] = []

    def on_file(path: Path) -> None:
        assert path.is_file()
        seen.append(path)

    written = convert_paths([source], out, on_file=on_file, jobs=2)
    assert sorted(seen) == sorted(written)
    assert {path.name for path in seen} == {"A.png", "B.png"}


def test_convert_paths_skips_non_dds_xpc_resources(tmp_path: Path) -> None:
    source = tmp_path / "T.XPC"
    source.write_bytes(
        make_xpc(
            [
                ("TEX.DDS", make_dds(), True),
                ("RAW.BIN", b"not a dds file", False),
            ]
        )
    )
    out = tmp_path / "out"
    written = convert_paths([source], out, jobs=2)
    assert [path.name for path in written] == ["TEX.png"]
    assert (out / "TEX.png").is_file()


def test_convert_paths_directory_mirrors_tree(tmp_path: Path) -> None:
    source = tmp_path / "src"
    nested = source / "a" / "b"
    nested.mkdir(parents=True)
    (nested / "MODEL.XMD").write_bytes(make_xmd())
    (source / "TEX.XPC").write_bytes(make_xpc([("TEX.DDS", make_dds(), True)]))
    (source / "ignored.txt").write_text("skip me")

    out = tmp_path / "out"
    written = convert_paths([source], out)
    assert (out / "a" / "b" / "MODEL.gltf").is_file()
    assert (out / "TEX.png").is_file()
    assert {path.relative_to(out).as_posix() for path in written} == {
        "a/b/MODEL.gltf",
        "TEX.png",
    }


def test_convert_paths_uses_xpc_material_blocks(tmp_path: Path) -> None:
    dds = make_dds()
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(
        make_xmd(material_names=["UNUSED", "B"], material_id=1)
    )
    (source / "MODEL.XPC").write_bytes(
        make_xpc_materials(
            [
                [("UNUSED.DDS", dds, False)],
                [
                    ("B.DDS", dds, False),
                    ("B_N.DDS", dds, True),
                    ("B_S.DDS", dds, False),
                    ("B_E.DDS", dds, False),
                ],
            ]
        )
    )

    out = tmp_path / "out"
    convert_paths([source / "MODEL.XMD"], out)
    gltf = json.loads((out / "MODEL.gltf").read_text())
    materials = gltf["materials"]
    assert [material["name"] for material in materials] == ["B"]
    assert materials[0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert materials[0]["normalTexture"]["index"] == 1
    assert materials[0]["emissiveTexture"]["index"] == 3
    assert gltf["extensionsUsed"] == ["KHR_materials_specular"]
    specular = materials[0]["extensions"]["KHR_materials_specular"]
    assert specular["specularColorTexture"]["index"] == 2
    assert [image["uri"] for image in gltf["images"]] == [
        "B.png",
        "B_N.png",
        "B_S.png",
        "B_E.png",
    ]
    primitive = gltf["meshes"][0]["primitives"][0]
    assert primitive["material"] == 0


def test_xpc_material_slots_avoid_truncated_name_collisions(
    tmp_path: Path,
) -> None:
    dds = make_dds()
    source = tmp_path / "src"
    source.mkdir()
    name = "LV22N_T_CEILING"
    (source / "MODEL.XMD").write_bytes(
        make_xmd(material_names=[name], material_id=0)
    )
    (source / "MODEL.XPC").write_bytes(
        make_xpc_materials(
            [
                [
                    (f"{name}.DDS", dds, False),
                    ("", b"", False),
                    (f"{name}_S.DDS", dds, True),
                ]
            ]
        )
    )

    out = tmp_path / "out"
    convert_paths([source / "MODEL.XMD"], out)
    gltf = json.loads((out / "MODEL.gltf").read_text())
    assert [image["uri"] for image in gltf["images"]] == [
        f"{name}.png",
        f"{name}_S.png",
    ]
    specular = gltf["materials"][0]["extensions"]["KHR_materials_specular"]
    assert specular["specularColorTexture"]["index"] == 1
    assert (out / f"{name}.png").is_file()
    assert (out / f"{name}_S.png").is_file()


def test_convert_paths_finds_shared_xpc_across_archive_roots(
    tmp_path: Path,
) -> None:
    dds = make_dds()
    source = tmp_path / "tree"
    xmd_dir = source / "002" / "UPDATA" / "BG"
    xpc_dir = source / "003" / "UPDATA" / "BG"
    xmd_dir.mkdir(parents=True)
    xpc_dir.mkdir(parents=True)
    (xmd_dir / "MODEL.XMD").write_bytes(make_xmd(material_names=["MAT"]))
    (xpc_dir / "MODEL.XPC").write_bytes(
        make_xpc_materials([[("MAT.DDS", dds, False)]])
    )

    out = tmp_path / "out"
    convert_paths([source], out)
    gltf_path = out / "002" / "UPDATA" / "BG" / "MODEL.gltf"
    gltf = json.loads(gltf_path.read_text())
    assert gltf["materials"][0]["name"] == "MAT"
    uri = gltf["images"][0]["uri"]
    assert uri == "../../../003/UPDATA/BG/MAT.png"
    assert (gltf_path.parent / uri).resolve() == (
        out / "003" / "UPDATA" / "BG" / "MAT.png"
    ).resolve()


def test_convert_paths_single_model_finds_shared_xpc_across_archive_roots(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    dds = make_dds()
    source = tmp_path / "tree"
    xmd_dir = source / "002" / "UPDATA" / "CHARA"
    xpc_dir = source / "003" / "UPDATA" / "CHARA"
    xmd_dir.mkdir(parents=True)
    xpc_dir.mkdir(parents=True)
    (xmd_dir / "MODEL.XMD").write_bytes(make_xmd(material_names=["MAT"]))
    (xpc_dir / "MODEL.XPC").write_bytes(
        make_xpc_materials(
            [[("MAT.DDS", dds, False), ("MAT_N.DDS", dds, True)]]
        )
    )

    out = tmp_path / "out"
    written = convert_paths(
        [xmd_dir / "MODEL.XMD"],
        out,
        settings=ConversionSettings("blend"),
    )
    assert sorted(path.name for path in written) == [
        "MAT.png",
        "MAT_N.png",
        "MODEL.blend",
    ]
    bpy = _open_blend(out / "MODEL.blend")
    material = bpy.data.materials["MAT"]
    nodes = {
        node.label: node
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE"
    }
    assert set(nodes) == {"Base Color", "Normal"}
    assert nodes["Base Color"].image.filepath == "//MAT.png"
    assert nodes["Normal"].image.filepath == "//MAT_N.png"


def test_convert_paths_warns_when_texture_package_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd(material_name="MISSING"))
    out = tmp_path / "out"
    convert_paths([xmd], out)
    err = capsys.readouterr().err
    assert "no texture package found" in err
    assert "MISSING" in err
    assert "not exist" in err


def test_convert_paths_finds_shared_xpc_in_same_directory(tmp_path: Path) -> None:
    dds = make_dds()
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(
        make_xmd(material_names=["SHARED"], material_id=1)
    )
    (source / "OTHER.XPC").write_bytes(
        make_xpc_materials(
            [
                [("FIRST.DDS", dds, False)],
                [("SHARED.DDS", dds, False)],
            ]
        )
    )

    out = tmp_path / "out"
    convert_paths([source / "MODEL.XMD"], out)
    gltf = json.loads((out / "MODEL.gltf").read_text())
    assert gltf["materials"][0]["name"] == "SHARED"
    assert gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert (out / "SHARED.png").is_file()


def test_read_xpc_material_names(tmp_path: Path) -> None:
    path = tmp_path / "TEX.XPC"
    path.write_bytes(
        make_xpc_materials(
            [
                [("FIRST.DDS", make_dds(), False)],
                [("SECOND.DDS", make_dds(), True), ("SECOND_N.DDS", make_dds(), True)],
            ]
        )
    )
    assert XPCArchive.read_material_names(path) == ["FIRST", "SECOND"]


# -- CLI ------------------------------------------------------------------


def test_cli_convert_single_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "out"
    assert main(["convert", str(xmd), str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["MODEL.gltf", f"Converted 1 file to {out}"]
    assert (out / "MODEL.gltf").is_file()


def test_cli_convert_to_file_and_quiet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "model.gltf"
    assert main(["convert", str(xmd), str(out), "-q"]) == 0
    assert capsys.readouterr().out == ""
    assert out.is_file()


def test_cli_convert_png_and_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "TEX.XPC").write_bytes(make_xpc([("TEX.DDS", make_dds(), True)]))
    out = tmp_path / "out"
    assert main(["convert", str(src), str(out)]) == 0
    assert (out / "TEX.png").is_file()
    assert "Converted 1 file" in capsys.readouterr().out


def test_cli_convert_flag_placement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "FIRST.XMD"
    first.write_bytes(make_xmd())
    second = tmp_path / "SECOND.XMD"
    second.write_bytes(make_xmd())
    out = tmp_path / "out"

    argv = ["convert", str(first), str(second), "-q", "--jobs", "2", str(out)]
    assert main(argv) == 0
    assert capsys.readouterr().out == ""
    assert (out / "FIRST.gltf").is_file()
    assert (out / "SECOND.gltf").is_file()


def test_cli_convert_output_format_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "out"
    assert main(["convert", str(xmd), str(out), "--output-format-model", "gltf"]) == 0
    assert (out / "MODEL.gltf").is_file()
    capsys.readouterr()

    assert main(["convert", str(xmd), str(out), "--output-format-model", "blend"]) == 0
    assert (out / "MODEL.blend").is_file()

    with pytest.raises(SystemExit):
        main(["convert", str(xmd), str(out), "--output-format-model", "obj"])


def test_cli_convert_jobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    xmd = tmp_path / "MODEL.XMD"
    xmd.write_bytes(make_xmd())
    out = tmp_path / "out"
    assert main(["convert", str(xmd), str(out), "--jobs", "2", "-q"]) == 0
    assert (out / "MODEL.gltf").is_file()
    with pytest.raises(SystemExit):
        main(["convert", str(xmd), str(out), "--jobs", "0"])


def test_cli_convert_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"nope" * 32)
    assert main(["convert", str(bad), str(tmp_path / "out")]) == 1
    assert "unsupported" in capsys.readouterr().err

    good = tmp_path / "MODEL.XMD"
    good.write_bytes(make_xmd())
    bad_xmd = tmp_path / "BROKEN.XMD"
    bad_xmd.write_bytes(b"not really xmd")
    assert main(["convert", str(bad_xmd), str(tmp_path / "out")]) == 1
    assert "error" in capsys.readouterr().err
