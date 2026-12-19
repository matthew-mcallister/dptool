"""Tests for animation and scene ``.blend`` export."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from dptool import (
    ConversionError,
    ConversionSettings,
    SceneBlendEntity,
    XMDBone,
    XMDModel,
    convert_paths,
    convert_scene_to_blend,
    convert_xam_to_blend,
    convert_xmd_to_blend,
    parse_xmd,
)


# -- synthetic asset builders ---------------------------------------------


def _pack_name(name: str, width: int) -> bytes:
    return name.encode("cp932")[:width].ljust(width, b"\0")


def _make_xmd() -> bytes:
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

    indices = struct.pack("<4H", 0, 1, 2, 3)

    normal_skin = bytearray()
    for _ in range(4):
        normal_skin += struct.pack("<3e", 0.0, 0.0, 1.0)
        normal_skin += struct.pack("<3e", 1.0, 0.0, 0.0)

    materials = _pack_name("MAT", 16)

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
    inverse_child = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, -2.0, 0.0, 1.0,
    )
    bones = bytearray()
    for name, parent, local, inverse in (
        ("M_ROOT", 0xFF, identity, identity),
        ("M_CHILD", 0, local_child, inverse_child),
    ):
        bones += _pack_name(name, 15) + bytes([parent])
        bones += struct.pack("<16f", *local)
        bones += struct.pack("<16f", *inverse)

    shape = bytearray(80)
    shape[0:14] = _pack_name("TRI", 14)
    struct.pack_into("<HhhI", shape, 14, 0, -1, 1, 0)
    struct.pack_into("<7f", shape, 24, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 1.0)
    struct.pack_into("<5I", shape, 52, 4, 4, 0, 0, 0x100)

    palette = bytearray(80)
    struct.pack_into("<HH", palette, 0, 0, 2)
    palette[4] = 0
    palette[5] = 1
    palette[6:80] = b"\xff" * 74

    sections = [
        materials,
        bytes(bones),
        bytes(shape),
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

    header = bytearray(172)
    header[0:4] = b"XMD3"
    struct.pack_into("<II", header, 4, cursor, 4)
    struct.pack_into("<I", header, 12, 4)
    struct.pack_into("<HH", header, 40, 1, 2)
    struct.pack_into("<I", header, 44, 1)
    header[52] = 1
    header[57] = 20
    header[58] = 12
    struct.pack_into("<H", header, 90, 1)
    struct.pack_into("<I", header, 92, 2)
    struct.pack_into(
        "<III", header, 100, offsets[0], offsets[1], offsets[2]
    )
    struct.pack_into(
        "<III", header, 140, offsets[4], offsets[5], offsets[6]
    )
    struct.pack_into("<I", header, 168, offsets[3])
    return bytes(header) + b"".join(sections)


def _channel_header(count: int, fmt: int, flags: int) -> bytes:
    return struct.pack("<HBB", count, fmt, flags)


def _padded(header: bytes, payload: bytes) -> bytes:
    data = header + payload
    return data + b"\0" * (-len(data) % 4)


def _vec3_channel(values: list[tuple[float, float, float]]) -> bytes:
    payload = b"".join(struct.pack("<3f", *value) for value in values)
    return _padded(_channel_header(len(values), 0, 0), payload)


def _quat3_channel(values: list[tuple[int, int, int]]) -> bytes:
    payload = b"".join(struct.pack("<3h", *value) for value in values)
    return _padded(_channel_header(len(values), 1, 0), payload)


def _missing_channel(fmt: int) -> bytes:
    return _padded(_channel_header(0, fmt, 1), b"")


def _no_scale_channel() -> bytes:
    return _padded(_channel_header(0, 0, 2), b"")


def _make_xam(
    nodes: list[tuple[str, int | None]],
    blocks: list[bytes],
    *,
    timeline_ticks: int,
    ticks_per_sample: int = 1,
    capacity: int = 0xFFFF,
) -> bytes:
    node_table = bytearray()
    for name, parent in nodes:
        node_table += _pack_name(name, 15)
        node_table += bytes([0xFF if parent is None else parent])

    first_block_offset = 0x50 + len(node_table)
    encoded = bytearray()
    for payload in blocks:
        compressed = zlib.compress(payload)
        encoded += struct.pack(
            "<4sIII", b"XZP1", 16 + len(compressed), len(compressed), len(payload)
        )
        encoded += compressed

    tail = b"\xff\xff\xff\xff" + b"\0" * 12
    total_size = first_block_offset + len(encoded) + len(tail)
    header = bytearray(0x50)
    header[0:4] = b"XAM2"
    struct.pack_into("<I", header, 4, total_size)
    struct.pack_into(
        "<HHHHBB",
        header,
        8,
        len(nodes),
        timeline_ticks,
        0x4000,
        0x0303,
        0,
        ticks_per_sample,
    )
    struct.pack_into("<II", header, 0x2C, 0x50, first_block_offset)
    struct.pack_into("<H", header, 0x4C, capacity)
    return bytes(header + node_table + encoded + tail)


def _track(scale: bytes, rotation: bytes, translation: bytes) -> bytes:
    return scale + rotation + translation


def _make_animation_bytes() -> bytes:
    """An M_CHILD translation animation spanning two blocks."""
    root = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
    )
    child = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 4.0, 0.0), (0.0, 5.0, 0.0)]),
    )
    first_block = root + child

    root_second = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
    )
    child_second = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 6.0, 0.0), (0.0, 7.0, 0.0)]),
    )
    second_block = root_second + child_second

    return _make_xam(
        [("M_ROOT", None), ("M_CHILD", 0)],
        [first_block, second_block],
        timeline_ticks=4,
        ticks_per_sample=1,
        capacity=2,
    )


def _make_xpf(records: list[tuple[str, str | None, str | None]]) -> bytes:
    body = bytearray()
    for label, model, animation in records:
        record = bytearray(0x618)
        record[0:64] = _pack_name(label, 64)
        if model:
            record[0x104 : 0x104 + 0x104] = _pack_name(model, 0x104)
        if animation:
            record[0x30C : 0x30C + 0x104] = _pack_name(animation, 0x104)
        body += record
    return b"\0" * 0x80 + bytes(body)


def _open_blend(path: Path):
    bpy = pytest.importorskip("bpy")
    bpy.ops.wm.open_mainfile(filepath=str(path))
    return bpy


def _pose_head(bpy, armature_object, bone_name: str) -> np.ndarray:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = armature_object.evaluated_get(depsgraph)
    return np.asarray(evaluated.pose.bones[bone_name].head, dtype=np.float64)


# -- animation conversion -------------------------------------------------


def test_convert_xam_to_blend_bakes_linkable_action(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    model = parse_xmd(_make_xmd())
    clip_path = tmp_path / "ANIM.XAM"
    clip_path.write_bytes(_make_animation_bytes())
    output = tmp_path / "ANIM.blend"

    convert_xam_to_blend(clip_path, output, model=model)

    bpy = _open_blend(output)
    action = bpy.data.actions["ANIM"]
    assert action.slots[0].target_id_type == "OBJECT"
    assert action.frame_range[:] == (0.0, 3.0)
    armature = bpy.data.objects["skeleton"]
    assert armature.animation_data.action == action
    assert armature.animation_data.action_slot == action.slots[0]

    channelbag = action.layers[0].strips[0].channelbag(action.slots[0])
    paths = {curve.data_path for curve in channelbag.fcurves}
    assert 'pose.bones["M_CHILD"].location' in paths
    # Missing scale and identity rotation channels are not written.
    assert 'pose.bones["M_CHILD"].scale' not in paths
    assert 'pose.bones["M_CHILD"].rotation_quaternion' not in paths

    expected = [0.4, 0.5, 0.6, 0.7]
    for frame, height in enumerate(expected):
        bpy.context.scene.frame_set(frame)
        head = _pose_head(bpy, armature, "M_CHILD")
        assert tuple(round(value, 4) for value in head) == (0.0, 0.0, height)


def test_convert_xam_to_blend_uses_ticks_per_sample(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    model = parse_xmd(_make_xmd())
    animated = _make_animation_bytes()
    # Rewrite the header's ticks-per-sample and timeline length.
    data = bytearray(animated)
    data[0x11] = 3
    struct.pack_into("<H", data, 0x0A, 12)
    clip_path = tmp_path / "ANIM.XAM"
    clip_path.write_bytes(bytes(data))
    output = tmp_path / "ANIM.blend"

    convert_xam_to_blend(clip_path, output, model=model)

    bpy = _open_blend(output)
    armature = bpy.data.objects["skeleton"]
    action = bpy.data.actions["ANIM"]
    assert action.frame_range[:] == (0.0, 11.0)
    for frame, height in ((0, 0.4), (3, 0.5), (6, 0.6), (9, 0.7)):
        bpy.context.scene.frame_set(frame)
        head = _pose_head(bpy, armature, "M_CHILD")
        assert head[2] == pytest.approx(height, abs=1e-4)


def test_convert_xam_to_blend_handles_zero_first_sample_scale(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    root = _track(
        _vec3_channel([(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
    )
    clip_path = tmp_path / "SCALE.XAM"
    clip_path.write_bytes(
        _make_xam([("M_ROOT", None)], [root], timeline_ticks=2, ticks_per_sample=1)
    )
    output = tmp_path / "SCALE.blend"

    convert_xam_to_blend(clip_path, output)

    bpy = _open_blend(output)
    assert bpy.data.actions["SCALE"].frame_range[:] == (0.0, 1.0)


def test_convert_xam_to_blend_skips_singular_model_bone(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    identity = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    singular = (
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    model = XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="half20",
        material_names=[],
        bones=[
            XMDBone("M_ROOT", None, identity, identity),
            XMDBone("M_BAD", 0, singular, identity),
        ],
        shapes=[],
        bone_palettes=[],
    )
    root = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 0.0, 0.0), (0.0, 2.0, 0.0)]),
    )
    bad = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0), (0, 0, 0)]),
        _vec3_channel([(0.0, 1.0, 0.0), (0.0, 3.0, 0.0)]),
    )
    clip_path = tmp_path / "SINGULAR.XAM"
    clip_path.write_bytes(
        _make_xam(
            [("M_ROOT", None), ("M_BAD", 0)],
            [root + bad],
            timeline_ticks=2,
            ticks_per_sample=1,
        )
    )
    output = tmp_path / "SINGULAR.blend"

    convert_xam_to_blend(clip_path, output, model=model)

    bpy = _open_blend(output)
    action = bpy.data.actions["SINGULAR"]
    channelbag = action.layers[0].strips[0].channelbag(action.slots[0])
    paths = {curve.data_path for curve in channelbag.fcurves}
    assert 'pose.bones["M_ROOT"].location' in paths
    assert 'pose.bones["M_BAD"].location' not in paths


def test_convert_xam_to_blend_without_model_uses_clip_skeleton(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    clip_path = tmp_path / "ANIM.XAM"
    clip_path.write_bytes(_make_animation_bytes())
    output = tmp_path / "ANIM.blend"

    convert_xam_to_blend(clip_path, output)

    bpy = _open_blend(output)
    armature = bpy.data.objects["skeleton"]
    assert sorted(bone.name for bone in armature.data.bones) == [
        "M_CHILD",
        "M_ROOT",
    ]
    assert armature.animation_data.action.name == "ANIM"
    bpy.context.scene.frame_set(0)
    first = _pose_head(bpy, armature, "M_CHILD")
    bpy.context.scene.frame_set(3)
    last = _pose_head(bpy, armature, "M_CHILD")
    assert last[2] - first[2] == pytest.approx(0.3, abs=1e-4)


# -- scene conversion -----------------------------------------------------


def test_convert_scene_to_blend_links_models_and_actions(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    model = parse_xmd(_make_xmd())
    model_blend = tmp_path / "MODEL.blend"
    convert_xmd_to_blend(model, model_blend)

    clip_path = tmp_path / "ANIM.XAM"
    clip_path.write_bytes(_make_animation_bytes())
    animation_blend = tmp_path / "ANIM.blend"
    convert_xam_to_blend(clip_path, animation_blend, model=model)

    scene_blend = tmp_path / "SCENE.blend"
    convert_scene_to_blend(
        [
            SceneBlendEntity(
                "Hero", model_blend, animation_blend, "ANIM"
            ),
            SceneBlendEntity("Static", model_blend, None, None),
        ],
        scene_blend,
    )

    bpy = _open_blend(scene_blend)
    libraries = {
        Path(bpy.path.abspath(library.filepath)).resolve()
        for library in bpy.data.libraries
    }
    assert libraries == {model_blend.resolve(), animation_blend.resolve()}

    hero = bpy.data.collections["Hero"]
    static = bpy.data.collections["Static"]
    assert sorted(obj.type for obj in hero.objects) == ["ARMATURE", "MESH"]
    assert sorted(obj.type for obj in static.objects) == ["ARMATURE", "MESH"]

    hero_armature = next(obj for obj in hero.objects if obj.type == "ARMATURE")
    hero_mesh = next(obj for obj in hero.objects if obj.type == "MESH")
    assert hero_armature.library is None
    assert hero_armature.data.library is not None
    assert hero_mesh.library is None
    assert hero_mesh.data.library is not None
    assert hero_mesh.modifiers[0].object == hero_armature

    action = bpy.data.actions["ANIM"]
    assert action.library is not None
    assert hero_armature.animation_data.action == action
    assert hero_armature.animation_data.action_slot == action.slots[0]

    static_armature = next(
        obj for obj in static.objects if obj.type == "ARMATURE"
    )
    assert static_armature.animation_data is None

    bpy.context.scene.frame_set(0)
    first = _pose_head(bpy, hero_armature, "M_CHILD")
    bpy.context.scene.frame_set(3)
    last = _pose_head(bpy, hero_armature, "M_CHILD")
    assert first[2] == pytest.approx(0.4, abs=1e-4)
    assert last[2] == pytest.approx(0.7, abs=1e-4)
    assert bpy.context.scene.frame_start == 0
    assert bpy.context.scene.frame_end == 3
    assert bpy.context.scene.render.fps == 60


def test_convert_scene_to_blend_shares_actions_between_entities(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    model = parse_xmd(_make_xmd())
    model_blend = tmp_path / "MODEL.blend"
    convert_xmd_to_blend(model, model_blend)
    clip_path = tmp_path / "ANIM.XAM"
    clip_path.write_bytes(_make_animation_bytes())
    animation_blend = tmp_path / "ANIM.blend"
    convert_xam_to_blend(clip_path, animation_blend, model=model)

    scene_blend = tmp_path / "SCENE.blend"
    convert_scene_to_blend(
        [
            SceneBlendEntity("A", model_blend, animation_blend, "ANIM"),
            SceneBlendEntity("B", model_blend, animation_blend, "ANIM"),
        ],
        scene_blend,
    )

    bpy = _open_blend(scene_blend)
    assert len(bpy.data.actions) == 1
    action = bpy.data.actions["ANIM"]
    armatures = [
        next(
            obj
            for obj in bpy.data.collections[name].objects
            if obj.type == "ARMATURE"
        )
        for name in ("A", "B")
    ]
    assert armatures[0] is not armatures[1]
    assert armatures[0].animation_data.action == action
    assert armatures[1].animation_data.action == action


# -- convert_paths integration -------------------------------------------


def test_convert_paths_converts_scene_and_assets(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    source = tmp_path / "src"
    nested = source / "00"
    nested.mkdir(parents=True)
    (nested / "MODEL.XMD").write_bytes(_make_xmd())
    (nested / "ANIM.XAM").write_bytes(_make_animation_bytes())
    # XCM/XFE share the XAM magic but are not XAM animation clips.
    (nested / "CAMERA.XCM").write_bytes(b"XAM2" + b"\0" * 64)
    (nested / "D00.XPF").write_bytes(
        _make_xpf(
            [
                (
                    "Hero",
                    "V:/UPDATA/SCENE/00/MODEL.XMD",
                    "V:/UPDATA/SCENE/00/ANIM.XAM",
                )
            ]
        )
    )

    out = tmp_path / "out"
    written = convert_paths(
        [source],
        out,
        jobs=2,
        settings=ConversionSettings(output_format_model="blend"),
    )
    assert {path.relative_to(out).as_posix() for path in written} == {
        "00/MODEL.blend",
        "00/ANIM.blend",
        "00/D00.blend",
    }
    scene_path = out / "00" / "D00.blend"
    bpy = _open_blend(scene_path)
    libraries = {
        Path(bpy.path.abspath(library.filepath)).resolve()
        for library in bpy.data.libraries
    }
    assert libraries == {
        (out / "00" / "MODEL.blend").resolve(),
        (out / "00" / "ANIM.blend").resolve(),
    }
    hero = bpy.data.collections["Hero"]
    armature = next(obj for obj in hero.objects if obj.type == "ARMATURE")
    assert armature.animation_data.action.library is not None


def test_convert_paths_scene_requires_blend_models(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(_make_xmd())
    (source / "D00.XPF").write_bytes(
        _make_xpf([("Hero", "V:/UPDATA/SCENE/00/MODEL.XMD", None)])
    )
    with pytest.raises(ConversionError, match="blend"):
        convert_paths([source], tmp_path / "out", jobs=1)


def test_convert_paths_single_scene_discovers_local_assets(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(_make_xmd())
    (source / "ANIM.XAM").write_bytes(_make_animation_bytes())
    (source / "D00.XPF").write_bytes(
        _make_xpf(
            [
                (
                    "Hero",
                    "V:/UPDATA/SCENE/00/MODEL.XMD",
                    "V:/UPDATA/SCENE/00/ANIM.XAM",
                )
            ]
        )
    )

    out = tmp_path / "out"
    scene_path = out / "scene.blend"
    written = convert_paths(
        [source / "D00.XPF"],
        scene_path,
        jobs=1,
        settings=ConversionSettings(output_format_model="blend"),
    )
    assert {path.name for path in written} == {
        "scene.blend",
        "MODEL.blend",
        "ANIM.blend",
    }
    assert scene_path.is_file()

    bpy = _open_blend(scene_path)
    libraries = {
        Path(bpy.path.abspath(library.filepath)).resolve()
        for library in bpy.data.libraries
    }
    assert libraries == {
        (out / "MODEL.blend").resolve(),
        (out / "ANIM.blend").resolve(),
    }


def test_convert_paths_standalone_xam_uses_same_directory_model(
    tmp_path: Path,
) -> None:
    pytest.importorskip("bpy")
    source = tmp_path / "src"
    source.mkdir()
    (source / "MODEL.XMD").write_bytes(_make_xmd())
    (source / "ANIM.XAM").write_bytes(_make_animation_bytes())

    out = tmp_path / "out"
    convert_paths(
        [source],
        out,
        jobs=1,
        settings=ConversionSettings(output_format_model="blend"),
    )
    bpy = _open_blend(out / "ANIM.blend")
    armature = bpy.data.objects["skeleton"]
    # The action was baked against the model's rest pose (child at 0.2 m)
    # rather than the clip's first sample (child at 0.4 m).
    assert armature.data.bones["M_CHILD"].head_local[2] == pytest.approx(
        0.2, abs=1e-4
    )
    bpy.context.scene.frame_set(0)
    head = _pose_head(bpy, armature, "M_CHILD")
    assert head[2] == pytest.approx(0.4, abs=1e-4)


def test_convert_paths_single_xam(tmp_path: Path) -> None:
    pytest.importorskip("bpy")
    source = tmp_path / "ANIM.XAM"
    source.write_bytes(_make_animation_bytes())
    output = tmp_path / "ANIM.blend"
    written = convert_paths([source], output, jobs=1)
    assert written == [output]
    assert output.is_file()
    bpy = _open_blend(output)
    assert bpy.data.actions["ANIM"].slots[0].target_id_type == "OBJECT"
