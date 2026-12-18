"""Tests for linking animations to models."""

from __future__ import annotations

import struct

import pytest

from dptool import (
    AssociationFormatError,
    MobSetEntry,
    NpcListEntry,
    SceneEntity,
    XAMClip,
    XAMNode,
    XMDBone,
    XMDModel,
    compatible_models,
    parse_mob_set,
    parse_npc_list,
    parse_scene_xpf,
    skeleton_matches,
    skeleton_mismatches,
)


def _clip(nodes: list[tuple[str, int | None]]) -> XAMClip:
    return XAMClip(
        size=0,
        node_count=len(nodes),
        timeline_ticks=0,
        flags1=0,
        flags2=0,
        flags3=0,
        ticks_per_sample=1,
        header_vector=(0.0, 0.0, 0.0),
        node_table_offset=0,
        first_block_offset=0,
        block_sample_capacity=0,
        nodes=tuple(XAMNode(name, parent) for name, parent in nodes),
        blocks=(),
    )


def _model(bones: list[tuple[str, int | None]]) -> XMDModel:
    return XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="half20",
        material_names=[],
        bones=[
            XMDBone(name, parent, (0.0,) * 16, (0.0,) * 16)
            for name, parent in bones
        ],
        shapes=[],
        bone_palettes=[],
    )


def _prm(field_widths: str, records: list[bytes]) -> bytes:
    header = struct.pack("<I", len(field_widths)) + field_widths.encode("ascii")
    header += b"\0" * (((len(header) + 4) & ~3) - len(header))
    header += struct.pack("<I", len(records))
    return header + b"".join(records)


def _put_name(target: bytearray, offset: int, name: str, width: int) -> None:
    encoded = name.encode("cp932")[:width].ljust(width, b"\0")
    target[offset : offset + width] = encoded


def test_skeleton_matches_ignores_extra_model_bones() -> None:
    clip = _clip([("M_ROOT", None), ("N_HIP", 0), ("N_HEAD", 1)])
    model = _model(
        [
            ("M_ROOT", None),
            ("N_HIP", 0),
            ("N_HEAD", 1),
            ("PR_HAIR01", 2),
        ]
    )

    assert skeleton_matches(clip, model)
    assert skeleton_mismatches(clip, model) == ()
    assert compatible_models(clip, [model]) == [model]


def test_skeleton_mismatches_missing_bone_and_parent() -> None:
    clip = _clip([("M_ROOT", None), ("N_HIP", 0), ("N_HEAD", 1), ("N_TAIL", 1)])
    model = _model(
        [
            ("M_ROOT", None),
            ("M_CENTER", 0),
            ("N_HIP", 0),
            ("N_HEAD", 1),
        ]
    )

    assert not skeleton_matches(clip, model)
    assert not skeleton_matches(clip, model, strict=True)
    assert skeleton_mismatches(clip, model) == (
        "N_HEAD: parent is 'M_CENTER', expected 'N_HIP'",
        "N_TAIL: missing bone",
    )


def test_skeleton_matches_tolerates_parent_difference_unless_strict() -> None:
    clip = _clip([("M_ROOT", None), ("NT_JAW", 0), ("N_TONG01", 1)])
    model = _model([("M_ROOT", None), ("NT_JAW", 0), ("N_TONG01", 0)])

    assert skeleton_matches(clip, model)
    assert not skeleton_matches(clip, model, strict=True)
    assert skeleton_mismatches(clip, model) == (
        "N_TONG01: parent is 'M_ROOT', expected 'NT_JAW'",
    )


def test_parse_npc_list_links_model_prefix_and_motions() -> None:
    widths = "1" * 32 + "4" * 4 + "1" * 8 + "2" * 16 + "1" * 80
    record = bytearray(sum(map(int, widths)))
    _put_name(record, 0, "becky", 16)
    _put_name(record, 16, "becky", 16)
    record[48] = 1
    record[49] = 3
    for slot, motion in enumerate(["nm13g001", "nm13g002", "nr11g003"]):
        _put_name(record, 88 + slot * 10, motion, 10)

    entries = parse_npc_list(_prm(widths, [bytes(record)]))

    assert entries == (
        NpcListEntry(
            name="becky",
            category=1,
            model_index=3,
            motions=("nm13g001", "nm13g002", "nr11g003"),
        ),
    )
    assert entries[0].model_prefix == "CNF03"


@pytest.mark.parametrize(
    ("category", "index", "prefix"),
    [(0, 1, "CNM01"), (2, 4, "CNC04"), (3, 1, "CEN01"), (4, 2, "CBS02"), (5, 1, "CAN01")],
)
def test_npc_list_model_prefix_categories(
    category: int, index: int, prefix: str
) -> None:
    entry = NpcListEntry("test", category, index, ())
    assert entry.model_prefix == prefix


def test_parse_mob_set_links_model_and_action_names() -> None:
    widths = "1111" + "4444" + "1" * 68
    first = bytearray(88)
    _put_name(first, 20, "CMM0111", 12)
    _put_name(first, 32, "CMM0111", 12)
    _put_name(first, 44, "P001G001", 12)
    second = bytearray(88)
    _put_name(second, 20, "CMF0221", 12)
    _put_name(second, 32, "CMF0221", 12)
    _put_name(second, 56, "koroshiai2", 12)

    entries = parse_mob_set(_prm(widths, [bytes(first), bytes(second)]))

    assert entries == (
        MobSetEntry("CMM0111", ("P001G001",)),
        MobSetEntry("CMF0221", ("koroshiai2",)),
    )


def test_parse_scene_xpf_extracts_model_and_animation_paths() -> None:
    record = bytearray(0x618)
    _put_name(record, 0, "OR_b No.05", 64)
    _put_name(record, 0x104, "V:/updata/scene/00/CNF0171.XMD", 0x104)
    _put_name(record, 0x208, "V:/updata/scene/00/CNF0171.XPC", 0x104)
    _put_name(record, 0x30C, "V:/updata/scene/00/EM03.XAM", 0x104)
    _put_name(record, 0x410, "V:/updata/scene/00/CNF01.XFE", 0x104)
    _put_name(record, 0x514, "V:/updata/scene/00/EM03.XCA", 0x104)

    entities = parse_scene_xpf(b"\0" * 0x80 + bytes(record))

    assert entities == (
        SceneEntity(
            label="OR_b No.05",
            model="V:/updata/scene/00/CNF0171.XMD",
            animation="V:/updata/scene/00/EM03.XAM",
            facial_rig="V:/updata/scene/00/CNF01.XFE",
            facial_animation="V:/updata/scene/00/EM03.XCA",
        ),
    )


def test_association_parsers_reject_invalid_data() -> None:
    with pytest.raises(AssociationFormatError):
        parse_npc_list(b"bad")
    with pytest.raises(AssociationFormatError):
        parse_mob_set(b"bad")
    with pytest.raises(AssociationFormatError):
        parse_scene_xpf(b"bad")
