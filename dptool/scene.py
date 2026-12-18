"""Helpers for linking XAM animations to XMD models.

XAM clips do not store a model name.  A model can play a clip when the clip's
node names and parent links fit the model's bone hierarchy.  Character links
that cannot be recovered from the skeleton alone are stored in game tables and
scene records: ``NPC_LIST.PRM`` maps named NPCs to model prefixes and motion
stems, ``MOB_SET.PRM`` maps mob model stems to action names, and ``*.XPF``
scene files pair model and animation asset paths.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterable

from .xam import XAMClip
from .xmd import XMDModel

__all__ = [
    "AssociationFormatError",
    "MobSetEntry",
    "NpcListEntry",
    "SceneEntity",
    "compatible_models",
    "parse_mob_set",
    "parse_npc_list",
    "parse_scene_xpf",
    "skeleton_matches",
    "skeleton_mismatches",
]

_NAME_ENCODING = "cp932"
_XPF_HEADER_SIZE = 0x80
_XPF_RECORD_SIZE = 0x618
_XPF_SLOT_SIZE = 0x104
_XPF_SLOT_OFFSETS = (0x104, 0x208, 0x30C, 0x410, 0x514)

_NPC_MODEL_CLASSES = ("NM", "NF", "NC", "EN", "BS", "AN")
_NPC_MOTION_OFFSET = 88
_NPC_MOTION_SLOT_SIZE = 10
_NPC_MOTION_SLOTS = 8
_MOB_SET_MODEL_OFFSETS = (20, 32)
_MOB_SET_ACTION_OFFSETS = (44, 56)


class AssociationFormatError(ValueError):
    """Raised when an association table or scene record cannot be parsed."""


def _model_parents(model: XMDModel) -> dict[str, str | None]:
    parents: dict[str, str | None] = {}
    for bone in model.bones:
        parent = None if bone.parent is None else model.bones[bone.parent].name
        parents[bone.name] = parent
    return parents


def skeleton_mismatches(clip: XAMClip, model: XMDModel) -> tuple[str, ...]:
    """Return missing-bone and parent-mismatch descriptions for ``model``.

    Problems are reported in clip node order.  A few models parent a bone
    differently from a clip (for example the tongue base); those are still
    usable by name, so :func:`skeleton_matches` only rejects missing bones
    unless ``strict`` is requested.
    """
    model_parents = _model_parents(model)

    problems: list[str] = []
    for node in clip.nodes:
        expected_parent = (
            None if node.parent is None else clip.nodes[node.parent].name
        )
        if node.name not in model_parents:
            problems.append(f"{node.name}: missing bone")
        elif model_parents[node.name] != expected_parent:
            actual_parent = model_parents[node.name]
            problems.append(
                f"{node.name}: parent is {actual_parent!r}, "
                f"expected {expected_parent!r}"
            )
    return tuple(problems)


def skeleton_matches(
    clip: XAMClip, model: XMDModel, *, strict: bool = False
) -> bool:
    """Whether every node in ``clip`` has a matching bone in ``model``.

    By default only bone names are required.  Pass ``strict=True`` to also
    require identical parent links.
    """
    model_parents = _model_parents(model)
    for node in clip.nodes:
        if node.name not in model_parents:
            return False
        if strict:
            expected_parent = (
                None if node.parent is None else clip.nodes[node.parent].name
            )
            if model_parents[node.name] != expected_parent:
                return False
    return True


def compatible_models(
    clip: XAMClip, models: Iterable[XMDModel], *, strict: bool = False
) -> list[XMDModel]:
    """Return the models whose skeletons can play ``clip``."""
    return [model for model in models if skeleton_matches(clip, model, strict=strict)]


def _decode_name(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode(_NAME_ENCODING, errors="replace")


def _read_prm_records(data: bytes) -> tuple[tuple[int, ...], list[bytes]]:
    if len(data) < 8:
        raise AssociationFormatError("truncated PRM header")
    field_count = struct.unpack_from("<I", data, 0)[0]
    if field_count == 0 or 4 + field_count > len(data):
        raise AssociationFormatError("PRM field table lies outside the file")
    widths = tuple(char - 48 for char in data[4 : 4 + field_count])
    if any(width not in (1, 2, 4) for width in widths):
        raise AssociationFormatError("PRM has an invalid field width table")

    # The field table is followed by a NUL terminator and padding to a 4-byte
    # boundary, then the record count.
    count_offset = (4 + field_count + 1 + 3) & ~3
    if count_offset + 4 > len(data):
        raise AssociationFormatError("truncated PRM record count")
    record_count = struct.unpack_from("<I", data, count_offset)[0]
    record_size = sum(widths)
    start = count_offset + 4
    end = start + record_count * record_size
    if end > len(data):
        raise AssociationFormatError("PRM records lie outside the file")

    records = [
        data[start + index * record_size : start + (index + 1) * record_size]
        for index in range(record_count)
    ]
    return widths, records


def _slot_string(record: bytes, offset: int, width: int) -> str:
    return _decode_name(record[offset : offset + width])


@dataclass(frozen=True)
class NpcListEntry:
    """One named NPC from ``NPC_LIST.PRM``."""

    name: str
    #: Character class index: 0 = NM, 1 = NF, 2 = NC, 3 = EN, 4 = BS, 5 = AN.
    category: int
    #: Model number within the category (1-based).
    model_index: int
    #: Motion stems assigned to the NPC, in slot order.
    motions: tuple[str, ...]

    @property
    def model_prefix(self) -> str | None:
        """Model stem prefix shared by the NPC's model files, e.g. ``CNF02``."""
        if self.model_index <= 0 or not 0 <= self.category < len(_NPC_MODEL_CLASSES):
            return None
        return f"C{_NPC_MODEL_CLASSES[self.category]}{self.model_index:02d}"


def parse_npc_list(data: bytes) -> tuple[NpcListEntry, ...]:
    """Parse ``NPC_LIST.PRM`` into named NPC model and motion links."""
    widths, records = _read_prm_records(data)
    if len(widths) < 140 or sum(widths[:60]) != _NPC_MOTION_OFFSET:
        raise AssociationFormatError("not an NPC_LIST table")

    entries: list[NpcListEntry] = []
    for record in records:
        motions = tuple(
            motion
            for slot in range(_NPC_MOTION_SLOTS)
            if (
                motion := _slot_string(
                    record,
                    _NPC_MOTION_OFFSET + slot * _NPC_MOTION_SLOT_SIZE,
                    _NPC_MOTION_SLOT_SIZE,
                )
            )
        )
        entries.append(
            NpcListEntry(
                name=_slot_string(record, 0, 16),
                category=record[48],
                model_index=record[49],
                motions=motions,
            )
        )
    return tuple(entries)


@dataclass(frozen=True)
class MobSetEntry:
    """One model/action link from ``MOB_SET.PRM``."""

    model: str
    actions: tuple[str, ...]


def parse_mob_set(data: bytes) -> tuple[MobSetEntry, ...]:
    """Parse ``MOB_SET.PRM`` into mob model and action-name links."""
    widths, records = _read_prm_records(data)
    if len(widths) != 76 or sum(widths[:8]) != 20:
        raise AssociationFormatError("not a MOB_SET table")

    entries: list[MobSetEntry] = []
    for record in records:
        model = next(
            (
                name
                for offset in _MOB_SET_MODEL_OFFSETS
                if (name := _slot_string(record, offset, 12))
            ),
            "",
        )
        actions = tuple(
            action
            for offset in _MOB_SET_ACTION_OFFSETS
            if (action := _slot_string(record, offset, 12))
        )
        entries.append(MobSetEntry(model, actions))
    return tuple(entries)


@dataclass(frozen=True)
class SceneEntity:
    """One entity record from a scene ``XPF`` file."""

    label: str
    model: str | None
    animation: str | None
    facial_rig: str | None
    facial_animation: str | None


def _scene_label(record: bytes) -> str:
    head = record[: _XPF_SLOT_OFFSETS[0]]
    candidates = [
        token.decode(_NAME_ENCODING, errors="replace")
        for token in head.split(b"\0")
        if len(token) >= 4 and all(32 <= byte < 127 for byte in token)
    ]
    return candidates[-1] if candidates else ""


def parse_scene_xpf(data: bytes) -> tuple[SceneEntity, ...]:
    """Parse scene entity asset references from an ``XPF`` file."""
    if len(data) < _XPF_HEADER_SIZE:
        raise AssociationFormatError("truncated XPF header")
    payload = len(data) - _XPF_HEADER_SIZE
    if payload % _XPF_RECORD_SIZE:
        raise AssociationFormatError("XPF records are not aligned")

    entities: list[SceneEntity] = []
    for index in range(payload // _XPF_RECORD_SIZE):
        start = _XPF_HEADER_SIZE + index * _XPF_RECORD_SIZE
        record = data[start : start + _XPF_RECORD_SIZE]
        paths = [
            _slot_string(record, offset, _XPF_SLOT_SIZE)
            for offset in _XPF_SLOT_OFFSETS
        ]

        def find_path(suffix: str, *, exclude: str | None = None) -> str | None:
            for path in paths:
                lower = path.lower()
                if lower.endswith(suffix) and (
                    exclude is None or not lower.endswith(exclude)
                ):
                    return path
            return None

        entities.append(
            SceneEntity(
                label=_scene_label(record),
                model=find_path(".xmd"),
                animation=find_path(".xam"),
                facial_rig=find_path(".xfe"),
                facial_animation=find_path(".xca"),
            )
        )
    return tuple(entities)
