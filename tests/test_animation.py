"""Tests for XAM and XCA animation parsing."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from dptool import (
    XAMFormatError,
    XCAFormatError,
    parse_xam,
    parse_xca,
)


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


def _quat_packed_channel(values: list[tuple[float, float, float]]) -> bytes:
    payload = bytearray()
    for x, y, z in values:
        fx = round((x + 1.0) * 1048575.0)
        fy = round((y + 1.0) * 1048575.0)
        fz = round((z + 1.0) * 1048575.0)
        u0 = fx | ((fy & 0x3FF) << 21) | (((fy >> 10) & 1) << 31)
        u1 = ((fy >> 10) & 0x7FF) | (fz << 11)
        payload += struct.pack("<II", u0, u1)
    return _padded(_channel_header(len(values), 3, 0), bytes(payload))


def _missing_channel(fmt: int) -> bytes:
    return _padded(_channel_header(0, fmt, 1), b"")


def _no_scale_channel() -> bytes:
    return _padded(_channel_header(0, 0, 2), b"")


def _track(
    scale: bytes,
    rotation: bytes,
    translation: bytes,
) -> bytes:
    return scale + rotation + translation


def _make_xam(
    nodes: list[tuple[str, int | None]],
    blocks: list[bytes],
    *,
    timeline_ticks: int,
    ticks_per_sample: int = 3,
    capacity: int = 0xFFFF,
    flags1: int = 0x6000,
    flags2: int = 0x0301,
    header_vector: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bytes:
    node_table = bytearray()
    for name, parent in nodes:
        node_table += name.encode("cp932")[:15].ljust(15, b"\0")
        node_table += bytes([0xFF if parent is None else parent])

    first_block_offset = 0x50 + len(node_table)
    encoded_blocks = bytearray()
    for payload in blocks:
        compressed = zlib.compress(payload)
        encoded_blocks += struct.pack(
            "<4sIII", b"XZP1", 16 + len(compressed), len(compressed), len(payload)
        )
        encoded_blocks += compressed

    tail = b"\xff\xff\xff\xff" + b"\0" * 12
    total_size = first_block_offset + len(encoded_blocks) + len(tail)
    header = bytearray(0x50)
    header[0:4] = b"XAM2"
    struct.pack_into("<I", header, 4, total_size)
    struct.pack_into(
        "<HHHHBB",
        header,
        8,
        len(nodes),
        timeline_ticks,
        flags1,
        flags2,
        0,
        ticks_per_sample,
    )
    struct.pack_into("<3f", header, 0x20, *header_vector)
    struct.pack_into("<II", header, 0x2C, 0x50, first_block_offset)
    struct.pack_into("<H", header, 0x4C, capacity)
    return bytes(header + node_table + encoded_blocks + tail)


def _make_xca(
    frame_count: int,
    channels: list[tuple[int, list[tuple[int, float, float]]]],
    *,
    xam_name: str = "MOTION.XAM",
    unknown_id: int = 0x12345678,
) -> bytes:
    header = bytearray(0x20)
    header[0:4] = b"XCA1"
    struct.pack_into("<HH", header, 8, frame_count, len(channels))
    struct.pack_into("<I", header, 0x0C, unknown_id)
    header[0x10:0x20] = xam_name.encode("cp932")[:16].ljust(16, b"\0")

    body = bytearray()
    for channel_id, keys in channels:
        body += struct.pack("<HH", channel_id, len(keys))
        for frame, value, tangent in keys:
            body += struct.pack("<Iff", frame, value, tangent)

    total_size = len(header) + len(body)
    struct.pack_into("<I", header, 4, total_size)
    return bytes(header + body)


def test_parse_xam_decodes_tracks_and_channels() -> None:
    root_track = _track(
        _no_scale_channel(),
        _quat_packed_channel([(0.0, 0.0, 0.0), (0.7071068, 0.0, 0.0)]),
        _vec3_channel([(0.0, 0.0, 0.0), (1.5, -2.0, 3.25)]),
    )
    child_track = _track(
        _vec3_channel([(1.0, 1.0, 1.0)]),
        _quat3_channel([(0, 0, 0), (16384, 0, 0)]),
        _missing_channel(0),
    )
    data = _make_xam(
        [("M_ROOT", None), ("M_CHILD", 0)],
        [root_track + child_track],
        timeline_ticks=6,
        ticks_per_sample=3,
        capacity=0x1234,
        header_vector=(0.25, 1.5, -2.0),
    )

    clip = parse_xam(data)

    assert clip.size == len(data)
    assert clip.node_count == 2
    assert clip.timeline_ticks == 6
    assert clip.flags1 == 0x6000
    assert clip.flags2 == 0x0301
    assert clip.flags3 == 0
    assert clip.ticks_per_sample == 3
    assert clip.header_vector == pytest.approx((0.25, 1.5, -2.0))
    assert clip.block_sample_capacity == 0x1234
    assert clip.node_names == ("M_ROOT", "M_CHILD")
    assert clip.nodes[0].parent is None
    assert clip.nodes[1].parent == 0

    assert len(clip.blocks) == 1
    block = clip.blocks[0]
    assert block.index == 0
    assert len(block.tracks) == 2

    root = block.tracks[0]
    assert root.node_index == 0
    assert root.scale.missing
    assert root.scale.format == 0
    assert root.scale.flags == 2
    assert root.rotation.count == 2
    assert root.rotation.format == 3
    assert root.rotation.animated
    np.testing.assert_allclose(
        root.rotation.values,
        [[0.0, 0.0, 0.0, 1.0], [0.7071, 0.0, 0.0, 0.7071]],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        root.translation.values,
        [[0.0, 0.0, 0.0], [1.5, -2.0, 3.25]],
    )

    child = block.tracks[1]
    assert child.node_index == 1
    assert child.scale.constant
    assert child.scale.values.tolist() == [[1.0, 1.0, 1.0]]
    assert child.rotation.format == 1
    np.testing.assert_allclose(
        child.rotation.values,
        [[0.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, 0.8660]],
        atol=1e-4,
    )
    assert child.translation.missing
    assert child.translation.values.shape == (0, 3)


def test_parse_xam_multiple_blocks() -> None:
    first = _track(
        _no_scale_channel(),
        _quat3_channel([(0, 0, 0)]),
        _vec3_channel([(1.0, 2.0, 3.0)]),
    )
    second = _track(
        _no_scale_channel(),
        _missing_channel(1),
        _vec3_channel([(4.0, 5.0, 6.0), (7.0, 8.0, 9.0)]),
    )
    data = _make_xam(
        [("M_ROOT", None)],
        [first, second],
        timeline_ticks=6,
        ticks_per_sample=1,
        capacity=4,
    )

    clip = parse_xam(data)

    assert len(clip.blocks) == 2
    assert clip.blocks[0].index == 0
    assert clip.blocks[1].index == 1
    assert clip.blocks[0].offset < clip.blocks[1].offset
    assert clip.blocks[0].tracks[0].translation.count == 1
    assert clip.blocks[1].tracks[0].rotation.missing
    np.testing.assert_allclose(
        clip.blocks[1].tracks[0].translation.values,
        [[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
    )


def test_parse_xam_rejects_invalid_data() -> None:
    with pytest.raises(XAMFormatError):
        parse_xam(b"nope" * 32)

    with pytest.raises(XAMFormatError):
        parse_xam(b"XAM2" + b"\0" * 40)


def test_parse_xca_channels_and_keys() -> None:
    data = _make_xca(
        10,
        [
            (0, [(0, 0.0, 0.0), (9, 1.0, 0.0)]),
            (1, [(4, 0.5, 0.0)]),
        ],
        xam_name="B1E2G002.XAM",
        unknown_id=0xAABBCCDD,
    )

    animation = parse_xca(data)

    assert animation.size == len(data)
    assert animation.frame_count == 10
    assert animation.channel_count == 2
    assert animation.unknown_id == 0xAABBCCDD
    assert animation.xam_name == "B1E2G002.XAM"
    assert animation.xam_stem == "B1E2G002"
    assert [channel.channel_id for channel in animation.channels] == [0, 1]

    first = animation.channels[0]
    assert [(key.frame, key.value, key.tangent) for key in first.keys] == [
        (0, 0.0, 0.0),
        (9, 1.0, 0.0),
    ]
    assert animation.channels[1].keys[0].frame == 4
    assert animation.channels[1].keys[0].value == pytest.approx(0.5)


def test_parse_xca_rejects_invalid_data() -> None:
    with pytest.raises(XCAFormatError):
        parse_xca(b"nope" * 8)

    bad_frame = _make_xca(10, [(0, [(11, 1.0, 0.0)])])
    with pytest.raises(XCAFormatError):
        parse_xca(bad_frame)


def test_parse_xca_allows_key_at_frame_count() -> None:
    animation = parse_xca(_make_xca(10, [(0, [(10, 1.0, 0.0)])]))
    assert animation.channels[0].keys[0].frame == 10


def test_parse_animation_from_file(tmp_path: Path) -> None:
    xam_path = tmp_path / "clip.XAM"
    xca_path = tmp_path / "clip.XCA"
    xam_path.write_bytes(
        _make_xam(
            [("M_ROOT", None)],
            [
                _track(
                    _no_scale_channel(),
                    _quat3_channel([(0, 0, 0)]),
                    _vec3_channel([(0.0, 0.0, 0.0)]),
                )
            ],
            timeline_ticks=1,
            ticks_per_sample=1,
        )
    )
    xca_path.write_bytes(_make_xca(1, [(0, [(0, 0.0, 0.0)])], xam_name="clip.XAM"))

    from dptool import XAMClip, XCAAnimation

    assert isinstance(XAMClip.from_file(xam_path), XAMClip)
    assert isinstance(XCAAnimation.from_file(xca_path), XCAAnimation)
