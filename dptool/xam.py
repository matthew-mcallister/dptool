"""Parser for Deadly Premonition ``XAM`` animation clips (magic ``XAM2``).

An XAM clip stores local transform animation for a node hierarchy.  The same
container is used for character skeletons, props, doors, and scene objects.

File layout
-----------
The file starts with a 0x50-byte header followed by a table of 16-byte nodes
and one or more ``XZP1`` zlib blocks::

    0x00  char[4]  "XAM2"
    0x04  u32      file size
    0x08  u16      node count
    0x0a  u16      timeline length in ticks
    0x0c  u16      flags 1
    0x0e  u16      flags 2
    0x10  u8       flags 3
    0x11  u8       ticks per stored sample (observed 1 or 3)
    0x20  float[3] unknown header vector
    0x2c  u32      node table offset (normally 0x50)
    0x30  u32      first XZP1 block offset
    0x4c  u16      full-block sample capacity, or 0xffff
    0x50  node[]   node table

Each node is a 15-byte cp932 name followed by a parent index byte; ``0xff``
marks a root node.  The names match the core skeleton names used by XMD models,
though a model may add extra hair, facial, or accessory bones.

Each XZP1 block has a 16-byte header (``"XZP1"`` plus block, compressed, and
uncompressed sizes) followed by a zlib stream.  After the last block the file
ends with a 16-byte ``0xffffffff`` terminator.  A block contains one contiguous
time slice of the clip.

Decompressed block layout
-------------------------
A block is a sequence of node tracks in node-table order.  Every track stores
three channels, in this order: scale, rotation, translation.  Each channel
starts with ``u16 count, u8 format, u8 flags`` followed by ``count`` samples,
padded to a 4-byte boundary:

* ``format 0``: three float32 values (vec3 for scale/translation)
* ``format 1``: three int16 values, a quaternion x/y/z divided by 32767
* ``format 3``: three 21-bit unsigned fixed-point values packed into two
  little-endian uint32 words, representing a quaternion x/y/z

Format 1 omits the quaternion w component; this parser reconstructs a
non-negative w from the unit-length constraint.  Format 3 likewise omits w.
Its three fields are offset-binary: ``0xFFFFF`` is zero and ``0x1FFFFE`` is one,
with a full scale of ``1048575``.  A channel with ``count == 0`` and
``flags == 1`` has no data.  The bytes ``00 00 00 02`` appear in the scale
slot when a node has no scale channel; they decode as count 0, format 0,
flags 2.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "XAMBlock",
    "XAMChannel",
    "XAMClip",
    "XAMFormatError",
    "XAMNode",
    "XAMTrack",
    "parse_xam",
]

_XAM_MAGIC = b"XAM2"
_HEADER_SIZE = 0x50
_NODE_SIZE = 16
_BLOCK_MAGIC = b"XZP1"
_BLOCK_HEADER_SIZE = 16
_NAME_ENCODING = "cp932"

# Runtime decoder map from DP.exe (32-bit PE, image base 0x400000):
# - CRdMotion type descriptor 0x8859d4; vtable 0x76e69c.
# - Key decoder 0x6b9900: format switch at 0x6b9987, format 1 at 0x6b9a37,
#   format 3 at 0x6b9b5c.  Format 3 uses mask 0x1FFFFF, bias 0xFFFFF, and
#   the scale double 1048575.0 at 0x826938, then reconstructs w from sqrt.
# - Block/sample fetch helpers 0x6b9520 and 0x6b92d0; track update 0x6b8080
#   reads the clip header fields at offsets 0x08, 0x0a, 0x0c, and 0x4c.
# - Sampling calls D3DXQuaternionSlerp then D3DXQuaternionNormalize at
#   0x6b8619 / 0x6b862c (also 0x6b98c2 / 0x6b98d5).
_QUATERNION_SCALE = 32767.0
_PACKED_QUATERNION_MASK = 0x1FFFFF
_PACKED_QUATERNION_BIAS = 0xFFFFF
_PACKED_QUATERNION_SCALE = 1048575.0

#: Format width in bytes and whether the values represent a vec3 or quaternion.
_CHANNEL_FORMATS: dict[int, tuple[int, int]] = {
    0: (12, 3),
    1: (6, 4),
    3: (8, 4),
}


class XAMFormatError(ValueError):
    """Raised when a file does not look like a valid XAM animation clip."""


@dataclass(frozen=True)
class XAMNode:
    """One node in an XAM clip's transform hierarchy."""

    name: str
    #: Index of the parent node, or ``None`` for a root node.
    parent: int | None


@dataclass(frozen=True)
class XAMChannel:
    """One uniformly sampled transform channel."""

    count: int
    #: Stored channel format: 0 = vec3, 1 = xyz quaternion, 3 = packed xyz quaternion.
    format: int
    flags: int
    #: Decoded float32 values.  Shape is ``(count, 3)`` for vec3 channels and
    #: ``(count, 4)`` for quaternions.
    values: np.ndarray

    @property
    def missing(self) -> bool:
        """Whether the channel has no samples."""
        return self.count == 0

    @property
    def constant(self) -> bool:
        """Whether the channel stores a single constant sample."""
        return self.count == 1

    @property
    def animated(self) -> bool:
        """Whether the channel stores more than one sample."""
        return self.count > 1


@dataclass(frozen=True)
class XAMTrack:
    """The three transform channels for one node in an animation block."""

    node_index: int
    scale: XAMChannel
    rotation: XAMChannel
    translation: XAMChannel


@dataclass(frozen=True)
class XAMBlock:
    """One compressed time slice of an animation clip."""

    index: int
    #: Offset of the XZP1 header in the XAM file.
    offset: int
    block_size: int
    compressed_size: int
    uncompressed_size: int
    tracks: tuple[XAMTrack, ...]


@dataclass(frozen=True)
class XAMClip:
    """A parsed XAM animation clip."""

    size: int
    node_count: int
    #: Length of the clip's timeline in ticks.
    timeline_ticks: int
    flags1: int
    flags2: int
    flags3: int
    #: Number of timeline ticks between stored samples (observed 1 or 3).
    ticks_per_sample: int
    #: Unknown 12-byte/three-float header value.
    header_vector: tuple[float, float, float]
    node_table_offset: int
    first_block_offset: int
    #: Sample capacity of a full block, or 0xffff when not set.
    block_sample_capacity: int
    nodes: tuple[XAMNode, ...]
    blocks: tuple[XAMBlock, ...]

    @classmethod
    def from_bytes(cls, data: bytes) -> "XAMClip":
        return _parse_xam(data)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "XAMClip":
        return _parse_xam(Path(path).read_bytes())

    @property
    def node_names(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.nodes)


def parse_xam(data: bytes) -> XAMClip:
    """Parse XAM animation clip bytes."""
    return XAMClip.from_bytes(data)


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


def _decode_channel_values(
    data: bytes, offset: int, count: int, channel_format: int
) -> np.ndarray:
    if count == 0:
        components = 3 if channel_format == 0 else 4
        return np.empty((0, components), dtype=np.float32)

    if channel_format == 0:
        return (
            np.frombuffer(data, dtype="<f4", count=count * 3, offset=offset)
            .reshape(count, 3)
            .copy()
        )

    if channel_format == 1:
        raw = (
            np.frombuffer(data, dtype="<i2", count=count * 3, offset=offset)
            .reshape(count, 3)
            .astype(np.float32)
            / _QUATERNION_SCALE
        )
        w = np.sqrt(np.maximum(0.0, 1.0 - np.sum(raw * raw, axis=1)))
        return np.column_stack((raw, w)).astype(np.float32)

    if channel_format == 3:
        words = (
            np.frombuffer(data, dtype="<u4", count=count * 2, offset=offset)
            .reshape(count, 2)
            .astype(np.uint64)
        )
        u0 = words[:, 0]
        u1 = words[:, 1]
        # The engine extracts the middle field with
        #   (u0 >> 21) | (u1 << 10)
        # The shifted values overlap at bit 10; stored data duplicates that
        # boundary bit in u0 bit 31 and u1 bit 0, so the OR is lossless.
        fx = (u0 & _PACKED_QUATERNION_MASK).astype(np.int64)
        fy = (
            ((u0 >> np.uint64(21)) | (u1 << np.uint64(10)))
            & _PACKED_QUATERNION_MASK
        ).astype(np.int64)
        fz = ((u1 >> np.uint64(11)) & _PACKED_QUATERNION_MASK).astype(np.int64)
        xyz = (
            np.stack((fx, fy, fz), axis=1) - _PACKED_QUATERNION_BIAS
        ) / _PACKED_QUATERNION_SCALE
        # The engine takes the negative root; like format 1, the parser
        # returns the non-negative root because q and -q are the same rotation.
        w = np.sqrt(np.maximum(0.0, 1.0 - np.sum(xyz * xyz, axis=1)))
        return np.column_stack((xyz, w)).astype(np.float32)

    raise ValueError(f"unsupported channel format {channel_format}")


def _parse_channel(
    data: bytes,
    offset: int,
    *,
    node_index: int,
    channel_name: str,
    allowed_formats: tuple[int, ...],
) -> tuple[XAMChannel, int]:
    if offset + 4 > len(data):
        raise XAMFormatError(
            f"truncated {channel_name} channel header for node {node_index}"
        )
    count, channel_format, flags = struct.unpack_from("<HBB", data, offset)
    offset += 4
    if channel_format not in _CHANNEL_FORMATS:
        raise XAMFormatError(
            f"node {node_index} {channel_name} channel has unsupported "
            f"format {channel_format}"
        )
    if channel_format not in allowed_formats:
        raise XAMFormatError(
            f"node {node_index} {channel_name} channel has invalid "
            f"format {channel_format}"
        )

    width, _components = _CHANNEL_FORMATS[channel_format]
    end = offset + count * width
    if end > len(data):
        raise XAMFormatError(
            f"node {node_index} {channel_name} channel exceeds block data"
        )
    values = _decode_channel_values(data, offset, count, channel_format)
    offset = _align4(end)
    if offset > len(data):
        raise XAMFormatError(
            f"node {node_index} {channel_name} channel padding exceeds block data"
        )
    return XAMChannel(count, channel_format, flags, values), offset


def _parse_track(data: bytes, offset: int, node_index: int) -> tuple[XAMTrack, int]:
    scale, offset = _parse_channel(
        data,
        offset,
        node_index=node_index,
        channel_name="scale",
        allowed_formats=(0,),
    )
    rotation, offset = _parse_channel(
        data,
        offset,
        node_index=node_index,
        channel_name="rotation",
        allowed_formats=(1, 3),
    )
    translation, offset = _parse_channel(
        data,
        offset,
        node_index=node_index,
        channel_name="translation",
        allowed_formats=(0,),
    )
    return XAMTrack(node_index, scale, rotation, translation), offset


def _parse_block_payload(data: bytes, node_count: int, block_index: int) -> tuple[XAMTrack, ...]:
    offset = 0
    tracks: list[XAMTrack] = []
    for node_index in range(node_count):
        track, offset = _parse_track(data, offset, node_index)
        tracks.append(track)
    if offset != len(data):
        raise XAMFormatError(
            f"block {block_index} has {len(data) - offset} unexpected trailing bytes"
        )
    return tuple(tracks)


def _parse_nodes(data: bytes, node_table_offset: int, node_count: int) -> tuple[XAMNode, ...]:
    table_end = node_table_offset + node_count * _NODE_SIZE
    if table_end > len(data):
        raise XAMFormatError("node table lies outside the file")
    nodes: list[XAMNode] = []
    for index in range(node_count):
        start = node_table_offset + index * _NODE_SIZE
        entry = data[start : start + _NODE_SIZE]
        name = entry[:15].split(b"\0", 1)[0].decode(_NAME_ENCODING, errors="replace")
        parent_byte = entry[15]
        if parent_byte == 0xFF:
            parent = None
        elif parent_byte < node_count:
            parent = parent_byte
        else:
            raise XAMFormatError(
                f"node {index} has out-of-range parent index {parent_byte}"
            )
        nodes.append(XAMNode(name, parent))
    return tuple(nodes)


def _parse_xam(raw: bytes) -> XAMClip:
    data = bytes(raw)
    if len(data) < _HEADER_SIZE:
        raise XAMFormatError("truncated XAM header")
    if data[:4] != _XAM_MAGIC:
        raise XAMFormatError(f"not an XAM animation clip (magic {data[:4]!r})")

    file_size = _u32(data, 4)
    if file_size and file_size > len(data):
        raise XAMFormatError(
            f"XAM claims {file_size} bytes but payload is {len(data)}"
        )

    node_count = _u16(data, 8)
    timeline_ticks = _u16(data, 0x0A)
    flags1 = _u16(data, 0x0C)
    flags2 = _u16(data, 0x0E)
    flags3 = data[0x10]
    ticks_per_sample = data[0x11]
    if ticks_per_sample == 0:
        raise XAMFormatError("XAM has a zero ticks-per-sample value")
    header_vector = struct.unpack_from("<3f", data, 0x20)
    node_table_offset = _u32(data, 0x2C)
    first_block_offset = _u32(data, 0x30)
    block_sample_capacity = _u16(data, 0x4C)

    nodes = _parse_nodes(data, node_table_offset, node_count)

    blocks: list[XAMBlock] = []
    offset = first_block_offset
    while offset + 4 <= len(data) and data[offset : offset + 4] == _BLOCK_MAGIC:
        if offset + _BLOCK_HEADER_SIZE > len(data):
            raise XAMFormatError(
                f"truncated XZP1 header at offset {offset:#x}"
            )
        _magic, block_size, compressed_size, uncompressed_size = struct.unpack_from(
            "<4sIII", data, offset
        )
        if block_size < _BLOCK_HEADER_SIZE or offset + block_size > len(data):
            raise XAMFormatError(
                f"XZP1 block at offset {offset:#x} lies outside the file"
            )
        if compressed_size > block_size - _BLOCK_HEADER_SIZE:
            raise XAMFormatError(
                f"XZP1 block at offset {offset:#x} has an invalid compressed size"
            )
        compressed = data[
            offset + _BLOCK_HEADER_SIZE : offset + _BLOCK_HEADER_SIZE + compressed_size
        ]
        try:
            payload = zlib.decompress(compressed)
        except zlib.error as exc:
            raise XAMFormatError(
                f"cannot decompress XZP1 block at offset {offset:#x}: {exc}"
            ) from exc
        if uncompressed_size and len(payload) != uncompressed_size:
            raise XAMFormatError(
                f"XZP1 block at offset {offset:#x} size mismatch: "
                f"header says {uncompressed_size}, got {len(payload)}"
            )
        tracks = _parse_block_payload(payload, node_count, len(blocks))
        blocks.append(
            XAMBlock(
                index=len(blocks),
                offset=offset,
                block_size=block_size,
                compressed_size=compressed_size,
                uncompressed_size=uncompressed_size,
                tracks=tracks,
            )
        )
        offset += block_size

    if not blocks:
        raise XAMFormatError("XAM file contains no XZP1 animation blocks")

    return XAMClip(
        size=len(data),
        node_count=node_count,
        timeline_ticks=timeline_ticks,
        flags1=flags1,
        flags2=flags2,
        flags3=flags3,
        ticks_per_sample=ticks_per_sample,
        header_vector=header_vector,
        node_table_offset=node_table_offset,
        first_block_offset=first_block_offset,
        block_sample_capacity=block_sample_capacity,
        nodes=nodes,
        blocks=tuple(blocks),
    )
