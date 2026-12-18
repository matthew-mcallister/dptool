"""Parser for Deadly Premonition ``XCA`` facial animation curves (magic ``XCA1``).

XCA files contain sparse scalar curves paired with an XAM clip by name.  The
values lie in ``[0, 1]`` and correspond to facial blend/morph weights.  A file
starts with a 32-byte header followed by one record per channel::

    0x00  char[4]  "XCA1"
    0x04  u32      file size
    0x08  u16      frame count
    0x0a  u16      channel count
    0x0c  u32      unknown id
    0x10  char[16] companion XAM filename, padded with NULs

Each channel is::

    u16 channel id
    u16 key count
    key[key count]:
        u32 frame
        float32 value
        float32 tangent (zero in all observed files)

The first channel field is normally zero; some files store sequential channel
indices instead.  Keys are ordered by frame and do not exceed the header's
frame count; a few files contain a key exactly at that value.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "XCAAnimation",
    "XCAChannel",
    "XCAFormatError",
    "XCAKey",
    "parse_xca",
]

_XCA_MAGIC = b"XCA1"
_HEADER_SIZE = 32
_KEY_SIZE = 12
_NAME_ENCODING = "cp932"


class XCAFormatError(ValueError):
    """Raised when a file does not look like a valid XCA animation."""


@dataclass(frozen=True)
class XCAKey:
    """One scalar animation key."""

    frame: int
    value: float
    tangent: float


@dataclass(frozen=True)
class XCAChannel:
    """One scalar animation curve."""

    #: First header field; likely an optional channel index.
    channel_id: int
    keys: tuple[XCAKey, ...]


@dataclass(frozen=True)
class XCAAnimation:
    """A parsed XCA facial animation."""

    size: int
    frame_count: int
    unknown_id: int
    #: Companion XAM filename stored in the header, normally including ``.XAM``.
    xam_name: str
    channels: tuple[XCAChannel, ...]

    @classmethod
    def from_bytes(cls, data: bytes) -> "XCAAnimation":
        return _parse_xca(data)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "XCAAnimation":
        return _parse_xca(Path(path).read_bytes())

    @property
    def channel_count(self) -> int:
        return len(self.channels)

    @property
    def xam_stem(self) -> str:
        """Companion XAM basename without a (possibly truncated) extension."""
        name = self.xam_name
        if name.upper().endswith(".XAM"):
            return name[:-4]
        return name


def parse_xca(data: bytes) -> XCAAnimation:
    """Parse XCA facial animation bytes."""
    return XCAAnimation.from_bytes(data)


def _parse_xca(raw: bytes) -> XCAAnimation:
    data = bytes(raw)
    if len(data) < _HEADER_SIZE:
        raise XCAFormatError("truncated XCA header")
    if data[:4] != _XCA_MAGIC:
        raise XCAFormatError(f"not an XCA animation (magic {data[:4]!r})")

    file_size = struct.unpack_from("<I", data, 4)[0]
    if file_size and file_size > len(data):
        raise XCAFormatError(
            f"XCA claims {file_size} bytes but payload is {len(data)}"
        )

    frame_count, channel_count = struct.unpack_from("<HH", data, 8)
    unknown_id = struct.unpack_from("<I", data, 0x0C)[0]
    xam_name = (
        data[0x10:0x20].split(b"\0", 1)[0].decode(_NAME_ENCODING, errors="replace")
    )

    channels: list[XCAChannel] = []
    offset = _HEADER_SIZE
    for index in range(channel_count):
        if offset + 4 > len(data):
            raise XCAFormatError(f"truncated channel header at index {index}")
        channel_id, key_count = struct.unpack_from("<HH", data, offset)
        offset += 4

        end = offset + key_count * _KEY_SIZE
        if end > len(data):
            raise XCAFormatError(f"channel {index} keys lie outside the file")
        keys: list[XCAKey] = []
        for _ in range(key_count):
            frame, value, tangent = struct.unpack_from("<Iff", data, offset)
            offset += _KEY_SIZE
            if frame > frame_count:
                raise XCAFormatError(
                    f"channel {index} has key frame {frame} outside "
                    f"frame count {frame_count}"
                )
            keys.append(XCAKey(frame, value, tangent))
        channels.append(XCAChannel(channel_id, tuple(keys)))

    if offset != len(data):
        raise XCAFormatError(f"XCA has {len(data) - offset} unexpected trailing bytes")

    return XCAAnimation(
        size=len(data),
        frame_count=frame_count,
        unknown_id=unknown_id,
        xam_name=xam_name,
        channels=tuple(channels),
    )
