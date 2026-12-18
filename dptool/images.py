"""DDS image decoding and PNG conversion."""

from __future__ import annotations

import io
import os
import struct
from pathlib import Path

import LastPNGImagePlugin  # noqa: F401  (registers the LASTPNG save format)
from PIL import Image

from .errors import ConversionError

__all__ = [
    "DDS_MAGIC",
    "convert_dds_to_png",
    "decode_dds",
    "dds_to_png",
]

DDS_MAGIC = b"DDS "

# LastPNG level 2 is much faster than zlib compression while producing
# smaller PNGs than Pillow's default level 6.
_PNG_LEVEL = 2


def decode_dds(data: bytes) -> Image.Image:
    """Decode DDS bytes into a Pillow image."""
    if data[:4] != DDS_MAGIC:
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
