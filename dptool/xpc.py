"""Reader for Deadly Premonition ``XPC`` texture packages (magic ``XPC2``).

An XPC2 file is a small table of contents followed by zlib-compressed
resources (usually DDS textures).  See
https://reshax.com/topic/19384-deadly-premonition-pc-xmd/ for the format.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "XPCArchive",
    "XPCFormatError",
    "XPCResource",
    "parse_xpc",
    "resource_stem",
]

_XPC_MAGIC = b"XPC2"
_HEADER_SIZE = 40
_DEFINITION_SIZE = 32
_NAME_ENCODING = "cp932"


class XPCFormatError(ValueError):
    """Raised when a file does not look like a valid XPC package."""


@dataclass(frozen=True)
class XPCResource:
    """One resource entry in an XPC package."""

    index: int
    #: Resource name as stored (up to 16 bytes, sometimes truncated).
    name: str
    offset: int
    compressed_size: int
    word_bits: int
    compressed: bool
    flags: int

    @property
    def stem(self) -> str:
        """Resource name with a truncated ``.DDS`` suffix removed."""
        return resource_stem(self.name)

    def read(self, archive: "XPCArchive") -> bytes:
        return archive.read(self)


def resource_stem(name: str) -> str:
    """Strip a (possibly truncated) extension from a resource name."""
    name = name.split("\0", 1)[0]
    if "." in name:
        name = name.rsplit(".", 1)[0]
    return name


class XPCArchive:
    """Parsed XPC package with access to its decoded resources."""

    def __init__(self, source: str | os.PathLike[str] | bytes | bytearray) -> None:
        if isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        else:
            data = Path(source).read_bytes()
        self._data = data
        self.resources: list[XPCResource] = []
        self._parse()

    @classmethod
    def from_bytes(cls, data: bytes) -> "XPCArchive":
        return cls(data)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "XPCArchive":
        return cls(path)

    def _parse(self) -> None:
        data = self._data
        if len(data) < _HEADER_SIZE or data[:4] != _XPC_MAGIC:
            raise XPCFormatError("not an XPC2 package")

        resource_count = struct.unpack_from("<H", data, 8)[0]
        definition_offset = struct.unpack_from("<I", data, 32)[0]
        definitions_end = definition_offset + resource_count * _DEFINITION_SIZE
        if definition_offset < _HEADER_SIZE or definitions_end > len(data):
            raise XPCFormatError("resource table lies outside the file")

        for i in range(resource_count):
            start = definition_offset + i * _DEFINITION_SIZE
            raw_name = data[start : start + 16].split(b"\0", 1)[0]
            name = raw_name.decode(_NAME_ENCODING, errors="replace")
            offset, compressed_size, word_bits, comp_flag, flags = struct.unpack_from(
                "<IIHHI", data, start + 16
            )
            if compressed_size == 0 and offset == 0:
                continue
            if offset + compressed_size > len(data):
                raise XPCFormatError(
                    f"resource {name!r} lies outside the file"
                )
            self.resources.append(
                XPCResource(
                    index=len(self.resources),
                    name=name,
                    offset=offset,
                    compressed_size=compressed_size,
                    word_bits=word_bits,
                    compressed=bool(comp_flag),
                    flags=flags,
                )
            )

    def __len__(self) -> int:
        return len(self.resources)

    def __iter__(self):
        return iter(self.resources)

    def __getitem__(self, index: int) -> XPCResource:
        return self.resources[index]

    def resolve(self, target: XPCResource | int | str) -> XPCResource:
        if isinstance(target, XPCResource):
            return target
        if isinstance(target, int):
            return self.resources[target]
        key = target.upper()
        for resource in self.resources:
            if resource.name.upper() == key or resource.stem.upper() == key:
                return resource
        raise KeyError(target)

    def read(self, target: XPCResource | int | str) -> bytes:
        resource = self.resolve(target)
        payload = self._data[resource.offset : resource.offset + resource.compressed_size]
        if not resource.compressed:
            return payload
        try:
            return zlib.decompress(payload)
        except zlib.error as exc:
            raise XPCFormatError(
                f"cannot decompress resource {resource.name!r}: {exc}"
            ) from exc


def parse_xpc(data: bytes) -> XPCArchive:
    """Parse XPC package bytes."""
    return XPCArchive.from_bytes(data)
