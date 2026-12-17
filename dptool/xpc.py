"""Reader for Deadly Premonition ``XPC`` texture packages (``XPC1``/``XPC2``).

An XPC package stores resources in slots per material block.  XPC2 packages
use up to five slots; legacy XPC1 packages use four and may contain unnamed
thumbnail images.  The material block table is also the namespace used by XMD
shape material IDs.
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
_XPC1_MAGIC = b"XPC1"
_HEADER_SIZE = 40
_XPC1_HEADER_SIZE = 48
_DEFINITION_SIZE = 32
_MAX_SLOTS_PER_MATERIAL = 5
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
    #: Index of the material block this resource belongs to.
    material_index: int | None = None
    #: Slot within the material block (0 base, 1 normal, 2 specular, 3 emissive).
    slot: int | None = None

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
            self._data: bytes | None = bytes(source)
            self._path: Path | None = None
            self._size = len(self._data)
        else:
            self._data = None
            self._path = Path(source)
            self._size = self._path.stat().st_size
        self.resources: list[XPCResource] = []
        self.material_count = 0
        self.slots_per_material = 0
        #: Name of each material block, taken from its first resource.
        self.material_names: list[str] = []
        self._parse()

    @classmethod
    def from_bytes(cls, data: bytes) -> "XPCArchive":
        return cls(data)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "XPCArchive":
        return cls(path)

    @classmethod
    def read_material_names(cls, path: str | os.PathLike[str]) -> list[str]:
        """Read only the material-block names from an XPC file.

        Returns an empty list for packages without material blocks.
        """
        return cls.from_file(path).material_names

    def material_resources(self, material_index: int) -> dict[int, XPCResource]:
        """Return a material block's resources keyed by slot."""
        return {
            resource.slot: resource
            for resource in self.resources
            if resource.material_index == material_index and resource.slot is not None
        }

    def _read(self, offset: int, size: int, message: str) -> bytes:
        if self._data is not None:
            chunk = self._data[offset : offset + size]
        else:
            with open(self._path, "rb") as handle:
                handle.seek(offset)
                chunk = handle.read(size)
        if len(chunk) < size:
            raise XPCFormatError(message)
        return chunk

    def _payload(self, resource: XPCResource) -> bytes:
        return self._read(
            resource.offset,
            resource.compressed_size,
            f"resource {resource.name!r} lies outside the file",
        )

    def _parse(self) -> None:
        header = self._read(0, _HEADER_SIZE, "not an XPC package")
        if header[:4] == _XPC1_MAGIC:
            self._parse_xpc1(header)
            return
        if header[:4] != _XPC_MAGIC:
            raise XPCFormatError("not an XPC package")

        resource_count = struct.unpack_from("<H", header, 8)[0]
        material_count = struct.unpack_from("<H", header, 10)[0]
        slots_per_material = struct.unpack_from("<H", header, 12)[0]
        definition_offset = struct.unpack_from("<I", header, 32)[0]
        if definition_offset < _HEADER_SIZE:
            raise XPCFormatError("resource table lies outside the file")

        if material_count and slots_per_material:
            if slots_per_material > _MAX_SLOTS_PER_MATERIAL:
                raise XPCFormatError(
                    f"unexpected {slots_per_material} resource slots per material"
                )
            block_size = slots_per_material * _DEFINITION_SIZE
            table = self._read(
                definition_offset,
                material_count * block_size,
                "material table lies outside the file",
            )
            self.material_count = material_count
            self.slots_per_material = slots_per_material
            self.material_names = [""] * material_count
            for block in range(material_count):
                block_start = block * block_size
                for slot in range(slots_per_material):
                    start = block_start + slot * _DEFINITION_SIZE
                    resource = self._parse_definition(
                        table, start, material_index=block, slot=slot
                    )
                    if resource is None:
                        continue
                    self.resources.append(resource)
                    if not self.material_names[block]:
                        self.material_names[block] = resource.stem
            if resource_count and len(self.resources) != resource_count:
                raise XPCFormatError(
                    f"header says {resource_count} resources, "
                    f"found {len(self.resources)}"
                )
            return

        # Older/synthetic files with a flat 32-byte definition table.
        table = self._read(
            definition_offset,
            resource_count * _DEFINITION_SIZE,
            "resource table lies outside the file",
        )
        for i in range(resource_count):
            resource = self._parse_definition(
                table, i * _DEFINITION_SIZE, material_index=None, slot=None
            )
            if resource is not None:
                self.resources.append(resource)

    def _parse_xpc1(self, header: bytes) -> None:
        resource_count = struct.unpack_from("<H", header, 8)[0]
        slots_per_material = struct.unpack_from("<H", header, 10)[0]
        definition_offset = struct.unpack_from("<I", header, 32)[0]
        data_offset = struct.unpack_from("<I", header, 36)[0]
        if definition_offset < _XPC1_HEADER_SIZE:
            raise XPCFormatError("resource table lies outside the file")
        if (
            not slots_per_material
            or slots_per_material > _MAX_SLOTS_PER_MATERIAL
            or data_offset < definition_offset
        ):
            raise XPCFormatError("unsupported XPC1 material table")
        block_size = slots_per_material * _DEFINITION_SIZE
        table_size = data_offset - definition_offset
        if table_size % block_size:
            raise XPCFormatError("XPC1 material table has an invalid size")
        material_count = table_size // block_size
        table = self._read(
            definition_offset, table_size, "material table lies outside the file"
        )
        self.material_count = material_count
        self.slots_per_material = slots_per_material
        self.material_names = [""] * material_count
        for block in range(material_count):
            block_start = block * block_size
            for slot in range(slots_per_material):
                start = block_start + slot * _DEFINITION_SIZE
                resource = self._parse_definition(
                    table,
                    start,
                    material_index=block,
                    slot=slot,
                    require_name=True,
                )
                if resource is None:
                    continue
                self.resources.append(resource)
                if not self.material_names[block]:
                    self.material_names[block] = resource.stem
        if resource_count and len(self.resources) != resource_count:
            raise XPCFormatError(
                f"header says {resource_count} resources, "
                f"found {len(self.resources)}"
            )

    def _parse_definition(
        self,
        table: bytes,
        start: int,
        *,
        material_index: int | None,
        slot: int | None,
        require_name: bool = False,
    ) -> XPCResource | None:
        raw_name = table[start : start + 16].split(b"\0", 1)[0]
        name = raw_name.decode(_NAME_ENCODING, errors="replace")
        offset, compressed_size, word_bits, comp_flag, flags = struct.unpack_from(
            "<IIHHI", table, start + 16
        )
        if compressed_size == 0 and offset == 0:
            return None
        if require_name and not name:
            return None
        if offset + compressed_size > self._size:
            raise XPCFormatError(f"resource {name!r} lies outside the file")
        return XPCResource(
            index=len(self.resources),
            name=name,
            offset=offset,
            compressed_size=compressed_size,
            word_bits=word_bits,
            compressed=bool(comp_flag),
            flags=flags,
            material_index=material_index,
            slot=slot,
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
        payload = self._payload(resource)
        if not resource.compressed:
            return payload
        try:
            return zlib.decompress(payload)
        except zlib.error as exc:
            raise XPCFormatError(
                f"cannot decompress resource {resource.name!r}: {exc}"
            ) from exc

    def read_prefix(self, target: XPCResource | int | str, length: int = 4) -> bytes:
        """Return the first ``length`` decompressed bytes of a resource."""
        resource = self.resolve(target)
        if not resource.compressed:
            take = min(length, resource.compressed_size)
            return self._read(
                resource.offset,
                take,
                f"resource {resource.name!r} lies outside the file",
            )
        payload = self._payload(resource)
        try:
            return zlib.decompressobj().decompress(payload, length)
        except zlib.error as exc:
            raise XPCFormatError(
                f"cannot decompress resource {resource.name!r}: {exc}"
            ) from exc


def parse_xpc(data: bytes) -> XPCArchive:
    """Parse XPC package bytes."""
    return XPCArchive.from_bytes(data)
