"""Reader for Deadly Premonition ``XPC`` texture packages (magic ``XPC2``).

An XPC2 package stores resources in up to five slots per material.  The
material block table is also the namespace used by XMD shape material IDs.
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
            data = bytes(source)
        else:
            data = Path(source).read_bytes()
        self._data = data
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

        Returns an empty list for packages without material blocks.  This
        avoids loading the resource payloads when scanning many packages.
        """
        with open(path, "rb") as handle:
            header = handle.read(_HEADER_SIZE)
            if len(header) < _HEADER_SIZE or header[:4] != _XPC_MAGIC:
                raise XPCFormatError("not an XPC2 package")
            material_count, slots_per_material = struct.unpack_from(
                "<HH", header, 10
            )
            if not material_count or not slots_per_material:
                return []
            if slots_per_material > _MAX_SLOTS_PER_MATERIAL:
                raise XPCFormatError(
                    f"unexpected {slots_per_material} resource slots per material"
                )
            definition_offset = struct.unpack_from("<I", header, 32)[0]
            if definition_offset < _HEADER_SIZE:
                raise XPCFormatError("resource table lies outside the file")
            table_size = material_count * slots_per_material * _DEFINITION_SIZE
            handle.seek(definition_offset)
            table = handle.read(table_size)
            if len(table) < table_size:
                raise XPCFormatError("material table lies outside the file")

        names = [""] * material_count
        block_size = slots_per_material * _DEFINITION_SIZE
        for block in range(material_count):
            block_start = block * block_size
            for slot in range(slots_per_material):
                start = block_start + slot * _DEFINITION_SIZE
                offset, compressed_size = struct.unpack_from("<II", table, start + 16)
                if compressed_size == 0 and offset == 0:
                    continue
                raw_name = table[start : start + 16].split(b"\0", 1)[0]
                name = raw_name.decode(_NAME_ENCODING, errors="replace")
                names[block] = resource_stem(name)
                break
        return names

    def material_resources(self, material_index: int) -> dict[int, XPCResource]:
        """Return a material block's resources keyed by slot."""
        return {
            resource.slot: resource
            for resource in self.resources
            if resource.material_index == material_index and resource.slot is not None
        }

    def _parse(self) -> None:
        data = self._data
        if len(data) < _HEADER_SIZE or data[:4] != _XPC_MAGIC:
            raise XPCFormatError("not an XPC2 package")

        resource_count = struct.unpack_from("<H", data, 8)[0]
        material_count = struct.unpack_from("<H", data, 10)[0]
        slots_per_material = struct.unpack_from("<H", data, 12)[0]
        definition_offset = struct.unpack_from("<I", data, 32)[0]
        if definition_offset < _HEADER_SIZE:
            raise XPCFormatError("resource table lies outside the file")

        if material_count and slots_per_material:
            if slots_per_material > _MAX_SLOTS_PER_MATERIAL:
                raise XPCFormatError(
                    f"unexpected {slots_per_material} resource slots per material"
                )
            block_size = slots_per_material * _DEFINITION_SIZE
            definitions_end = definition_offset + material_count * block_size
            if definitions_end > len(data):
                raise XPCFormatError("material table lies outside the file")
            self.material_count = material_count
            self.slots_per_material = slots_per_material
            self.material_names = [""] * material_count
            for block in range(material_count):
                block_start = definition_offset + block * block_size
                for slot in range(slots_per_material):
                    start = block_start + slot * _DEFINITION_SIZE
                    resource = self._parse_definition(
                        start, material_index=block, slot=slot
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
        definitions_end = definition_offset + resource_count * _DEFINITION_SIZE
        if definitions_end > len(data):
            raise XPCFormatError("resource table lies outside the file")
        for i in range(resource_count):
            start = definition_offset + i * _DEFINITION_SIZE
            resource = self._parse_definition(
                start, material_index=None, slot=None
            )
            if resource is not None:
                self.resources.append(resource)

    def _parse_definition(
        self,
        start: int,
        *,
        material_index: int | None,
        slot: int | None,
    ) -> XPCResource | None:
        data = self._data
        raw_name = data[start : start + 16].split(b"\0", 1)[0]
        name = raw_name.decode(_NAME_ENCODING, errors="replace")
        offset, compressed_size, word_bits, comp_flag, flags = struct.unpack_from(
            "<IIHHI", data, start + 16
        )
        if compressed_size == 0 and offset == 0:
            return None
        if offset + compressed_size > len(data):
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
        payload = self._data[resource.offset : resource.offset + resource.compressed_size]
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
        payload = self._data[resource.offset : resource.offset + resource.compressed_size]
        if not resource.compressed:
            return payload[:length]
        try:
            return zlib.decompressobj().decompress(payload, length)
        except zlib.error as exc:
            raise XPCFormatError(
                f"cannot decompress resource {resource.name!r}: {exc}"
            ) from exc


def parse_xpc(data: bytes) -> XPCArchive:
    """Parse XPC package bytes."""
    return XPCArchive.from_bytes(data)
