"""Reader for Deadly Premonition: The Director's Cut ``DPSerial`` archives.

The game ships its bulk assets in a handful of huge, flat archives named
``DPSerial.001``, ``DPSerial.002``, ... under ``updata/_flink``.  Each archive
is a plain sequence of records with no table of contents::

    +--------------------------------------+
    | record                               |
    +--------------------------------------+
     256  name, NUL terminated, padded with 0xCC
       4  uint32 file size
       X  file data
       1  NUL terminator
       X  padding so that (data + NUL) is a multiple of 16 bytes

Records are walked back to back from offset 0 until the end of the file.  The
only index in the format is the name field, which is a Windows path baked in
at build time, e.g. ``D:\\programmer_PC\\main\\UPDATA/BG/BG.PRM``.

See https://reshax.com/topic/19258-deadly-premonition-directors-cut-pc-dpserial/
for the format notes this implementation is based on.
"""

from __future__ import annotations

import fnmatch
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Sequence

__all__ = [
    "ALIGNMENT",
    "ArchiveEntry",
    "ArchiveFormatError",
    "DPSerialArchive",
    "NAME_FIELD_SIZE",
    "RECORD_HEADER_SIZE",
    "find_archive_parts",
    "normalize_name",
    "open_archive",
    "open_archives",
]

#: Width of the name field that starts every record.
NAME_FIELD_SIZE = 256

#: Byte the packer uses to pad out the remainder of the name field.
NAME_FILLER = 0xCC

#: Bytes preceding the data of a record: the name field plus the size field.
RECORD_HEADER_SIZE = NAME_FIELD_SIZE + 4

#: Records are aligned to this many bytes (alignment includes the trailing NUL).
ALIGNMENT = 16

_SIZE = struct.Struct("<I")

#: Build-machine prefix shared by (nearly) every stored name.
_ROOT_RE = re.compile(r"^[A-Za-z]:[/\\]programmer_pc[/\\]main[/\\]", re.IGNORECASE)

#: Names are ASCII in practice, but they come from a Japanese Windows build.
_NAME_ENCODING = "cp932"

#: Archive part naming scheme: ``DPSerial.001``, ``DPSerial.002``, ...
_PART_RE = re.compile(r"^DPSerial\.\d{3}$")

#: Chunk size used when streaming file data out of an archive.
_COPY_CHUNK_SIZE = 1 << 20


class ArchiveFormatError(ValueError):
    """Raised when a file does not look like a ``DPSerial`` archive."""


def normalize_name(raw_name: str) -> str:
    """Turn a stored archive name into a clean relative POSIX path.

    Stored names look like ``D:\\programmer_PC\\main\\UPDATA/BG/BG.PRM``: a
    Windows absolute path from the build machine, with inconsistent
    separators.  This strips the build-machine prefix and unifies separators,
    yielding ``UPDATA/BG/BG.PRM``.
    """
    name = raw_name.replace("\\", "/")
    name = _ROOT_RE.sub("", name)
    parts = [part for part in name.split("/") if part and part != "."]
    return "/".join(parts)


@dataclass(frozen=True)
class ArchiveEntry:
    """One file inside a :class:`DPSerialArchive`."""

    #: Archive this entry was found in.
    archive: Path

    #: Zero-based record index within the archive.
    index: int

    #: Name exactly as stored, including the build-machine prefix.
    raw_name: str

    #: Offset of the file data within the archive, in bytes.
    offset: int

    #: Size of the file data, in bytes.
    size: int

    @property
    def name(self) -> str:
        """Relative path of the file, e.g. ``UPDATA/BG/BG.PRM``."""
        return normalize_name(self.raw_name)

    def read(self, fileobj: BinaryIO | None = None) -> bytes:
        """Return the file data.

        ``fileobj`` may be an open handle on :attr:`archive` (reusing one
        avoids reopening the (very large) archive for every entry).
        """
        if fileobj is None:
            with open(self.archive, "rb") as handle:
                return self.read(handle)
        fileobj.seek(self.offset)
        data = fileobj.read(self.size)
        if len(data) != self.size:
            raise ArchiveFormatError(
                f"{self.archive}: truncated data for {self.name!r} "
                f"at offset {self.offset:#x} (wanted {self.size} bytes, got {len(data)})"
            )
        return data


class DPSerialArchive:
    """Random-access reader for a single ``DPSerial.NNN`` archive file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if self.path.is_dir():
            raise ArchiveFormatError(
                f"{self.path} is a directory; pass one archive file such as DPSerial.001"
            )
        self.entries: list[ArchiveEntry] = []
        self._by_name: dict[str, ArchiveEntry] = {}
        self._parse()
        for entry in self.entries:
            self._by_name.setdefault(entry.name.upper(), entry)

    # -- parsing ---------------------------------------------------------

    def _parse(self) -> None:
        path = self.path
        file_size = path.stat().st_size
        offset = 0
        index = 0
        with open(path, "rb") as handle:
            while offset < file_size:
                handle.seek(offset)
                header = handle.read(RECORD_HEADER_SIZE)
                if len(header) < RECORD_HEADER_SIZE:
                    raise ArchiveFormatError(
                        f"{path}: truncated record header at offset {offset:#x}"
                    )

                raw = header[:NAME_FIELD_SIZE]
                terminator = raw.find(b"\0")
                if terminator < 0:
                    raise ArchiveFormatError(
                        f"{path}: record at offset {offset:#x} has an unterminated name"
                    )
                filler = set(raw[terminator + 1 :])
                if not filler <= {0x00, NAME_FILLER}:
                    raise ArchiveFormatError(
                        f"{path}: record at offset {offset:#x} has unexpected name padding "
                        "(not a DPSerial archive?)"
                    )

                (data_size,) = _SIZE.unpack_from(header, NAME_FIELD_SIZE)
                data_offset = offset + RECORD_HEADER_SIZE
                if data_offset + data_size > file_size:
                    raise ArchiveFormatError(
                        f"{path}: record at offset {offset:#x} claims {data_size} bytes "
                        f"but only {file_size - data_offset} remain in the file"
                    )

                self.entries.append(
                    ArchiveEntry(
                        archive=path,
                        index=index,
                        raw_name=raw[:terminator].decode(_NAME_ENCODING, errors="replace"),
                        offset=data_offset,
                        size=data_size,
                    )
                )
                index += 1

                # The trailing NUL is part of what gets aligned.
                padded = data_size + 1
                offset = data_offset + padded + (-padded % ALIGNMENT)

        if offset != file_size:
            raise ArchiveFormatError(
                f"{path}: archive does not end on a record boundary "
                f"(stopped at {offset:#x} of {file_size:#x})"
            )

    # -- container protocol ----------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[ArchiveEntry]:
        return iter(self.entries)

    def __getitem__(self, index: int) -> ArchiveEntry:
        return self.entries[index]

    def __repr__(self) -> str:
        return f"<DPSerialArchive {str(self.path)!r} entries={len(self.entries)}>"

    # -- lookup ----------------------------------------------------------

    def find(self, pattern: str = "*") -> list[ArchiveEntry]:
        """Return entries whose :attr:`~ArchiveEntry.name` matches ``pattern``.

        Matching is ``fnmatch``-style and case-insensitive.  ``*`` also matches
        ``/``, so ``--glob '*.XPC'`` finds textures at any depth.
        """
        upper = pattern.upper()
        return [entry for entry in self.entries if fnmatch.fnmatchcase(entry.name.upper(), upper)]

    def read(self, target: ArchiveEntry | str) -> bytes:
        """Return the data of ``target``, given as an entry or a name."""
        entry = self.resolve(target)
        with open(self.path, "rb") as handle:
            return entry.read(handle)

    def resolve(self, target: ArchiveEntry | str) -> ArchiveEntry:
        """Look up an entry by name (case-insensitive, either name form)."""
        if isinstance(target, ArchiveEntry):
            return target
        for key in (target, normalize_name(target)):
            entry = self._by_name.get(key.upper())
            if entry is not None:
                return entry
        raise KeyError(target)

    def select(self, members: Sequence[str | ArchiveEntry]) -> list[ArchiveEntry]:
        """Resolve member names or patterns to entries, in archive order.

        Each member is matched as an exact name first (see :meth:`resolve`),
        then as an ``fnmatch`` pattern.  Raises :class:`KeyError` naming every
        member that matched nothing.
        """
        chosen: dict[int, ArchiveEntry] = {}
        missing: list[str] = []
        for member in members:
            if isinstance(member, ArchiveEntry):
                chosen[member.index] = member
                continue
            try:
                chosen_entry = self.resolve(member)
            except KeyError:
                matches = self.find(member)
                if not matches:
                    missing.append(member)
                for match in matches:
                    chosen[match.index] = match
            else:
                chosen[chosen_entry.index] = chosen_entry
        if missing:
            raise KeyError(", ".join(missing))
        return [chosen[index] for index in sorted(chosen)]

    # -- extraction ------------------------------------------------------

    def extract(
        self,
        out_dir: str | os.PathLike[str],
        members: Sequence[str | ArchiveEntry] | None = None,
        *,
        on_file: Callable[[ArchiveEntry, Path], None] | None = None,
    ) -> list[Path]:
        """Write files into ``out_dir``, mirroring the archive's directory tree.

        ``members`` selects what to extract (names or patterns, see
        :meth:`select`); all entries are extracted when it is ``None``.
        ``on_file`` is called with each entry and its path once written.
        Returns the written paths.
        """
        entries = list(self.entries) if members is None else self.select(members)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        with open(self.path, "rb") as handle:
            for entry in entries:
                target = _safe_target(out_dir, entry.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                _copy_from(handle, entry, target)
                if on_file is not None:
                    on_file(entry, target)
                written.append(target)
        return written


def _safe_target(out_dir: Path, name: str) -> Path:
    """Map an archive name to a path inside ``out_dir``, rejecting escapes."""
    parts = name.split("/")
    if not name or any(part in {"", ".", ".."} for part in parts):
        raise ArchiveFormatError(f"refusing to extract unsafe name {name!r}")
    target = out_dir.joinpath(*parts)
    if not target.resolve().is_relative_to(out_dir.resolve()):
        raise ArchiveFormatError(f"refusing to extract {name!r} outside {out_dir}")
    return target


def _copy_from(handle: BinaryIO, entry: ArchiveEntry, target: Path) -> None:
    handle.seek(entry.offset)
    remaining = entry.size
    with open(target, "wb") as out:
        while remaining:
            chunk = handle.read(min(_COPY_CHUNK_SIZE, remaining))
            if not chunk:
                raise ArchiveFormatError(
                    f"{entry.archive}: truncated data for {entry.name!r}"
                )
            out.write(chunk)
            remaining -= len(chunk)


def open_archive(path: str | os.PathLike[str]) -> DPSerialArchive:
    """Open a single ``DPSerial`` archive file."""
    return DPSerialArchive(path)


def find_archive_parts(path: str | os.PathLike[str]) -> list[Path]:
    """Resolve ``path`` to a list of archive part files.

    ``path`` may be an archive file, or a directory containing ``DPSerial.NNN``
    parts (such as ``game/updata/_flink``).  Parts are returned in numeric
    order.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such archive or directory: {path}")
    if path.is_dir():
        parts = [
            child
            for child in path.iterdir()
            if child.is_file() and _PART_RE.match(child.name)
        ]
        parts.sort(key=lambda child: int(child.suffix[1:]))
    else:
        parts = [path]
    if not parts:
        raise FileNotFoundError(f"no DPSerial archive parts found at {path}")
    return parts


def open_archives(paths: Sequence[str | os.PathLike[str]]) -> list[DPSerialArchive]:
    """Open several archives, expanding directories to their parts."""
    archives: list[DPSerialArchive] = []
    for path in paths:
        for part in find_archive_parts(path):
            archives.append(DPSerialArchive(part))
    return archives
