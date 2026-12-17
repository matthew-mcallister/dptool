"""Tools for exploring Deadly Premonition: The Director's Cut game data."""

from .archive import (
    ALIGNMENT,
    NAME_FIELD_SIZE,
    RECORD_HEADER_SIZE,
    ArchiveEntry,
    ArchiveFormatError,
    DPSerialArchive,
    find_archive_parts,
    normalize_name,
    open_archive,
    open_archives,
)

__version__ = "0.1.0"

__all__ = [
    "ALIGNMENT",
    "NAME_FIELD_SIZE",
    "RECORD_HEADER_SIZE",
    "ArchiveEntry",
    "ArchiveFormatError",
    "DPSerialArchive",
    "find_archive_parts",
    "normalize_name",
    "open_archive",
    "open_archives",
    "__version__",
]
