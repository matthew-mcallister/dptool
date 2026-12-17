# dpextract

A Python library and CLI for exploring and ripping assets from
**Deadly Premonition: The Director's Cut** (PC).

Currently implemented: listing and extracting the contents of the game's
`DPSerial` asset archives (`game/updata/_flink/DPSerial.001`, `.002`, `.003`).

## Install

```sh
pip install -e .
# for development / tests
pip install -e . pytest
```

Without installing, `python -m dpextract ...` works from the repo root.

## CLI

```sh
# every file name in all archive parts (a directory is expanded to DPSerial.NNN)
dpextract list game/updata/_flink

# with size and offset, and the archive each file lives in
dpextract list game/updata/_flink -l --archive

# filter (fnmatch, case-insensitive, * also matches /)
dpextract list game/updata/_flink --glob '*.XPC'
dpextract list game/updata/_flink --glob 'UPDATA/BG/*' --glob '*.PRM'

# machine-readable
dpextract list game/updata/_flink --json
dpextract list game/updata/_flink --count
```

Sample output:

```
$ dpextract list game/updata/_flink -l --archive | head -3
     10448         260  DPSerial.001    UPDATA/BG/BG.PRM
       304       10984  DPSerial.001    UPDATA/BG/CLDPER.PRM
       400       11564  DPSerial.001    UPDATA/BG/CLRCOL.PRM
```

`--raw` prints the stored name verbatim (`D:\programmer_PC\main\UPDATA/BG/BG.PRM`).

### Extract

```sh
# whole archive, unzip-style: extract ARCHIVE [FILE ...] OUT_DIR
dpextract extract game/updata/_flink/DPSerial.001 out/

# just some files (exact names, case-insensitive, or fnmatch patterns)
dpextract extract game/updata/_flink/DPSerial.001 UPDATA/BG/BG.PRM out/
dpextract extract game/updata/_flink/DPSerial.003 '*.XPC' out/
```

* No `FILE` arguments → everything in the archive is extracted.
* Files are written under `OUT_DIR` at their in-archive path
  (`out/UPDATA/BG/BG.PRM`); parent directories are created.
* Members are matched as exact names first (case-insensitive; raw
  `D:\programmer_PC\main\...` names work too), then as `fnmatch` patterns.
  Anything that matches nothing is reported and nothing is extracted (exit 1).
* Existing files are overwritten. `-q/--quiet` suppresses the per-file output.
* Names containing `..` or otherwise escaping `OUT_DIR` are refused.
* Note: `extract` takes one archive file, not a directory of parts.

```
$ dpextract extract game/updata/_flink/DPSerial.001 'UPDATA/BG/*COL*.PRM' out/
UPDATA/BG/CLRCOL.PRM
UPDATA/BG/COLCOL.PRM
UPDATA/BG/FOGCOL.PRM
UPDATA/BG/LITCOL.PRM
UPDATA/BG/PNTCOL.PRM
UPDATA/BG/SKYCOL.PRM
Extracted 6 files (1.9 KB) to out/
```

`DPSerial` records store the bytes as-is, so what `extract` writes is the same
data the game reads; container-level compression (`XPC2`, `XZP1`, ...) lives
inside those files and is not touched yet.

## Library

```python
from dpextract import DPSerialArchive, open_archives

archive = DPSerialArchive("game/updata/_flink/DPSerial.001")
print(len(archive))                     # 7535 entries
for entry in archive.find("*.xpc"):     # case-insensitive fnmatch
    print(entry.name, entry.size, entry.offset)

data = archive.read("UPDATA/BG/BG.PRM")  # or entry.read()

# extraction: whole archive, or a selection of names / patterns
archive.extract("out/", ["UPDATA/BG/BG.PRM", "*.xpc"])

# a directory of parts expands to its parts, in order
for archive in open_archives(["game/updata/_flink"]):
    ...
```

### API

| Object | Purpose |
| --- | --- |
| `DPSerialArchive(path)` | Parses the archive's record list on open (`archive.entries`). Supports `len()`, iteration, indexing. |
| `.find(pattern)` | `fnmatch` match over `ArchiveEntry.name`, case-insensitive. |
| `.resolve(name)` | Entry lookup, case-insensitive. |
| `.select(members)` | Names (exact, then patterns) → entries in archive order; `KeyError` if any member matches nothing. |
| `.read(entry_or_name)` | File contents as `bytes`. Names may be given normalized or raw. |
| `.extract(out_dir, members=None, *, on_file=None)` | Write entries under `out_dir` mirroring archive paths; `members=None` means all. Returns the written paths. |
| `ArchiveEntry` | `archive`, `index`, `raw_name`, `name` (normalized), `offset`, `size`, `.read()`. |
| `find_archive_parts(path)` | File → `[path]`; directory → sorted `DPSerial.NNN` parts. |
| `open_archives(paths)` | List of `DPSerialArchive`, directories expanded. |
| `normalize_name(raw)` | `D:\programmer_PC\main\UPDATA/BG/BG.PRM` → `UPDATA/BG/BG.PRM`. |
| `ArchiveFormatError` | Raised for anything that isn't a well-formed archive. |

Entries are validated while parsing: the name must be NUL-terminated, the
padding bytes must be `0xCC`/`0x00`, and the walk must land exactly on
end-of-file, so a corrupt or unrelated file fails loudly instead of yielding
nonsense.

## Archive format

Documented by
[wattostudios / h3x3r on ResHax](https://reshax.com/topic/19258-deadly-premonition-directors-cut-pc-dpserial/).
Each `DPSerial.NNN` is a flat, headerless sequence of records:

```
for each file:
    256 - filename (NUL terminated, remainder filled with 0xCC)
      4 - uint32 file size
      X - file data
      1 - NUL
      X - padding so that (file data + NUL) is a multiple of 16 bytes
```

Notes:

* There is no table of contents and no magic number; the archive is walked
  sequentially from offset 0 to EOF.
* Alignment is per record (relative to the end of the record header), not
  absolute — the padding is computed from the record offset, so data offsets
  are not 16-byte aligned in the file.
* Storage is uncompressed in `DPSerial`; the compression (zlib `XZP1`/`XPC2`
  containers) lives inside the individual asset files, which is the next
  thing to implement. Sizes here are therefore stored == on-disk sizes.
* `DPSerial.001` has 7535 entries, `.002` has 3019, `.003` has 3774 (14328
  total, ~2.2 GB).

## Tests

```sh
python -m pytest
```

Tests build small synthetic archives following the on-disk layout, so they do
not need a copy of the game.
