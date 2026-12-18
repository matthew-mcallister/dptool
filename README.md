# dptool

A Python library and CLI for exploring and ripping assets from
**Deadly Premonition: The Director's Cut** (PC).

Currently implemented: listing and extracting the contents of the game's
`DPSerial` asset archives (`game/updata/_flink/DPSerial.001`, `.002`, `.003`),
and converting models (`XMD`) and textures (`XPC`/`DDS`) to glTF and PNG.

## Install

```sh
pip install -e .
# for development / tests
pip install -e . pytest
```

Without installing, `python -m dptool ...` works from the repo root.

## CLI

```sh
# every file name in all archive parts (a directory is expanded to DPSerial.NNN)
dptool list game/updata/_flink

# with size and offset, and the archive each file lives in
dptool list game/updata/_flink -l --archive

# filter (fnmatch, case-insensitive, * also matches /)
dptool list game/updata/_flink --glob '*.XPC'
dptool list game/updata/_flink --glob 'UPDATA/BG/*' --glob '*.PRM'

# machine-readable
dptool list game/updata/_flink --json
dptool list game/updata/_flink --count
```

Sample output:

```
$ dptool list game/updata/_flink -l --archive | head -3
     10448         260  DPSerial.001    UPDATA/BG/BG.PRM
       304       10984  DPSerial.001    UPDATA/BG/CLDPER.PRM
       400       11564  DPSerial.001    UPDATA/BG/CLRCOL.PRM
```

`--raw` prints the stored name verbatim (`D:\programmer_PC\main\UPDATA/BG/BG.PRM`).

### Extract

```sh
# whole archive, unzip-style: extract ARCHIVE [FILE ...] OUT_DIR
dptool extract game/updata/_flink/DPSerial.001 out/

# just some files (exact names, case-insensitive, or fnmatch patterns)
dptool extract game/updata/_flink/DPSerial.001 UPDATA/BG/BG.PRM out/
dptool extract game/updata/_flink/DPSerial.003 '*.XPC' out/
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
$ dptool extract game/updata/_flink/DPSerial.001 'UPDATA/BG/*COL*.PRM' out/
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
inside those files.

### Convert

```sh
# convert one model or texture package into an output directory
dptool convert game/updata/_flink/001/UPDATA/BG/00/00/OBL04011D.XMD out/
dptool convert game/updata/_flink/001/UPDATA/MENU/MAIN/PS3EYE_CHECK_3.XPC out/

# convert a whole directory tree recursively
dptool convert game/updata/_flink/001/UPDATA/CHARA/01_PL/CPL011B out/

# single-file destination for one model
dptool convert model.XMD model.gltf
```

* Models (`XMD`, including `XZP1`-compressed files) become `.gltf` files with
  meshes, normals, tangents, UVs, vertex colours, skins and skeletons. Every
  glTF mesh and mesh node records its LoD index in `extras.lod`, and mesh nodes
  are grouped under a `LOD0`, `LOD1`, ... node for each level.
  `--output-format-model` chooses the model output format: `gltf` (default) or
  `blend`. `blend` is not implemented yet and fails with an error.
* Texture packages (`XPC1`/`XPC2`) are decompressed to their DDS images and
  written as PNG files; loose DDS files convert to PNG too.
* When an `XMD` has a companion `XPC`, its textures are converted and
  referenced from the generated materials (`<material>.png`,
  `<material>_N.png`, `<material>_S.png`, `<material>_E.png`). Companions are
  found by matching path/name and material names, so shared and cross-archive
  packages work too. When an `XPC` belongs to the conversion inputs, its PNGs
  are written at its own output path and referenced with a relative URI.
* Directory inputs are searched recursively and the output mirrors the input
  tree. Unsupported files inside a directory are ignored.
* PNG encoding uses the LastPNG Pillow plugin, and conversion work runs in a
  process pool. Use `--jobs N` to limit worker processes (default: CPU core
  count).

The glTF geometry buffer is embedded in the `.gltf` file, so the model file is
self-contained apart from any external PNG textures it references.

## Library

```python
from dptool import DPSerialArchive, open_archives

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

### Conversion API

```python
from dptool import (
    XMDModel, XPCArchive,
    convert_xmd_to_gltf, convert_xpc_to_images,
)

model = XMDModel.from_file("CPL011B.XMD")
for shape, mesh in model.iter_meshes():
    print(shape.name, mesh.vertex_count, mesh.triangle_count)

convert_xmd_to_gltf(model, "CPL011B.gltf")

textures = XPCArchive("CPL011B.XPC")
paths = convert_xpc_to_images(textures, "out/")   # writes PNG files
```

| Object | Purpose |
| --- | --- |
| `XMDModel.from_file(path)` / `parse_xmd(data)` | Parse an `XMD`/`XZP1` model: materials, bones, shapes, bone palettes. |
| `.mesh_data(shape)` | Decode a shape's vertices, normals, UVs, colours, skin weights and triangles. |
| `XMDBone` | Bone name, parent, local matrix and inverse bind matrix. |
| `XMDShape` | Shape name, XPC material ID (`material_index`), palette index, LoD index (`lod`), and buffer ranges. |
| `XMDModel.material_index_for_id(id)` | Resolve an XPC material ID to an index in `material_names`. |
| `XPCArchive(path)` / `parse_xpc(data)` | Parse an `XPC1`/`XPC2` package; iterate `.resources` and `.read(resource)` for the decompressed bytes. Also exposes `material_count`, `slots_per_material`, `material_names` and `.material_resources(index)`; each resource records its `material_index` and `slot`. `XPCArchive.read_material_names(path)` reads only the material table. |
| `decode_dds(data)` / `dds_to_png(data)` | Decode DDS bytes with Pillow and re-encode as PNG with LastPNG. |
| `convert_xmd_to_gltf(...)` | Write a `.gltf` file from an `XMDModel`. Optionally takes `materials` (`MaterialSpec` list) and a `material_map` from XMD material IDs to glTF material indices. |
| `convert_xpc_to_images(...)` | Write PNG files for every DDS resource in an `XPCArchive`. |
| `convert_paths(inputs, output, *, on_file=None, jobs=None, settings=None)` | High-level file/directory conversion used by `dptool convert`. `settings` is a `ConversionSettings` (`output_format_model=ModelOutputFormat.GLTF` or `BLEND`). |
| `XMDFormatError`, `XPCFormatError`, `ConversionError` | Raised for malformed input or failed conversions. |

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

### XPC2 and XMD material notes

`XPC2` resource definitions are grouped into material blocks rather than
stored as one flat list:

```
header (40 bytes):
  0x00  "XPC2"
  0x08  uint16 resource count (non-empty resource entries)
  0x0A  uint16 material count (material blocks)
  0x0C  uint16 slots per material block (1, 4 or 5 in the shipped data)
  0x20  uint32 definition table offset (normally 64)
  0x24  uint32 resource data offset

material block table:
  material_count blocks, each slots_per_material records of:
    16 bytes  resource name (DDS name, NUL padded)
     4 bytes  uint32 data offset
     4 bytes  uint32 compressed size
     2 bytes  uint16 word bits
     2 bytes  uint16 compression flag (zlib when non-zero)
     4 bytes  flags
```

Each block is one material slot for the companion XMD. The resource data
offset equals `definition_offset + material_count * slots_per_material * 32`.

XMD shape records store a **material ID** (at shape offset `0x0E`, `0xFFFF`
means unassigned) that indexes the companion XPC's material-block table — not
the XMD's local material-name table. A model with its own XPC usually has
contiguous IDs matching the local table, while shared-XPC models (mostly BG
levels) use sparse IDs into the much larger XPC material table. The converter
resolves companion XPCs by path/name and material-name overlap, then assigns
textures per material ID and slot (0 diffuse, 1 normal, 2 specular, 3
emissive). `XMDModel.material_index_for_id()` remains available to map an ID
back to the local material-name list when the full table is not available.

Legacy `XMD2` models use a 144-byte header, 64-byte shape records, and fixed
point (`int16 / 32767`) normals and tangents. Legacy `XPC1` packages use a
48-byte header with four slots per material; their unnamed thumbnail entries
are ignored.

## Tests

```sh
python -m pytest
```

Tests build small synthetic archives following the on-disk layout, so they do
not need a copy of the game.
