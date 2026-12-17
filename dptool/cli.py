"""Command line interface for :mod:`dptool`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .archive import (
    ArchiveEntry,
    ArchiveFormatError,
    DPSerialArchive,
    open_archives,
)
from .convert import ConversionError, convert_paths
from .xmd import XMDFormatError
from .xpc import XPCFormatError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dptool",
        description=(
            "Explore, extract and convert assets from Deadly Premonition: "
            "The Director's Cut."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="command", required=True)

    listing = subparsers.add_parser(
        "list",
        help="list the files stored in one or more archives",
        description=(
            "List the files stored in DPSerial archives.  Each path may be an "
            "archive file or a directory of archive parts (e.g. updata/_flink)."
        ),
        epilog=(
            "examples:\n"
            "  dptool list game/updata/_flink\n"
            "  dptool list game/updata/_flink --glob '*.XPC' -l\n"
            "  dptool list game/updata/_flink/DPSerial.001 --count\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    listing.set_defaults(func=_cmd_list)
    listing.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="archive file, or directory containing DPSerial.NNN parts",
    )
    listing.add_argument(
        "-g", "--glob", action="append", default=None, metavar="PATTERN",
        help="only list names matching this fnmatch pattern (repeatable)",
    )
    listing.add_argument(
        "-l", "--long", action="store_true",
        help="show size and offset alongside each name",
    )
    listing.add_argument(
        "--archive", action="store_true",
        help="prepend the archive file name to each line",
    )
    listing.add_argument(
        "--raw", action="store_true",
        help="print the stored (un-normalized) name verbatim",
    )
    listing.add_argument(
        "--json", action="store_true",
        help="emit a JSON array of entries instead of plain text",
    )
    listing.add_argument(
        "-c", "--count", action="store_true",
        help="print only the number of matching files",
    )

    extracting = subparsers.add_parser(
        "extract",
        help="extract files from an archive",
        description=(
            "Extract files from a DPSerial archive, keeping the directory tree "
            "stored in the archive's names.  With no FILE arguments everything "
            "is extracted."
        ),
        epilog=(
            "examples:\n"
            "  dptool extract game/updata/_flink/DPSerial.001 out\n"
            "  dptool extract game/updata/_flink/DPSerial.001 UPDATA/BG/BG.PRM out\n"
            "  dptool extract game/updata/_flink/DPSerial.001 '*.XPC' out\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    extracting.set_defaults(func=_cmd_extract)
    extracting.add_argument(
        "archive",
        metavar="ARCHIVE",
        help="archive file, e.g. game/updata/_flink/DPSerial.001",
    )
    extracting.add_argument(
        "members",
        nargs="*",
        metavar="FILE",
        help="file names or fnmatch patterns to extract (default: everything)",
    )
    extracting.add_argument(
        "out_dir",
        metavar="OUT_DIR",
        help="directory to write files into (created if missing)",
    )
    extracting.add_argument(
        "-q", "--quiet", action="store_true",
        help="do not print the extracted files",
    )

    converting = subparsers.add_parser(
        "convert",
        help="convert models and textures to standard formats",
        description=(
            "Convert Deadly Premonition models (XMD) to glTF and textures "
            "(XPC/DDS) to PNG.  Directories are searched recursively and the "
            "output tree mirrors the input tree."
        ),
        epilog=(
            "examples:\n"
            "  dptool convert model.XMD out/\n"
            "  dptool convert textures.XPC out/\n"
            "  dptool convert game/updata/_flink/001/UPDATA/CHARA out/\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    converting.set_defaults(func=_cmd_convert)
    converting.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="XMD, XPC or DDS file, or a directory to convert recursively",
    )
    converting.add_argument(
        "output",
        metavar="OUTPUT",
        help="output directory (or .gltf/.png destination for a single file)",
    )
    converting.add_argument(
        "--max-threads",
        type=_positive_int,
        default=os.cpu_count() or 1,
        metavar="N",
        help="worker processes for conversion (default: CPU core count)",
    )
    converting.add_argument(
        "-q", "--quiet", action="store_true",
        help="do not print the converted files",
    )
    return parser


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _cmd_list(args: argparse.Namespace) -> int:
    archives = open_archives(args.paths)

    if args.glob:
        # Collect per archive, then re-sort so output stays in archive order.
        entries: list[ArchiveEntry] = []
        for archive in archives:
            matched: dict[int, ArchiveEntry] = {}
            for pattern in args.glob:
                for entry in archive.find(pattern):
                    matched[entry.index] = entry
            entries.extend(matched[index] for index in sorted(matched))
    else:
        entries = [entry for archive in archives for entry in archive]

    if args.count:
        print(len(entries))
        return 0

    if args.json:
        payload = [
            {
                "archive": str(entry.archive),
                "index": entry.index,
                "name": entry.name,
                "raw_name": entry.raw_name,
                "offset": entry.offset,
                "size": entry.size,
            }
            for entry in entries
        ]
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    out = sys.stdout
    for entry in entries:
        name = entry.raw_name if args.raw else entry.name
        if args.long:
            columns = [f"{entry.size:>10}", f"{entry.offset:>10}"]
            if args.archive:
                columns.append(f"{entry.archive.name:<14}")
            columns.append(name)
            out.write("  ".join(columns) + "\n")
        else:
            if args.archive:
                out.write(f"{entry.archive.name}  {name}\n")
            else:
                out.write(name + "\n")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    archive = DPSerialArchive(args.archive)
    try:
        entries = archive.select(args.members) if args.members else list(archive.entries)
    except KeyError as exc:
        print(
            f"dptool: error: not found in {args.archive}: {exc.args[0]}",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir)
    total = 0

    def report(entry: ArchiveEntry, path: Path) -> None:
        nonlocal total
        total += entry.size
        if not args.quiet:
            print(path.relative_to(out_dir).as_posix())

    archive.extract(out_dir, entries, on_file=report)

    if not args.quiet:
        noun = "file" if len(entries) == 1 else "files"
        print(f"Extracted {len(entries)} {noun} ({_human_size(total)}) to {out_dir}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    written = convert_paths(
        args.inputs, args.output, max_threads=args.max_threads
    )
    if not args.quiet:
        root = Path(args.output)
        for path in written:
            if root.is_file() and path.resolve() == root.resolve():
                display = str(path)
            else:
                try:
                    display = path.relative_to(root).as_posix()
                except ValueError:
                    display = str(path)
            print(display)
        noun = "file" if len(written) == 1 else "files"
        print(f"Converted {len(written)} {noun} to {args.output}")
    return 0


#: Bare flags accepted by position-sensitive commands that can be hoisted
#: ahead of the positionals.
_HOISTED_OPTIONS = frozenset({"-q", "--quiet", "-h", "--help"})


def _hoist_options(argv: Sequence[str]) -> list[str]:
    """Move options in front of positionals before argparse sees them.

    argparse cannot match options sandwiched between a ``nargs="*"`` or
    ``nargs="+"`` positional and the positional that follows it, so
    ``extract a.001 file -q out`` would fail.  Hoisting known flags and the
    ``--max-threads`` option ahead of the positionals keeps those forms
    working.
    """
    options: list[str] = []
    rest: list[str] = []
    literal = False
    index = 0
    while index < len(argv):
        token = argv[index]
        if literal:
            rest.append(token)
        elif token == "--":
            literal = True
            rest.append(token)
        elif token in _HOISTED_OPTIONS or token.startswith("--max-threads="):
            options.append(token)
        elif token == "--max-threads":
            options.append(token)
            if index + 1 < len(argv):
                index += 1
                options.append(argv[index])
        else:
            rest.append(token)
        index += 1
    return options + rest


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in {"extract", "convert"}:
        args_list = [args_list[0], *_hoist_options(args_list[1:])]

    parser = _build_parser()
    args = parser.parse_args(args_list)
    try:
        return args.func(args)
    except BrokenPipeError:
        # Downstream consumer (e.g. `head`) closed the pipe.  Point stdout at
        # /dev/null so the interpreter's final flush does not complain.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0
    except (
        ArchiveFormatError,
        XMDFormatError,
        XPCFormatError,
        ConversionError,
        OSError,
    ) as exc:
        print(f"dptool: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
