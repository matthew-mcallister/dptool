"""Command line interface for :mod:`dpextract`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from . import __version__
from .archive import (
    ArchiveEntry,
    ArchiveFormatError,
    open_archives,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dpextract",
        description=(
            "Explore and rip assets from Deadly Premonition: The Director's Cut "
            "(DPSerial archives)."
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
            "  dpextract list game/updata/_flink\n"
            "  dpextract list game/updata/_flink --glob '*.XPC' -l\n"
            "  dpextract list game/updata/_flink/DPSerial.001 --count\n"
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
    return parser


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        # Downstream consumer (e.g. `head`) closed the pipe.  Point stdout at
        # /dev/null so the interpreter's final flush does not complain.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0
    except (ArchiveFormatError, OSError) as exc:
        print(f"dpextract: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
