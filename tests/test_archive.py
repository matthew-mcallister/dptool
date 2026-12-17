"""Tests for the DPSerial archive reader and CLI.

These build small synthetic archives that follow the on-disk format, so they
run without a copy of the game.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from dpextract import (
    NAME_FIELD_SIZE,
    RECORD_HEADER_SIZE,
    ArchiveFormatError,
    DPSerialArchive,
    find_archive_parts,
    normalize_name,
)
from dpextract.cli import main

PREFIX = "D:\\programmer_PC\\main\\"


def build_archive(files: list[tuple[str, bytes]]) -> bytes:
    """Serialize ``files`` the way the game's packer does."""
    out = bytearray()
    for name, data in files:
        raw = name.encode("cp932")
        assert len(raw) < 256
        out += raw + b"\0" + b"\xcc" * (255 - len(raw))
        out += struct.pack("<I", len(data))
        out += data
        out += b"\0"
        padded = len(data) + 1
        out += b"\0" * (-padded % 16)
    return bytes(out)


SAMPLE = [
    (PREFIX + "UPDATA/BG/BG.PRM", b"L\x00\x00\x00hello"),
    (PREFIX + "UPDATA/BG/00/00/ROOM.XMD", b"XZP1" + bytes(range(64))),
    (PREFIX + "UPDATA_EU/_SP/MENU/TITLE.XPC", b"XPC2" + b"\x11" * 32),
]


@pytest.fixture
def archive_path(tmp_path: Path) -> Path:
    path = tmp_path / "DPSerial.001"
    path.write_bytes(build_archive(SAMPLE))
    return path


@pytest.fixture
def archive(archive_path: Path) -> DPSerialArchive:
    return DPSerialArchive(archive_path)


def test_lists_every_record_in_order(archive: DPSerialArchive) -> None:
    assert [entry.name for entry in archive] == [
        "UPDATA/BG/BG.PRM",
        "UPDATA/BG/00/00/ROOM.XMD",
        "UPDATA_EU/_SP/MENU/TITLE.XPC",
    ]
    assert len(archive) == 3
    assert archive[1].index == 1


def test_offsets_and_sizes_match_the_layout(archive: DPSerialArchive) -> None:
    first = archive[0]
    assert first.offset == RECORD_HEADER_SIZE
    assert first.size == len(SAMPLE[0][1])


def test_record_lengths_are_16_byte_aligned(archive: DPSerialArchive) -> None:
    for previous, following in zip(archive.entries, archive.entries[1:]):
        padded = previous.size + 1
        # header + data + NUL + padding, then the next record's own header
        assert following.offset == (
            previous.offset + RECORD_HEADER_SIZE + padded + (-padded % 16)
        )


def test_raw_names_are_preserved(archive: DPSerialArchive) -> None:
    assert archive[0].raw_name == PREFIX + "UPDATA/BG/BG.PRM"


def test_read_returns_exact_data(archive: DPSerialArchive, archive_path: Path) -> None:
    with open(archive_path, "rb") as handle:
        for entry, (_, expected) in zip(archive, SAMPLE):
            assert entry.read() == expected
            assert entry.read(handle) == expected


def test_read_by_name_resolves_either_form(archive: DPSerialArchive) -> None:
    expected = SAMPLE[1][1]
    assert archive.read("UPDATA/BG/00/00/ROOM.XMD") == expected
    assert archive.read(PREFIX + "UPDATA/BG/00/00/ROOM.XMD") == expected
    with pytest.raises(KeyError):
        archive.read("UPDATA/BG/NOPE.XMD")


def test_find_is_case_insensitive_and_matches_across_directories(
    archive: DPSerialArchive,
) -> None:
    assert [e.name for e in archive.find("*.xmd")] == ["UPDATA/BG/00/00/ROOM.XMD"]
    assert len(archive.find("*.xpc")) == 1
    assert len(archive.find("*")) == 3
    assert archive.find("*.nope") == []


def test_normalize_name() -> None:
    assert normalize_name(PREFIX + "UPDATA/BG/BG.PRM") == "UPDATA/BG/BG.PRM"
    assert normalize_name("UPDATA\\BG\\BG.PRM") == "UPDATA/BG/BG.PRM"
    assert normalize_name("UPDATA//BG/./BG.PRM") == "UPDATA/BG/BG.PRM"


def test_find_archive_parts_expands_directory(tmp_path: Path) -> None:
    payload = build_archive(SAMPLE[:1])
    for number in (3, 1, 2):
        (tmp_path / f"DPSerial.{number:03d}").write_bytes(payload)
    (tmp_path / "unrelated.bin").write_bytes(b"x")

    parts = find_archive_parts(tmp_path)
    assert [part.name for part in parts] == [
        "DPSerial.001",
        "DPSerial.002",
        "DPSerial.003",
    ]
    assert find_archive_parts(parts[0]) == [parts[0]]
    with pytest.raises(FileNotFoundError):
        find_archive_parts(tmp_path / "nope")


def test_truncated_archive_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "DPSerial.001"
    path.write_bytes(build_archive(SAMPLE)[:-8])
    with pytest.raises(ArchiveFormatError):
        DPSerialArchive(path)


def test_garbage_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "DPSerial.001"
    path.write_bytes(b"MZ" + b"\x91" * 4096)
    with pytest.raises(ArchiveFormatError):
        DPSerialArchive(path)


# -- CLI ------------------------------------------------------------------


def test_cli_list(archive_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", str(archive_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "UPDATA/BG/BG.PRM",
        "UPDATA/BG/00/00/ROOM.XMD",
        "UPDATA_EU/_SP/MENU/TITLE.XPC",
    ]


def test_cli_list_glob_and_count(
    archive_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["list", str(archive_path), "--glob", "*.XPC"]) == 0
    assert capsys.readouterr().out.splitlines() == ["UPDATA_EU/_SP/MENU/TITLE.XPC"]

    assert main(["list", str(archive_path), "--glob", "*.XPC", "--count"]) == 0
    assert capsys.readouterr().out.strip() == "1"


def test_cli_list_long_and_raw(
    archive_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["list", str(archive_path), "-l", "--archive"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        str(len(SAMPLE[0][1])),
        "260",
        "DPSerial.001",
        "UPDATA/BG/BG.PRM",
    ]

    assert main(["list", str(archive_path), "--raw"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == PREFIX + "UPDATA/BG/BG.PRM"


def test_cli_list_json(archive_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", str(archive_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in payload] == [entry[0][len(PREFIX) :] for entry in SAMPLE]
    assert payload[0]["offset"] == 260
    assert payload[0]["size"] == len(SAMPLE[0][1])
    assert payload[0]["raw_name"] == SAMPLE[0][0]


def test_cli_list_directory_of_parts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "DPSerial.001").write_bytes(build_archive(SAMPLE[:2]))
    (tmp_path / "DPSerial.002").write_bytes(build_archive(SAMPLE[2:]))

    assert main(["list", str(tmp_path), "--count"]) == 0
    assert capsys.readouterr().out.strip() == "3"


def test_cli_reports_bad_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "DPSerial.001"
    path.write_bytes(b"not an archive" * 64)
    assert main(["list", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error" in captured.err
