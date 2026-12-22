"""Tests for argus.data (SHA256SUMS) and `argus data verify`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from argus.cli import main
from argus.data import files_to_checksum, read_sha256sums, verify, write_sha256sums

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "data" / "mini"


@pytest.fixture()
def mini_copy(tmp_path: Path) -> Path:
    dst = tmp_path / "mini"
    shutil.copytree(MINI, dst)
    return dst


def test_fixture_verifies():
    result = verify(MINI)
    assert result.ok
    assert result.checked == 3


def test_only_usable_benchmarks_are_listed():
    manifest = json.loads((MINI / "manifest.json").read_text(encoding="utf-8"))
    rels = files_to_checksum(manifest, MINI / "raw")
    assert rels == [
        "X-T100/src/TjFree/x.v",
        "X-T100/src/TjIn/inc.h",  # include headers in the design folders are covered
        "X-T100/src/TjIn/x.v",
    ]


def test_rewrite_is_identical(mini_copy: Path):
    write_sha256sums(mini_copy)
    assert (mini_copy / "SHA256SUMS").read_bytes() == (MINI / "SHA256SUMS").read_bytes()


def test_detects_modified_and_missing_files(mini_copy: Path):
    (mini_copy / "raw/X-T100/src/TjIn/x.v").write_text("module x; endmodule\n", encoding="utf-8")
    (mini_copy / "raw/X-T100/src/TjIn/inc.h").unlink()
    result = verify(mini_copy)
    assert not result.ok
    assert result.mismatched == ["X-T100/src/TjIn/x.v"]
    assert result.missing == ["X-T100/src/TjIn/inc.h"]


def test_root_override(mini_copy: Path, tmp_path: Path):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(str(mini_copy / "raw"), elsewhere)
    assert not verify(mini_copy).ok
    assert verify(mini_copy, root=elsewhere).ok


def test_malformed_sums_rejected(tmp_path: Path):
    bad = tmp_path / "SHA256SUMS"
    bad.write_text("not-a-digest file.v\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_sha256sums(bad)


def test_cli_exit_codes(mini_copy: Path, capsys):
    assert main(["data", "verify", str(mini_copy)]) == 0
    assert "checked 3 files: 0 missing, 0 mismatched" in capsys.readouterr().out
    (mini_copy / "raw/X-T100/src/TjFree/x.v").write_text("changed\n", encoding="utf-8")
    assert main(["data", "verify", str(mini_copy)]) == 1
    assert "MISMATCH  X-T100/src/TjFree/x.v" in capsys.readouterr().out
