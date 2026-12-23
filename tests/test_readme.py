"""Every ``argus`` command shown in the README must work as documented."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from argus.cli import main

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def commands() -> list[str]:
    """The ``argus`` lines of the README's bash blocks, without comments."""
    blocks = re.findall(r"^```bash\n(.*?)^```", README, re.M | re.S)
    lines = [line.split(" #")[0].strip() for block in blocks for line in block.splitlines()]
    return [line for line in lines if line.startswith("argus ")]


def test_there_are_commands():
    assert len(commands()) >= 3


@pytest.mark.parametrize(
    "command",
    [pytest.param(c, marks=pytest.mark.formal if "--confirm" in c else ()) for c in commands()],
)
def test_command(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    arguments = shlex.split(command)[1:]
    if arguments[0] == "scan":
        pytest.importorskip("torch")
    if "-o" in arguments:  # keep the output out of the repository
        target = arguments.index("-o") + 1
        arguments[target] = str(tmp_path / Path(arguments[target]).name)
    status = main(arguments)
    # The scanned fixture contains a Trojan, so "suspicious" is the documented exit code.
    assert status == (1 if arguments[0] == "scan" else 0), capsys.readouterr().err


def test_links_point_to_files():
    targets = re.findall(r"\]\((?!https?:|#)([^)#]+)", README)
    assert targets and [t for t in targets if not (ROOT / t).exists()] == []
