"""Tool discovery and process control."""

import os
import subprocess
import sys
import time

import pytest

from argus.formal import tools
from argus.formal.tools import ToolsNotFoundError, find_toolchain, run_tool


def _program(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (f"{name}.exe" if sys.platform == "win32" else name)
    path.write_bytes(b"")
    path.chmod(0o755)
    return path


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("ARGUS_OSS_CAD_SUITE", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(tools.sysconfig, "get_path", lambda _name: str(empty))
    monkeypatch.setattr(tools.sys, "prefix", str(empty))
    return tmp_path


def test_nothing_found(clean_env):
    with pytest.raises(ToolsNotFoundError, match="yowasp-yosys"):
        find_toolchain()


def test_suite_is_preferred(clean_env, monkeypatch):
    suite = clean_env / "my suite"  # a path with a space
    for name in ("yosys", "yosys-smtbmc", "yices-smt2", "z3"):
        _program(suite / "bin", name)
    monkeypatch.setenv("PATH", str(suite / "bin"))
    assert find_toolchain().kind == "path"
    monkeypatch.setenv("ARGUS_OSS_CAD_SUITE", str(suite))
    found = find_toolchain()
    assert found.kind == "suite"
    assert found.solvers == ("yices", "z3")
    assert found.solver() == "yices" and found.solver("z3") == "z3"
    assert found.sby is None
    assert str(suite / "lib") in found.env["PATH"]
    with pytest.raises(ToolsNotFoundError, match="boolector"):
        found.solver("boolector")


def test_windows_launchers_are_bypassed(clean_env):
    suite = clean_env / "suite"
    for name in ("yosys", "yosys-smtbmc", "z3"):
        _program(suite / "bin", name)
    script = suite / "bin" / "yosys-smtbmc-script.py"
    script.write_text("")
    (suite / "lib").mkdir()
    python = suite / "lib" / "python3.exe"
    python.write_bytes(b"")
    assert find_toolchain(suite).smtbmc == (str(python), str(script))


def test_suite_without_solver_is_not_used(clean_env):
    for name in ("yosys", "yosys-smtbmc"):
        _program(clean_env / "suite" / "bin", name)
    with pytest.raises(ToolsNotFoundError):
        find_toolchain(clean_env / "suite")


def test_yowasp_fallback(clean_env, monkeypatch):
    scripts, binaries = clean_env / "scripts", clean_env / "prefix" / "bin"
    _program(scripts, "yowasp-yosys")
    _program(scripts, "yowasp-yosys-smtbmc")
    _program(binaries, "z3")  # z3-solver puts its binary in <prefix>/bin on every system
    monkeypatch.setattr(tools.sysconfig, "get_path", lambda _name: str(scripts))
    monkeypatch.setattr(tools.sys, "prefix", str(binaries.parent))
    assert find_toolchain().kind == "yowasp"
    assert find_toolchain().solvers == ("z3",)


def test_run_tool_reports_output_and_code(tmp_path):
    done = run_tool(
        [sys.executable, "-c", "print('ERROR: bad'); raise SystemExit(3)"],
        tmp_path, os.environ, 60, "log.txt",
    )  # fmt: skip
    assert done.returncode == 3 and not done.ok and not done.timed_out
    assert done.error() == "ERROR: bad"
    assert (tmp_path / "log.txt").is_file()


def test_run_tool_missing_program(tmp_path):
    done = run_tool([str(tmp_path / "nosuch")], tmp_path, os.environ, 5, "log.txt")
    assert not done.ok and "cannot start" in done.output


def test_timeout_kills_grandchildren(tmp_path):
    # The grandchild would write a file after two seconds if it survived.
    child = "import time, pathlib; time.sleep(2); pathlib.Path('alive').write_text('x')"
    parent = (
        "import subprocess, sys, time, pathlib;"
        f"subprocess.Popen([sys.executable, '-c', {child!r}]);"
        "pathlib.Path('started').write_text('x'); time.sleep(60)"
    )
    done = run_tool([sys.executable, "-c", parent], tmp_path, os.environ, 1.0, "log.txt")
    assert done.timed_out and done.returncode is None
    assert (tmp_path / "started").exists()
    time.sleep(2.5)
    assert not (tmp_path / "alive").exists()


def test_versions_reports_failures(monkeypatch, tmp_path):
    chain = tools.Toolchain("path", (str(tmp_path / "nosuch"),), ("x",), ("z3",), {"PATH": ""})

    def fake(command, **_kwargs):
        if "nosuch" in command[0]:
            raise OSError("not there")
        return subprocess.CompletedProcess(command, 0, "Z3 version 1\n", "")

    monkeypatch.setattr(tools.subprocess, "run", fake)
    assert chain.versions() == {"yosys": "failed: not there", "z3": "Z3 version 1"}
