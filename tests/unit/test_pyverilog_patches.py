"""Tests for argus._pyverilog.ensure_patched (no import-time patching)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "verilog" / "trojan_trigger.v"


def _run_python(code: str) -> str:
    env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_importing_the_package_does_not_patch_pyverilog():
    code = (
        "import argus, argus.frontend, argus.graph, argus.labels.wl, argus.features.legacy\n"
        "from argus._pyverilog import is_patched\n"
        "print(is_patched())"
    )
    assert _run_python(code) == "False"


def test_parsing_patches_pyverilog():
    code = (
        "from argus._pyverilog import is_patched\n"
        "from argus.frontend import parse_verilog\n"
        f"parse_verilog({str(FIXTURE)!r})\n"
        "print(is_patched())"
    )
    assert _run_python(code) == "True"


def test_analysis_patches_pyverilog():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(FIXTURE.parents[1])!r})\n"
        "from ast_builders import build_traffic_light\n"
        "from argus._pyverilog import is_patched\n"
        "from argus.graph.analysis import analyze_ast\n"
        "ast, top = build_traffic_light()\n"
        "analyze_ast(ast, top)\n"
        "print(is_patched())"
    )
    assert _run_python(code) == "True"


def test_ensure_patched_is_idempotent():
    from pyverilog.utils.scope import ScopeChain

    from argus._pyverilog import ensure_patched, is_patched

    ensure_patched()
    first = ScopeChain.__hash__
    ensure_patched()
    assert is_patched()
    assert ScopeChain.__hash__ is first
    assert first.__name__ == "_scopechain_hash"
