"""Run Icarus Verilog and Yosys on source text held in memory."""

from __future__ import annotations

import _thread
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

__all__ = [
    "InlineExecutor",
    "ToolError",
    "compile_verilog",
    "find_tool",
    "run_vvp",
    "time_limit",
    "yosys_check",
]

#: Folder of an unpacked OSS CAD Suite; searched after ``PATH``.
OSS_CAD_ENV = "ARGUS_OSS_CAD_SUITE"


class ToolError(RuntimeError):
    """A tool is missing or did not finish."""


class InlineExecutor(Executor):
    """Runs every task at once in the calling thread; for one job and for tests."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Run ``fn`` and return its finished future."""
        future: Future[Any] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - handed to the caller by result()
            future.set_exception(exc)
        return future


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Stop Python code that runs too long (the data-flow analysis explodes on some designs).

    Only works in the main thread of a process, such as a pool worker; elsewhere the code runs
    without a limit.

    Raises:
        ToolError: the time is up.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    expired = threading.Event()

    def interrupt() -> None:
        expired.set()
        _thread.interrupt_main()

    timer = threading.Timer(seconds, interrupt)
    timer.daemon = True
    timer.start()
    try:
        yield
    except KeyboardInterrupt:
        if expired.is_set():
            raise ToolError(f"analysis stopped after {seconds:g} s") from None
        raise
    finally:
        timer.cancel()


@cache
def find_tool(name: str) -> str | None:
    """Path of an executable: ``PATH`` first, then ``$ARGUS_OSS_CAD_SUITE/bin``."""
    found = shutil.which(name)
    if found is None and os.environ.get(OSS_CAD_ENV):
        found = shutil.which(name, path=str(Path(os.environ[OSS_CAD_ENV]) / "bin"))
    return found


def _run(command: Sequence[str], cwd: Path, seconds: float) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    # On Windows a tool must find its own DLLs before those of other tools on PATH.
    root = Path(command[0]).parent.parent
    own = [str(root / "bin"), str(root / "lib")]
    env["PATH"] = os.pathsep.join([*own, env.get("PATH", "")])
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{Path(command[0]).stem} timed out after {seconds:g} s") from exc


def _need(name: str) -> str:
    path = find_tool(name)
    if path is None:
        raise ToolError(f"{name} not found")
    return path


def _write(folder: Path, files: Mapping[str, str]) -> list[str]:
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return list(files)


def compile_verilog(
    files: Mapping[str, str], top: str | None = None, output: Path | None = None
) -> str | None:
    """Compile with ``iverilog -g2005``.

    Args:
        files: plain file name to text.
        top: root module, or ``None`` to let Icarus choose.
        output: where to write the ``vvp`` program; ``None`` only checks the design.

    Returns:
        ``None`` on success, else the error messages (file names relative, no temporary paths).

    Raises:
        ToolError: Icarus Verilog is missing or timed out.
    """
    command = [_need("iverilog"), "-g2005"]
    command += ["-t", "null"] if output is None else ["-o", str(output)]
    if top is not None:
        command += ["-s", top]
    with tempfile.TemporaryDirectory(prefix="argus_iv_") as tmp:
        folder = Path(tmp)
        done = _run([*command, *_write(folder, files)], folder, 60)
    if done.returncode == 0:
        return None
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    return "\n".join(lines[:6]) or f"iverilog exit code {done.returncode}"


def run_vvp(program: Path, plusargs: Mapping[str, int], seconds: float = 60) -> str:
    """Run a compiled testbench and return its output.

    Raises:
        ToolError: ``vvp`` is missing, failed or timed out.
    """
    arguments = [f"+{k}={v}" for k, v in plusargs.items()]
    done = _run([_need("vvp"), "-n", str(program), *arguments], program.parent, seconds)
    if done.returncode != 0:
        raise ToolError(f"vvp exit code {done.returncode}: {done.stderr.strip()[:200]}")
    return done.stdout


def yosys_check(files: Mapping[str, str], top: str) -> str | None:
    """Check that Yosys can synthesize a design to registers and logic.

    Returns:
        ``None`` if clean, else a short reason: ``yosys_read``, ``yosys_loop`` (combinational
        loop) or ``yosys_multi_driver``.

    Raises:
        ToolError: Yosys is missing or timed out.
    """
    yosys = _need("yosys")
    with tempfile.TemporaryDirectory(prefix="argus_ys_") as tmp:
        folder = Path(tmp)
        names = " ".join(_write(folder, files))
        script = f"read_verilog {names}; hierarchy -check -top {top}; proc; opt_clean; check"
        done = _run([yosys, "-Q", "-T", "-p", script], folder, 60)
    if done.returncode != 0:
        return "yosys_read"
    if re.search(r"Warning: found logic loop", done.stdout):
        return "yosys_loop"
    if re.search(r"Warning: multiple conflicting drivers", done.stdout):
        return "yosys_multi_driver"
    return None
