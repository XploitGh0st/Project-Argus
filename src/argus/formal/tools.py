"""Find Yosys and the solvers, and run them with a hard time limit.

Search order: a folder given by the caller or ``$ARGUS_OSS_CAD_SUITE``, native tools on
``PATH``, then the WebAssembly build from PyPI (``yowasp-yosys``) with the ``z3`` binary of
``z3-solver``.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "SOLVERS",
    "RunResult",
    "Toolchain",
    "ToolsNotFoundError",
    "find_toolchain",
    "kill_tree",
    "run_tool",
]

#: Supported SMT solvers with the binary each needs, fastest first (measured, docs/formal.md).
SOLVERS: Mapping[str, str] = {
    "yices": "yices-smt2",
    "boolector": "boolector",
    "bitwuzla": "bitwuzla",
    "z3": "z3",
}


class ToolsNotFoundError(RuntimeError):
    """No usable Yosys or no solver was found."""


@dataclass(frozen=True)
class Toolchain:
    """Commands of one installation.

    Attributes:
        kind: ``"suite"`` (folder given), ``"path"`` (native, on ``PATH``) or ``"yowasp"``.
        yosys: command prefix that starts Yosys.
        smtbmc: command prefix that starts ``yosys-smtbmc``.
        solvers: available SMT solvers, fastest first.
        env: environment for the child processes.
        sby: command prefix of SymbiYosys, or ``None``. Argus drives ``yosys-smtbmc``, the
            engine below ``sby``, directly and only reports ``sby``.
    """

    kind: str
    yosys: tuple[str, ...]
    smtbmc: tuple[str, ...]
    solvers: tuple[str, ...]
    env: Mapping[str, str] = field(repr=False)
    sby: tuple[str, ...] | None = None

    def solver(self, wanted: str | None = None) -> str:
        """The solver to use: ``wanted`` if given and present, else the fastest one.

        Raises:
            ToolsNotFoundError: ``wanted`` is not installed.
        """
        if wanted is None:
            return self.solvers[0]
        if wanted not in self.solvers:
            raise ToolsNotFoundError(
                f"solver {wanted!r} not found (available: {', '.join(self.solvers)})"
            )
        return wanted

    def versions(self) -> dict[str, str]:
        """Version line of every tool (``"failed: ..."`` if a tool does not start)."""
        commands: dict[str, tuple[str, ...]] = {"yosys": (*self.yosys, "-V")}
        if self.sby is not None:
            commands["sby"] = (*self.sby, "--version")
        for name in self.solvers:
            binary = shutil.which(SOLVERS[name], path=self.env.get("PATH")) or SOLVERS[name]
            commands[name] = (binary, "--version")
        found: dict[str, str] = {}
        for name, command in commands.items():
            try:
                done = subprocess.run(
                    command, env=dict(self.env), capture_output=True, text=True, timeout=120
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                found[name] = f"failed: {exc}"
                continue
            lines = (done.stdout.strip() or done.stderr.strip()).splitlines()
            found[name] = lines[0] if lines and done.returncode == 0 else f"failed: {lines[:1]}"
        return found


def _python_tool(bin_dir: Path, name: str, env: Mapping[str, str]) -> tuple[str, ...] | None:
    """Command of a Python tool that ships with Yosys (``sby``, ``yosys-smtbmc``).

    On Windows the suite starts these through ``.exe`` launchers that fail outside its own
    shell and whenever the install path contains a space, so the script is run directly with
    the suite's Python.
    """
    script = bin_dir / f"{name}-script.py"
    if script.is_file():
        for python in (bin_dir.parent / "lib" / "python3.exe", bin_dir / "python3.exe"):
            if python.is_file():
                return (str(python), str(script))
    found = shutil.which(name, path=env.get("PATH"))
    return (found,) if found else None


def _native(bin_dir: Path, kind: str) -> Toolchain | None:
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    root = bin_dir.parent
    env["PATH"] = os.pathsep.join([str(bin_dir), str(root / "lib"), os.environ.get("PATH", "")])
    if (root / "environment.bat").is_file():  # what the suite's own shell sets
        env["YOSYSHQ_ROOT"] = f"{root}{os.sep}"
        env["PYTHON_EXECUTABLE"] = str(root / "lib" / "python3.exe")
        env["SSL_CERT_FILE"] = str(root / "etc" / "cacert.pem")
    yosys = shutil.which("yosys", path=str(bin_dir))
    smtbmc = _python_tool(bin_dir, "yosys-smtbmc", env)
    solvers = _solvers(env["PATH"])
    if yosys is None or smtbmc is None or not solvers:
        return None
    return Toolchain(kind, (yosys,), smtbmc, solvers, env, _python_tool(bin_dir, "sby", env))


def _solvers(path: str) -> tuple[str, ...]:
    return tuple(name for name, binary in SOLVERS.items() if shutil.which(binary, path=path))


def _yowasp() -> Toolchain | None:
    # z3-solver installs its binary in <prefix>/bin, also on Windows, where scripts go elsewhere.
    folders = [sysconfig.get_path("scripts"), str(Path(sys.prefix) / "bin")]
    path = os.pathsep.join([*folders, os.environ.get("PATH", "")])
    yosys = shutil.which("yowasp-yosys", path=path)
    smtbmc = shutil.which("yowasp-yosys-smtbmc", path=path)
    solvers = _solvers(path)
    if yosys is None or smtbmc is None or not solvers:
        return None
    sby = shutil.which("yowasp-sby", path=path)
    env = {**os.environ, "PATH": path}
    return Toolchain("yowasp", (yosys,), (smtbmc,), solvers, env, (sby,) if sby else None)


def find_toolchain(suite: str | Path | None = None, *, kind: str | None = None) -> Toolchain:
    """Locate the tools.

    Args:
        suite: OSS CAD Suite folder; default ``$ARGUS_OSS_CAD_SUITE``.
        kind: accept only this kind of installation (``suite``, ``path`` or ``yowasp``).

    Raises:
        ToolsNotFoundError: nothing usable was found.
    """
    suite = suite or os.environ.get("ARGUS_OSS_CAD_SUITE") or None
    if suite and kind in (None, "suite"):
        root = Path(suite)
        for bin_dir in (root / "bin", root):
            found = _native(bin_dir.absolute(), "suite")
            if found is not None:
                return found
    if kind in (None, "path"):
        yosys = shutil.which("yosys")
        found = _native(Path(yosys).absolute().parent, "path") if yosys else None
        if found is not None:
            return found
    if kind in (None, "yowasp"):
        found = _yowasp()
        if found is not None:
            return found
    raise ToolsNotFoundError(
        "Yosys with an SMT solver was not found. Install `pip install yowasp-yosys z3-solver`, "
        "or unpack the OSS CAD Suite and set ARGUS_OSS_CAD_SUITE to its folder."
    )


# ----------------------------------------------------------------------------- processes
@dataclass(frozen=True)
class RunResult:
    """Outcome of :func:`run_tool`; ``returncode`` is ``None`` after a timeout."""

    returncode: int | None
    output: str
    seconds: float

    @property
    def timed_out(self) -> bool:
        """Whether the process was killed at the time limit."""
        return self.returncode is None

    @property
    def ok(self) -> bool:
        """Whether the process ended with exit code 0."""
        return self.returncode == 0

    def error(self) -> str:
        """The most useful line of a failed run."""
        lines = [line.strip() for line in self.output.splitlines() if line.strip()]
        errors = [line for line in lines if "ERROR" in line or "Error" in line]
        return (errors or lines or [f"exit code {self.returncode}"])[-1][:300]


def kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Kill a process started by :func:`run_tool` and everything it started."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        process.kill()
    process.wait()


def run_tool(
    command: Sequence[str],
    cwd: str | Path,
    env: Mapping[str, str],
    timeout: float,
    log_name: str,
) -> RunResult:
    """Run a tool, writing stdout and stderr to ``<cwd>/<log_name>``.

    A timeout kills the whole process tree and is reported in the result, as is a tool that
    cannot be started; nothing is raised for either.
    """
    log = Path(cwd) / log_name
    start = time.perf_counter()
    returncode: int | None
    with log.open("wb") as out:  # a file, so a stuck grandchild cannot block a pipe
        try:
            process = subprocess.Popen(
                list(command),
                cwd=str(cwd),
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            return RunResult(127, f"ERROR: cannot start {command[0]}: {exc}", 0.0)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(process)
            returncode = None
        except BaseException:
            kill_tree(process)
            raise
    seconds = time.perf_counter() - start
    return RunResult(returncode, log.read_text(encoding="utf-8", errors="replace"), seconds)
