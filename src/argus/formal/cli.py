"""``argus formal doctor`` and ``argus formal check``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from argus.formal.types import CoverResult, FormalConfig

__all__ = ["add_cli"]


def _cmd_doctor(args: argparse.Namespace) -> int:
    from argus.formal.tools import ToolsNotFoundError, find_toolchain

    found: list[dict[str, Any]] = []
    problem = ""
    for kind in ("suite", "path", "yowasp"):
        try:
            tools = find_toolchain(args.suite, kind=kind)
        except ToolsNotFoundError as exc:
            problem = str(exc)
            continue
        found.append(
            {
                "kind": tools.kind,
                "yosys": " ".join(tools.yosys),
                "yosys-smtbmc": " ".join(tools.smtbmc),
                "solvers": list(tools.solvers),
                "versions": tools.versions(),
            }
        )
    usable = bool(found) and not any(
        version.startswith("failed")
        for name, version in found[0]["versions"].items()
        if name != "sby"  # reported, but not used
    )
    if args.format == "json":
        print(json.dumps({"ok": usable, "toolchains": found}, indent=2))
        return 0 if usable else 1
    if not found:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    for number, entry in enumerate(found):
        print(f"{entry['kind']}{' (used)' if number == 0 else ''}")
        print(f"  yosys        : {entry['yosys']}")
        print(f"  yosys-smtbmc : {entry['yosys-smtbmc']}")
        print(f"  solvers      : {', '.join(entry['solvers'])} (first is the default)")
        for name, version in entry["versions"].items():
            print(f"  {name:<13}: {version}")
    if not usable:
        print("error: a tool of the first toolchain does not start", file=sys.stderr)
    return 0 if usable else 1


def _read(paths: list[str]) -> dict[str, str]:
    files: dict[str, str] = {}
    for given in paths:
        path = Path(given)
        found = sorted(path.rglob("*.v")) if path.is_dir() else [path]
        if not found:
            raise FileNotFoundError(f"no .v files in {path}")
        for file in found:
            files[file.as_posix()] = file.read_text(encoding="utf-8", errors="replace")
    return files


def _config(args: argparse.Namespace) -> FormalConfig:
    from argus.formal.types import FormalConfig

    return FormalConfig(
        depth=args.depth,
        reset_cycles=args.reset_cycles,
        timeout=args.timeout,
        solver=args.solver,
        include_dirs=tuple(args.include_dir),
        witness_dir=args.witness_dir,
        keep_dir=args.keep_dir,
        oss_cad_suite=args.suite,
    )


def _locate(files: Mapping[str, str], text: str) -> tuple[str, int]:
    """Resolve ``file:line``; the file may be given by the end of its path."""
    name, _, number = text.rpartition(":")
    if not name or not number.isdigit():
        raise ValueError(f"expected FILE:LINE, got {text!r}")
    name = Path(name).as_posix()
    matches = [f for f in files if f == name] or [f for f in files if f.endswith(f"/{name}")]
    if len(matches) != 1:
        raise ValueError(f"{name!r} matches {len(matches)} input files")
    return matches[0], int(number)


def _cmd_check(args: argparse.Namespace) -> int:
    from argus.formal.confirm import check_cover, confirm_alerts
    from argus.formal.types import Condition

    if bool(args.at) == bool(args.expr):
        print("error: give either --at FILE:LINE or --module with --expr", file=sys.stderr)
        return 2
    if args.expr and not args.module:
        print("error: --expr needs --module", file=sys.stderr)
        return 2
    try:
        files = _read(args.files)
        config = _config(args)
        locations = [_locate(files, text) for text in args.at]
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results: list[dict[str, Any]]
    if args.expr:
        condition = Condition(next(iter(files)), 1, args.module, args.expr)
        found: CoverResult = check_cover(files, args.top, condition, config)
        results = [{"module": args.module, "expr": args.expr, **found.to_dict()}]
    else:
        results = confirm_alerts(files, args.top, locations, config, args.jobs)
    if args.format == "json":
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            _print(result)
    return 0


def _print(result: Mapping[str, Any]) -> None:
    where = f"{result['file']}:{result['line']}" if "file" in result else result["expr"]
    print(f"{where}: {result['status']} ({result['seconds']:.1f} s)")
    for check in result.get("conditions", ()):
        print(f"  {check['status']}: {check['module']}: {check['expr']}")
    if result["detail"]:
        print(f"  {result['detail']}")
    witness = result["witness"]
    if witness:
        values = ", ".join(f"{name}={value}" for name, value in witness["values"].items())
        print(f"  cycle {witness['cycle']}: {values}")
        print(f"  trace: {witness['vcd']}")


def add_cli(subparsers: Any) -> None:
    """Add the ``formal`` command to the ``argus`` argument parser."""
    formal = subparsers.add_parser("formal", help="check formally whether a condition can hold")
    commands = formal.add_subparsers(dest="formal_command", required=True)

    doctor = commands.add_parser("doctor", help="report the Yosys and solver binaries found")
    doctor.add_argument("--suite", help="OSS CAD Suite folder (default: $ARGUS_OSS_CAD_SUITE)")
    doctor.add_argument("--format", choices=("text", "json"), default="text")
    doctor.set_defaults(func=_cmd_doctor)

    check = commands.add_parser("check", help="check the condition at a line or an expression")
    check.add_argument("files", nargs="+", help="Verilog files or folders")
    check.add_argument("--top", help="top module (default: detected)")
    check.add_argument("--at", action="append", default=[], metavar="FILE:LINE")
    check.add_argument("--module", help="module in which --expr is evaluated")
    check.add_argument("--expr", help="Verilog expression to reach")
    check.add_argument("--depth", type=int, default=30, help="cycles after reset (default: 30)")
    check.add_argument("--reset-cycles", type=int, default=1)
    check.add_argument("--timeout", type=float, default=120.0, help="seconds per concrete run")
    check.add_argument("--solver", help="yices, boolector, bitwuzla or z3 (default: fastest)")
    check.add_argument("--jobs", type=int, default=2, help="checks run at the same time")
    check.add_argument("--include-dir", "-I", action="append", default=[])
    check.add_argument("--witness-dir", help="where VCD traces are written")
    check.add_argument("--keep-dir", help="keep all work files here")
    check.add_argument("--suite", help="OSS CAD Suite folder (default: $ARGUS_OSS_CAD_SUITE)")
    check.add_argument("--format", choices=("text", "json"), default="text")
    check.set_defaults(func=_cmd_check)
