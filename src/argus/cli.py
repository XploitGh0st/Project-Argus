"""Command line interface of Argus.

Examples::

    argus parse design.v --top top --out out/          # ast.pkl + ast.json
    argus graph build design.v --top top -o graph.json  # digraph 2.0 (--schema 1.0: Phase 1)
    argus graph coverage data/trusthub -o cov.json      # line coverage on Trust-Hub
    argus graph dfg out/ast.pkl --out out/              # dfg.json
    argus graph fsm out/ast.pkl --out out/              # cfg.json
    argus graph merge out/cfg.json out/dfg.json --out out/
    argus label diff --clean a/ --infected b/ -o l.json # exact Trojan lines
    argus scan rtl/ --confirm                           # rank lines, check the top ones formally
    argus scan design.v --engine v1 --format json       # Phase 1 HGB model
    argus data verify data/trusthub                     # check benchmarks against SHA256SUMS
    argus dataset generate --server URL --generator M   # insert Trojans with a local model
    argus external build                                # Trust-Hub, GHOST and clean IP samples
    argus text embed samples.jsonl --model M            # line embeddings
    argus formal check design.v --line 42               # can the condition at a line hold?
    argus exp run configs/main.yaml                     # train and evaluate; then exp report

``parse``, ``graph dfg``, ``graph fsm`` and ``graph merge`` keep the arguments, output
and exit codes of the former ``argus-ast``, ``argus-dfg``, ``argus-cfg`` and
``argus-digraph`` commands. ``scan`` exits with 0 (no finding), 1 (suspicious) or 2 (error), like
``scripts/v1/scan.py``; ``--engine v1`` also keeps the output of that script.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from argus import __version__

__all__ = ["main"]


# --------------------------------------------------------------------------- parse
def _cmd_parse(args: argparse.Namespace) -> int:
    from argus.frontend import parse_verilog
    from argus.frontend.preprocess import TopModuleError

    try:
        artifact = parse_verilog(
            args.files,
            args.top,
            preprocess=not args.no_preprocess,
            rename_top_to=args.rename_top,
        )
    except (TopModuleError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    paths = artifact.save(args.out)
    print(f"top module : {artifact.top_module}")
    print(f"modules    : {', '.join(artifact.module_names())}")
    for kind, path in paths.items():
        print(f"{kind:<10} : {path}")
    return 0


# --------------------------------------------------------------------------- graph
def _cmd_graph_build(args: argparse.Namespace) -> int:
    from argus.graph.digraph import build_graph
    from argus.scan import build_digraph, load_target_files

    files: dict[str, str] = {}
    try:
        for target in args.targets:
            files.update(load_target_files(Path(target).resolve()))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.schema == "1.0":
        digraph, top = build_digraph(files, args.top)
    else:
        graph = build_graph(files, args.top, include_dirs=args.include_dir)
        digraph, top = graph.to_dict(), graph.top_module
    text = json.dumps(digraph, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"top module : {top}")
        print(f"nodes      : {len(digraph['nodes'])}")
        print(f"edges      : {len(digraph['edges'])}")
        print(f"written    : {out}")
    else:
        print(text)
    return 0


def _cmd_graph_coverage(args: argparse.Namespace) -> int:
    from argus.cache import atomic_write_text
    from argus.trusthub import audit, load_benchmarks

    try:
        benchmarks = load_benchmarks(args.data_dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = audit(benchmarks, jobs=args.jobs)
    if args.output:
        atomic_write_text(Path(args.output), json.dumps(result, indent=1) + "\n")
    summary = result["summary"]
    print(f"designs built        : {summary['built']}/{summary['designs']}")
    for failure in summary["failed"]:
        print(f"  FAILED {failure}")
    if summary["logic_nodes"]:
        print(f"logic nodes with line: {summary['logic_nodes_with_line_share']:.4%}")
        print(f"worst design         : {summary['min_design_share']:.4%}")
    return 0 if not summary["failed"] else 1


def _cmd_graph_dfg(args: argparse.Namespace) -> int:
    from argus.graph.dfg import build_dfg

    try:
        result = build_dfg(args.ast, args.top, resolve_constants=args.resolve_constants)
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    path = result.save(args.out)
    print(f"top module : {result.top_module}")
    print(f"signals    : {len(result.signals())}")
    print(f"nodes      : {len(result.nodes)}")
    print(f"edges      : {len(result.edges)}")
    print(f"written    : {path}")
    return 0


def _cmd_graph_fsm(args: argparse.Namespace) -> int:
    from argus.graph.fsm import DEFAULT_FSM_HINTS, build_cfg

    kwargs = {}
    if args.fsm_hint:
        kwargs["fsm_hints"] = (*DEFAULT_FSM_HINTS, *args.fsm_hint)

    try:
        result = build_cfg(args.ast, args.top, **kwargs)
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    path = result.save(args.out)
    print(f"top module : {result.top_module}")
    print(f"FSMs       : {len(result.fsms)}")
    for fsm in result.fsms:
        print(f"  {fsm.signal}: {len(fsm.states)} states, {len(fsm.transitions)} transitions")
    print(f"written    : {path}")
    return 0


def _cmd_graph_merge(args: argparse.Namespace) -> int:
    from argus.graph.inputs import CFG_KIND, DFG_KIND, load_json
    from argus.graph.merge_v1 import merge_graphs

    try:
        cfg_doc = load_json(args.cfg, CFG_KIND)
        dfg_doc = load_json(args.dfg, DFG_KIND)
    except (ValueError, OSError) as exc:
        print(f"error loading inputs: {exc}", file=sys.stderr)
        return 2

    if cfg_doc["top_module"] != dfg_doc["top_module"]:
        print(
            f"error: top_module mismatch (cfg: {cfg_doc['top_module']}, "
            f"dfg: {dfg_doc['top_module']})",
            file=sys.stderr,
        )
        return 2

    try:
        result = merge_graphs(cfg_doc, dfg_doc)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report any merge failure
        print(f"error merging graphs: {exc}", file=sys.stderr)
        return 2

    path = result.save(args.out)
    print(f"top module : {result.top_module}")
    print(f"nodes      : {len(result.nodes)}")
    print(f"edges      : {len(result.edges)}")
    print(f"written    : {path}")
    return 0


# --------------------------------------------------------------------------- scan
def _cmd_scan(args: argparse.Namespace) -> int:
    target = args.target or args.target_opt
    if not target:
        print("error: a target file or folder is required", file=sys.stderr)
        return 2
    return _scan_v1(args, target) if args.engine == "v1" else _scan_v2(args, target)


def _scan_v2(args: argparse.Namespace, target: str) -> int:
    from argus.detect import DEFAULT_CHECKPOINT, GRAPH_CHECKPOINT, detect, format_report
    from argus.formal import FormalConfig
    from argus.formal.tools import ToolsNotFoundError
    from argus.scan import load_target_files

    if args.graph_out or args.metadata:
        print("error: --graph-out and --metadata need --engine v1", file=sys.stderr)
        return 2
    checkpoint = args.model or (GRAPH_CHECKPOINT if args.no_text else DEFAULT_CHECKPOINT)
    try:
        path = Path(target).resolve()
        found = load_target_files(path)
        root = path if path.is_dir() else path.parent
        files = {Path(name).relative_to(root).as_posix(): text for name, text in found.items()}
        folders = dict.fromkeys([str(Path(name).parent) for name in found] + args.include_dir)
        report = detect(
            files,
            args.top,
            checkpoint=checkpoint,
            top_k=args.top_k,
            threshold=args.threshold,
            confirm=args.confirm,
            formal=FormalConfig(depth=args.depth, include_dirs=tuple(folders)),
            include_dirs=tuple(folders),
            device=args.device,
        )
    except ImportError as exc:
        print(
            f"error: {exc}\nThe v2 scan needs `pip install argus-rtl[ml,text]`; with --no-text, "
            "[ml] is enough, and --engine v1 needs neither.",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError, ToolsNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.format == "json" else format_report(report))
    return 1 if report["verdict"] == "suspicious" else 0


def _scan_v1(args: argparse.Namespace, target: str) -> int:
    from argus.scan import DEFAULT_META_PATH, DEFAULT_MODEL_PATH, format_text_report, scan

    if args.confirm or args.no_text:
        print("error: --confirm and --no-text need --engine v2", file=sys.stderr)
        return 2
    try:
        report, digraph = scan(
            target,
            args.top,
            threshold=args.threshold,
            model_path=args.model or str(DEFAULT_MODEL_PATH),
            metadata_path=args.metadata or str(DEFAULT_META_PATH),
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.graph_out:
        out = Path(args.graph_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(digraph, indent=2), encoding="utf-8")

    if args.format == "json":
        if report["total_nodes"] == 0:
            print(json.dumps(report))
        else:
            print(json.dumps(report, indent=2))
    else:
        print(format_text_report(report))

    return 1 if report["status"] == "trojan_suspect" else 0


# --------------------------------------------------------------------------- data
def _cmd_data_verify(args: argparse.Namespace) -> int:
    from argus.data import verify

    data_dir = Path(args.data_dir)
    root = Path(args.root) if args.root else None
    try:
        result = verify(data_dir, root)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for rel in result.missing:
        print(f"MISSING   {rel}")
    for rel in result.mismatched:
        print(f"MISMATCH  {rel}")
    print(
        f"checked {result.checked} files: {len(result.missing)} missing, "
        f"{len(result.mismatched)} mismatched"
    )
    return 0 if result.ok else 1


def _cmd_data_checksums(args: argparse.Namespace) -> int:
    from argus.data import write_sha256sums

    try:
        out = write_sha256sums(Path(args.data_dir), Path(args.root) if args.root else None)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    n = sum(1 for _ in out.read_text(encoding="utf-8").splitlines())
    print(f"wrote {out} ({n} files)")
    return 0


# --------------------------------------------------------------------------- parser
def _build_parser() -> argparse.ArgumentParser:
    from argus.datagen.cli import add_cli as add_dataset
    from argus.exp.cli import add_cli as add_exp
    from argus.external.cli import add_cli as add_external
    from argus.formal.cli import add_cli as add_formal
    from argus.labels.cli import add_cli as add_label
    from argus.text.cli import add_cli as add_text

    ap = argparse.ArgumentParser(prog="argus", description="Find hardware Trojans in Verilog RTL.")
    ap.add_argument("--version", action="version", version=f"argus {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("parse", help="Verilog -> AST artifact (ast.pkl + ast.json)")
    p.add_argument("files", nargs="+", help="Verilog source file(s)")
    p.add_argument("--top", default=None, help="top module (auto-detected if omitted)")
    p.add_argument("--out", default="out", help="output directory (default: out)")
    p.add_argument("--rename-top", default=None, help="rename top module to this name")
    p.add_argument("--no-preprocess", action="store_true", help="do not strip comments")
    p.set_defaults(func=_cmd_parse)

    g = sub.add_parser("graph", help="build graphs")
    gsub = g.add_subparsers(dest="graph_command", required=True)

    b = gsub.add_parser("build", help="Verilog -> dependency digraph")
    b.add_argument("targets", nargs="+", help="Verilog file(s) or folder(s)")
    b.add_argument("--top", default=None, help="top module (auto-detected if omitted)")
    b.add_argument("-o", "--output", default=None, help="output JSON file (default: stdout)")
    b.add_argument("-I", "--include-dir", action="append", default=[], help="include folder")
    b.add_argument(
        "--schema", choices=["2.0", "1.0"], default="2.0", help="1.0 is the Phase 1 graph"
    )
    b.set_defaults(func=_cmd_graph_build)

    cov = gsub.add_parser(
        "coverage", help="build graph 2.0 for every Trust-Hub design; report nodes with a line"
    )
    cov.add_argument("data_dir", help="dataset folder, e.g. data/trusthub")
    cov.add_argument("-o", "--output", default=None, help="write the full table as JSON")
    cov.add_argument("--jobs", type=int, default=4, help="worker processes (default: 4)")
    cov.set_defaults(func=_cmd_graph_coverage)

    d = gsub.add_parser("dfg", help="ast.pkl -> data-flow graph (dfg.json)")
    d.add_argument("ast", help="path to ast.pkl")
    d.add_argument("--top", default=None, help="top module (default: from the pickle)")
    d.add_argument("--out", default="out", help="output directory (default: out)")
    d.add_argument(
        "--resolve-constants", action="store_true", help="fold parameters/constants first"
    )
    d.set_defaults(func=_cmd_graph_dfg)

    f = gsub.add_parser("fsm", help="ast.pkl -> FSM control-flow graph (cfg.json)")
    f.add_argument("ast", help="path to ast.pkl")
    f.add_argument("--top", default=None, help="top module (default: from the pickle)")
    f.add_argument("--out", default="out", help="output directory (default: out)")
    f.add_argument("--fsm-hint", action="append", help="extra FSM register name fragment")
    f.set_defaults(func=_cmd_graph_fsm)

    m = gsub.add_parser("merge", help="cfg.json + dfg.json -> digraph.json")
    m.add_argument("cfg", help="path to cfg.json")
    m.add_argument("dfg", help="path to dfg.json")
    m.add_argument("--out", default="out", help="output directory (default: out)")
    m.set_defaults(func=_cmd_graph_merge)

    s = sub.add_parser("scan", help="rank the lines of a design by how suspicious they are")
    s.add_argument("target", nargs="?", default=None, help="RTL Verilog file or folder")
    s.add_argument(
        "--target", dest="target_opt", default=None, help="same as the positional target"
    )
    s.add_argument("--top", default=None, help="top module (autodetected if omitted)")
    s.add_argument("--format", choices=["text", "json"], default="text", help="output format")
    s.add_argument("--threshold", type=float, default=None, help="suspicion threshold")
    s.add_argument("--model", default=None, help="model file (default: the released model)")
    s.add_argument("--engine", choices=["v2", "v1"], default="v2", help="v1: the Phase 1 model")
    s.add_argument("--top-k", type=int, default=10, help="lines to report (default: 10)")
    s.add_argument("--confirm", action="store_true", help="check the reported lines formally")
    s.add_argument("--depth", type=int, default=30, help="clock cycles explored by --confirm")
    s.add_argument("--no-text", action="store_true", help="graph-only model, no language model")
    s.add_argument("-I", "--include-dir", action="append", default=[], help="include folder")
    s.add_argument("--device", default=None, help="cpu or cuda (default: the GPU if present)")
    s.add_argument("--metadata", default=None, help="v1 only: path to metadata.json")
    s.add_argument("--graph-out", default=None, help="v1 only: also write the digraph JSON here")
    s.set_defaults(func=_cmd_scan)

    dat = sub.add_parser("data", help="dataset checksums")
    dsub = dat.add_subparsers(dest="data_command", required=True)
    v = dsub.add_parser("verify", help="check benchmark files against <data_dir>/SHA256SUMS")
    v.add_argument("data_dir", help="dataset folder, e.g. data/trusthub")
    v.add_argument("--root", default=None, help="benchmark files (default: <data_dir>/raw)")
    v.set_defaults(func=_cmd_data_verify)
    c = dsub.add_parser("checksums", help="write <data_dir>/SHA256SUMS from manifest.json")
    c.add_argument("data_dir", help="dataset folder, e.g. data/trusthub")
    c.add_argument("--root", default=None, help="benchmark files (default: <data_dir>/raw)")
    c.set_defaults(func=_cmd_data_checksums)
    for add in (add_label, add_dataset, add_external, add_text, add_formal, add_exp):
        add(sub)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``argus`` command line.

    Args:
        argv: arguments without the program name; ``None`` means ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
