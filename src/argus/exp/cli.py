"""``argus exp``: run experiments and write reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

__all__ = ["add_cli"]


def _cmd_run(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from argus.exp.run import ExperimentConfig, run_experiment

    try:
        config = ExperimentConfig.load(args.config)
        changes: dict[str, Any] = {
            key: tuple(value)
            for key, value in (
                ("models", args.models), ("splits", args.splits), ("seeds", args.seeds),
            )
            if value
        }  # fmt: skip
        paths = run_experiment(replace(config, **changes), args.jobs, args.force)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(paths)} result files are up to date")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from argus.exp.report import write_report

    if not Path(args.runs).is_dir():
        print(f"error: no run files at {args.runs}; run `argus exp run` first", file=sys.stderr)
        return 2
    for path in write_report(args.runs, args.output, args.resamples).values():
        print(path)
    return 0


def _cmd_llm(args: argparse.Namespace) -> int:
    from argus.datagen.llm import LLMClient, LLMError
    from argus.exp.llm_baseline import score_samples
    from argus.exp.run import ExperimentConfig, load_samples

    try:
        config = ExperimentConfig.load(args.config)
        if config.llm_scores is None:
            raise ValueError(f"{args.config}: the key `llm_scores` is missing")
        generated, external, _ = load_samples(config)
        client = LLMClient(args.model, args.cache, args.server)
        found = score_samples([*generated, *external], client, config.llm_scores, args.workers)
    except (OSError, ValueError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{config.llm_scores}: {len(found)} designs")
    return 0


def _cmd_formal(args: argparse.Namespace) -> int:
    import numpy as np

    from argus.exp.formal_eval import check_designs, select_designs
    from argus.exp.run import ExperimentConfig, load_samples
    from argus.formal import FormalConfig

    try:
        config = ExperimentConfig.load(args.config)
        if config.line_scores is None:
            raise ValueError(f"{args.config}: the key `line_scores` is missing")
        generated, external, _ = load_samples(config)
        chosen, scores = [], {}
        for split in args.splits:
            root = Path(config.line_scores) / split
            pattern = f"*/{args.model.replace('/', '+')}/seed{args.seed}.npz"
            paths = sorted(root.glob(pattern))
            if not paths:
                raise FileNotFoundError(f"no line scores at {root / pattern}")
            for path in paths:
                with np.load(path) as doc:
                    scores.update({k: doc[k] for k in doc.files if not k.endswith("@canonical")})
            pool = external if split == "S4" else generated
            pool = [s for s in pool if s.is_trojan or args.with_clean]
            chosen += select_designs(pool, scores, args.limit)
        limits = FormalConfig(depth=args.depth, timeout=args.timeout)
        doc = check_designs(chosen, scores, args.output, limits, args.workers)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.output}: {len(doc['designs'])} designs")
    return 0


def _cmd_relabel(args: argparse.Namespace) -> int:
    from argus.dataset import read_samples
    from argus.exp.relabel import prepare_pairs
    from argus.exp.relabel_report import run_relabeled, write_relabeled_report
    from argus.graph.digraph import GraphConfig

    out = Path(args.output)
    settings = {
        "uncollapsed": ("Phase 1 graphs (constant tables unrolled)", None),
        "collapsed": ("Decision D1: constant tables collapsed into one node", 16),
    }
    if not args.report_only:
        if not Path(args.samples).is_file():
            print(f"error: {args.samples} not found; run `argus external build`", file=sys.stderr)
            return 2
        samples = list(read_samples(args.samples))
        for name in args.graphs:
            config = GraphConfig(collapse_tables_from=settings[name][1])
            designs = prepare_pairs(samples, config, args.jobs)
            run_relabeled(
                designs, out / name, args.seeds, args.device,
                {"collapse_tables_from": settings[name][1], "device": args.device},
            )  # fmt: skip
    found = {
        title: out / name / "results.json"
        for name, (title, _) in settings.items()
        if (out / name / "results.json").is_file()
    }
    if not found:
        print(f"error: no results below {out}", file=sys.stderr)
        return 2
    print(write_relabeled_report(found, out / "REPORT.md"))
    return 0


def add_cli(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``exp`` group."""
    parser = subparsers.add_parser("exp", help="run experiments and write reports")
    commands = parser.add_subparsers(dest="exp_command", required=True)

    run = commands.add_parser("run", help="run the experiments of a YAML config (resumable)")
    run.add_argument("config")
    run.add_argument("--models", nargs="+", help="only these models")
    run.add_argument("--splits", nargs="+", help="only these splits")
    run.add_argument("--seeds", nargs="+", type=int, help="only these seeds")
    run.add_argument("--jobs", type=int, help="processes for graph building")
    run.add_argument("--force", action="store_true", help="repeat finished runs")
    run.set_defaults(func=_cmd_run)

    report = commands.add_parser("report", help="write all tables from the run files")
    report.add_argument("--runs", default="results/v2/runs")
    report.add_argument("-o", "--output", default="results/v2")
    report.add_argument("--resamples", type=int, default=2000)
    report.set_defaults(func=_cmd_report)

    llm = commands.add_parser("llm", help="score all designs of a config with a prompted model")
    llm.add_argument("config")
    llm.add_argument("--server", default=None, help="OpenAI-compatible server; default: cache only")
    llm.add_argument("--model", required=True, help="model name for the cache and the records")
    llm.add_argument("--cache", default="data/llm/cache")
    llm.add_argument("--workers", type=int, default=4, help="concurrent requests")
    llm.set_defaults(func=_cmd_llm)

    formal = commands.add_parser("formal", help="E5: check the top alerts of a trained model")
    formal.add_argument("config")
    formal.add_argument("--model", default="fusion-rgcn")
    formal.add_argument("--splits", nargs="+", default=["S1", "S4"])
    formal.add_argument("--seed", type=int, default=0)
    formal.add_argument("--limit", type=int, help="at most this many Trojan designs per split")
    formal.add_argument("--with-clean", action="store_true", help="also check clean designs")
    formal.add_argument("--depth", type=int, default=30)
    formal.add_argument("--timeout", type=float, default=60.0, help="seconds per check")
    formal.add_argument("--workers", type=int, default=4)
    formal.add_argument("-o", "--output", default="results/v2/formal_alerts.json")
    formal.set_defaults(func=_cmd_formal)

    relabel = commands.add_parser("relabel", help="E1: Phase 1 models, WL and exact labels")
    relabel.add_argument("--samples", default="data/trusthub/samples.jsonl")
    relabel.add_argument("-o", "--output", default="results/v1_relabeled")
    relabel.add_argument(
        "--graphs", nargs="+", choices=("uncollapsed", "collapsed"),
        default=["uncollapsed", "collapsed"],
    )  # fmt: skip
    relabel.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    relabel.add_argument("--device", default="cpu")
    relabel.add_argument("--jobs", type=int, default=3)
    relabel.add_argument("--report-only", action="store_true")
    relabel.set_defaults(func=_cmd_relabel)
