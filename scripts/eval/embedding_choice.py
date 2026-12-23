"""Choose the line-embedding model for the text pipeline (plan WP6).

For every candidate model this script embeds a subset of the samples, fits the text-only
baseline (:class:`argus.text.features.TextFeaturizer` + ``HistGradientBoostingClassifier``) on
part of the base designs and reports the line-level PR-AUC on the others, together with GPU
type, GPU memory and seconds per design. Designs that share a base never cross the split.

Pass only samples that belong to the training or validation part of the study's splits: the
choice made here must not see test data.

Usage::

    python scripts/eval/embedding_choice.py --samples data/generated/train.jsonl \\
        --models hash qwen2.5-coder-1.5b verilog-coder-1.5b --root data/emb \\
        --designs 200 --out results/embedding_choice.json

Embeddings are cached below ``--root``. Cost figures come from all recorded runs of a model on
the same device (``<root>/<model>/runs.jsonl``), so they stay available when everything is
cached; they are ``null`` if none was recorded. They exclude the time to load the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from argus.cache import atomic_write_text
from argus.dataset import Sample, code_lines, read_samples
from argus.text.embed import (
    LineEmbeddings,
    create_embedder,
    embed_designs,
    load_embeddings,
    read_runs,
)
from argus.text.features import TextFeaturizer


def select_samples(samples: Sequence[Sample], designs: int, seed: int) -> list[Sample]:
    """Whole base designs in random order until ``designs`` samples are reached."""
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.base].append(sample)
    bases = sorted(groups)
    np.random.default_rng(seed).shuffle(bases)
    chosen: list[Sample] = []
    for base in bases:
        if len(chosen) >= designs:
            break
        chosen.extend(groups[base])
    return chosen


def split_bases(samples: Sequence[Sample], fraction: float, seed: int) -> set[str]:
    """Base designs held out for validation."""
    bases = sorted({s.base for s in samples})
    if len(bases) < 2:
        raise ValueError("need at least two base designs to split")
    np.random.default_rng(seed).shuffle(bases)
    return set(bases[: min(len(bases) - 1, max(1, round(fraction * len(bases))))])


def line_labels(sample: Sample) -> np.ndarray:
    """1 for every code line that belongs to the Trojan."""
    trojan = {(name, line) for name, lines in sample.trojan_lines.items() for line in lines}
    return np.asarray([key in trojan for key in code_lines(sample.files)], dtype=np.int8)


def evaluate(
    samples: Sequence[Sample],
    embeddings: Sequence[LineEmbeddings],
    *,
    fraction: float,
    seed: int,
    components: int,
) -> dict[str, float]:
    """Line-level PR-AUC of the text-only baseline for one split seed."""
    held_out = split_bases(samples, fraction, seed)
    train = [i for i, s in enumerate(samples) if s.base not in held_out]
    valid = [i for i, s in enumerate(samples) if s.base in held_out]
    labels = [line_labels(s) for s in samples]
    y_train = np.concatenate([labels[i] for i in train])
    y_valid = np.concatenate([labels[i] for i in valid])
    if not 0 < y_train.sum() < len(y_train) or not y_valid.any():
        raise ValueError(f"seed {seed}: a side of the split has no Trojan or no clean lines")

    featurizer = TextFeaturizer(components, seed=seed).fit(embeddings[i] for i in train)
    model = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced")
    model.fit(np.concatenate([featurizer.transform(embeddings[i]) for i in train]), y_train)
    scores = [model.predict_proba(featurizer.transform(embeddings[i]))[:, 1] for i in valid]
    per_design = [
        average_precision_score(labels[i], score)
        for i, score in zip(valid, scores, strict=True)
        if labels[i].any()
    ]
    return {
        "seed": seed,
        "pr_auc": float(average_precision_score(y_valid, np.concatenate(scores))),
        "pr_auc_mean_per_trojan_design": float(np.mean(per_design)),
        "trojan_line_share": float(y_valid.mean()),
        "train_designs": len(train),
        "valid_designs": len(valid),
        "valid_lines": len(y_valid),
    }


def cost(model_key: str, root: Path) -> dict[str, Any]:
    """Cost of the recorded embedding runs on the device of the last run."""
    runs = read_runs(model_key, root)
    runs = [r for r in runs if (r.device_name, r.dtype) == (runs[-1].device_name, runs[-1].dtype)]
    seconds = sum(r.seconds for r in runs)
    embedded = sum(r.embedded for r in runs)
    computed = sum(r.lines_computed for r in runs)
    memory = [r.peak_memory_mb for r in runs if r.peak_memory_mb is not None]
    return {
        "device": runs[-1].device_name if runs else None,
        "dtype": runs[-1].dtype if runs else None,
        "designs_embedded": embedded,
        "seconds_per_design": seconds / embedded if embedded else None,
        "seconds_per_1000_computed_lines": 1000 * seconds / computed if computed else None,
        "peak_memory_mb": max(memory, default=None),
    }


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def run_candidate(key: str, samples: Sequence[Sample], args: argparse.Namespace) -> dict[str, Any]:
    """Embed the samples with one model and evaluate the baseline on every seed."""
    embeddings = [load_embeddings(s.files, key, args.root) for s in samples]
    if any(e is None for e in embeddings):
        embedder = create_embedder(key, device=args.device)
        embed_designs((s.files for s in samples), embedder, args.root)
        del embedder
        embeddings = [load_embeddings(s.files, key, args.root) for s in samples]
    vectors = [e for e in embeddings if e is not None]
    if len(vectors) != len(samples):
        raise RuntimeError(f"{key}: {len(samples) - len(vectors)} designs have no embedding")
    folds = [
        evaluate(
            samples, vectors, fraction=args.valid_fraction, seed=seed, components=args.components
        )
        for seed in args.seeds
    ]
    values = [f["pr_auc"] for f in folds]
    return {
        "model": key,
        "dimension": int(vectors[0].lines.shape[1]),
        "pr_auc_mean": float(np.mean(values)),
        "pr_auc_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "folds": folds,
        "cost": cost(key, args.root),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison and write the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--samples", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", default=["hash", "qwen2.5-coder-1.5b", "verilog-coder-1.5b"]
    )
    parser.add_argument("--root", type=Path, default=Path("data/emb"))
    parser.add_argument("--out", type=Path, default=Path("results/embedding_choice.json"))
    parser.add_argument("--designs", type=int, default=200, help="validation subset size")
    parser.add_argument("--valid-fraction", type=float, default=0.3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--components", type=int, default=128, help="PCA dimension")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.perf_counter()
    try:
        pool = [sample for path in args.samples for sample in read_samples(path)]
        samples = select_samples(pool, args.designs, args.seeds[0])
        rows = [run_candidate(key, samples, args) for key in args.models]
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = {
        "question": "Which line-embedding model gives the best text-only line-level PR-AUC?",
        "selected": max(rows, key=lambda row: row["pr_auc_mean"])["model"],
        "samples": {
            "files": {
                path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in args.samples
            },
            "designs": len(samples),
            "bases": len({s.base for s in samples}),
            "trojan_designs": sum(s.is_trojan for s in samples),
            "code_lines": sum(len(code_lines(s.files)) for s in samples),
        },
        "config": {
            "designs": args.designs,
            "valid_fraction": args.valid_fraction,
            "seeds": args.seeds,
            "components": args.components,
        },
        "run": {
            "commit": _git_commit(),
            "started": started,
            "seconds": round(time.perf_counter() - clock, 1),
            "machine": platform.platform(),
        },
        "models": rows,
    }
    atomic_write_text(args.out, json.dumps(report, indent=1) + "\n")
    print(f"{'model':<24} {'PR-AUC':>8} {'s/design':>9} {'GPU MB':>8}  device")
    for row in rows:
        c = row["cost"]
        seconds = "n/a" if c["seconds_per_design"] is None else f"{c['seconds_per_design']:.3f}"
        memory = "n/a" if c["peak_memory_mb"] is None else f"{c['peak_memory_mb']:.0f}"
        print(
            f"{row['model']:<24} {row['pr_auc_mean']:>8.4f} {seconds:>9} {memory:>8}  {c['device']}"
        )
    print(f"selected {report['selected']}; written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
