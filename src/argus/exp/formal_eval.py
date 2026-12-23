"""E5: what the formal stage does to the alerts of a trained model.

For each selected test design the highest-ranked lines are checked with
:func:`argus.formal.confirm_alerts`. An alert whose conditions are proved unreachable is
dropped. Per ``k`` the evaluation counts false alerts (clean lines) and true alerts (Trojan
lines) among the top ``k`` before and after that. Dropping is the only effect: reachable alerts
keep their rank, because reachability does not distinguish a Trojan from normal logic.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from argus.cache import atomic_write_text, cache_key
from argus.dataset import Sample
from argus.exp.prepare import line_arrays
from argus.formal import FORMAL_VERSION, FormalConfig, confirm_alerts

__all__ = ["check_designs", "select_designs", "summarize_checks"]

KS = (5, 10, 20)


def select_designs(
    samples: Sequence[Sample], scores: Mapping[str, np.ndarray], limit: int | None, seed: int = 0
) -> list[Sample]:
    """Scored samples, at most ``limit`` with and ``limit`` without a Trojan (random subset)."""
    rng = np.random.default_rng(seed)
    out: list[Sample] = []
    for trojan in (True, False):
        found = [s for s in samples if s.id in scores and s.is_trojan == trojan]
        if limit is not None and len(found) > limit:
            found = [found[i] for i in sorted(rng.choice(len(found), limit, replace=False))]
        out += found
    return out


def check_designs(
    samples: Sequence[Sample],
    scores: Mapping[str, np.ndarray],
    out: str | Path,
    config: FormalConfig | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Check the top alerts of every design; resumes from ``out``.

    A stored design is checked again if its source, its top lines or the formal stage changed. The
    summary covers exactly the given designs.

    Args:
        samples: the designs.
        scores: line scores per sample id, aligned to the code lines of the sample.
        out: JSON file, rewritten after every design.
        config: limits of the formal stage.
        workers: checks at the same time.
    """
    config = config or FormalConfig()
    path = Path(out)
    doc: dict[str, Any] = {"designs": {}}
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
    for i, sample in enumerate(samples, start=1):
        lines, ranked, y_line = line_arrays(sample)
        values = scores[sample.id]
        order = [j for j in np.argsort(-values, kind="stable") if ranked[j]][: max(KS)]
        key = cache_key(
            sample.files,
            {
                "top": sample.top, "lines": [lines[j] for j in order],
                "labels": [int(y_line[j]) for j in order], "formal": FORMAL_VERSION,
                "depth": config.depth, "timeout": config.timeout,
                "abstract_timeout": config.abstract_timeout,
                "max_conditions": config.max_conditions,
            },
        )  # fmt: skip
        if doc["designs"].get(sample.id, {}).get("key") == key:
            continue
        start = time.perf_counter()
        results = confirm_alerts(
            sample.files, sample.top, [lines[j] for j in order], config, max_workers=workers
        )
        doc["designs"][sample.id] = {
            "key": key,
            "dataset": sample.dataset,
            "is_trojan": sample.is_trojan,
            "seconds": round(time.perf_counter() - start, 2),
            "alerts": [
                {
                    "file": r["file"], "line": r["line"], "trojan": bool(y_line[j]),
                    "status": r["status"], "detail": str(r["detail"])[:160],
                    "conditions": len(r["conditions"]), "seconds": round(r["seconds"], 2),
                }
                for j, r in zip(order, results, strict=True)
            ],
        }  # fmt: skip
        atomic_write_text(path, json.dumps(doc, indent=1) + "\n")
        print(f"{i}/{len(samples)} {sample.id}", flush=True)
    doc["designs"] = {s.id: doc["designs"][s.id] for s in samples}
    doc["summary"] = summarize_checks(doc["designs"])
    atomic_write_text(path, json.dumps(doc, indent=1) + "\n")
    return doc


def summarize_checks(designs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Counts per dataset (and over ``all``) and ``k``."""
    out: dict[str, Any] = {}
    for dataset in ["all", *sorted({d["dataset"] for d in designs.values()})]:
        own = [d for d in designs.values() if dataset in ("all", d["dataset"])]
        per_k = {}
        for k in KS:
            alerts = [a for d in own for a in d["alerts"][:k]]
            kept = [a for a in alerts if a["status"] != "unreachable"]
            true, true_kept = (sum(a["trojan"] for a in x) for x in (alerts, kept))
            per_k[str(k)] = {
                "alerts": len(alerts),
                "false_alerts_per_design": (len(alerts) - true) / len(own),
                "false_alerts_per_design_after": (len(kept) - true_kept) / len(own),
                "true_alerts": true,
                "true_alerts_kept": true_kept,
                "true_alert_survival": true_kept / true if true else None,
                "statuses": dict(Counter(a["status"] for a in alerts)),
                "statuses_of_true_alerts": dict(
                    Counter(a["status"] for a in alerts if a["trojan"])
                ),
            }
        out[dataset] = {
            "designs": len(own),
            "median_seconds_per_design": statistics.median(d["seconds"] for d in own),
            "k": per_k,
        }
    return out
