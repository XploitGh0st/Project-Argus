"""Run E1 (:mod:`argus.exp.relabel`) and write ``results/v1_relabeled/REPORT.md``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from argus.exp.metrics import DesignRecord, Run, bootstrap_ci, run_metrics
from argus.exp.relabel import LABELS, MODELS, RelabeledDesign, evaluate_fold

__all__ = ["run_relabeled", "write_relabeled_report"]

GROUPS = {"all": "All families", "no-aes": "RS232, PIC16F84, wb_conmax", "aes": "AES only"}
_LABEL_NAMES = {"wl": "WL (Phase 1)", "diff": "exact (source diff)"}


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    if labels.min() == labels.max():
        return None
    return float(roc_auc_score(labels, scores))


def run_relabeled(
    designs: Sequence[RelabeledDesign],
    out: str | Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "cpu",
    settings: Mapping[str, Any] | None = None,
) -> Path:
    """Evaluate every model, label set, family and seed; write ``results.json``.

    The file is rewritten after every fold, and finished folds are skipped on a restart with
    the same ``settings``.
    """
    path = Path(out) / "results.json"
    doc: dict[str, Any] = {"settings": dict(settings or {}), "folds": {}}
    if path.is_file():
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["settings"] == doc["settings"]:
            doc = found
    families = sorted({d.family for d in designs if d.is_trojan})
    by_id = {d.id: d for d in designs}
    for seed in seeds:
        for family in families:
            for labels in LABELS:
                key = f"{labels}/{family}/{seed}"
                if key in doc["folds"]:
                    continue
                rows: dict[str, Any] = {}
                scores = evaluate_fold(designs, family, labels, seed, device)
                for model, per_design in scores.items():
                    rows[model] = {}
                    for design_id, values in per_design.items():
                        d = by_id[design_id]
                        record = d.record(values)
                        rows[model][design_id] = {
                            "score": record.score,
                            "lines": dict(record.lines),
                            "node_auc_wl": _auc(d.y_wl, values) if d.is_trojan else None,
                            "node_auc_diff": _auc(d.y_diff, values) if d.is_trojan else None,
                        }
                doc["folds"][key] = rows
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(_dump(doc), encoding="utf-8", newline="\n")
                print(f"done: {key}", flush=True)
    doc["designs"] = {
        d.id: {
            "family": d.family, "base": d.base, "is_trojan": d.is_trojan, "nodes": len(d.x),
            "positives_wl": int(d.y_wl.sum()), "positives_diff": int(d.y_diff.sum()),
            "trojan_lines": int(d.y_line.sum()),
        }
        for d in designs
    }  # fmt: skip
    path.write_text(_dump(doc), encoding="utf-8", newline="\n")
    return path


def _dump(doc: Mapping[str, Any]) -> str:
    def rounded(value: Any) -> Any:
        if isinstance(value, float):
            return float(f"{value:.6g}")
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        return value

    return json.dumps(rounded(dict(doc)), indent=None, separators=(",", ":")) + "\n"


def _in_group(family: str, group: str) -> bool:
    return group == "all" or (family == "AES") == (group == "aes")


def _mean_std(per_seed: Sequence[float]) -> str:
    std = np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0.0
    return f"{np.mean(per_seed):.3f} ± {std:.3f}"


def _node_auc(doc: Mapping[str, Any], train: str, test: str, model: str, group: str) -> str:
    """Macro over designs, then mean ± std over seeds."""
    by_seed: dict[int, list[float]] = {}
    for key, rows in doc["folds"].items():
        labels, _, seed = key.split("/")
        if labels != train:
            continue
        for design_id, row in rows[model].items():
            value = row[f"node_auc_{test}"]
            if value is not None and _in_group(doc["designs"][design_id]["family"], group):
                by_seed.setdefault(int(seed), []).append(value)
    if not by_seed:
        return "not measured yet"
    return _mean_std([float(np.mean(v)) for v in by_seed.values()])


def _runs(doc: Mapping[str, Any], train: str, model: str, group: str) -> dict[int, Run]:
    """One run per seed: the held-out designs of all folds.

    Scores of different folds come from different models. Design AUROC is therefore computed
    per family and averaged (see :func:`_design_auroc`); line metrics are per design anyway.
    """
    records: dict[int, list[DesignRecord]] = {}
    for key, rows in doc["folds"].items():
        labels, family, seed = key.split("/")
        if labels != train or not _in_group(family, group):
            continue
        for design_id, row in rows[model].items():
            info = doc["designs"][design_id]
            records.setdefault(int(seed), []).append(
                DesignRecord(
                    design_id, info["base"], info["is_trojan"], row["score"], row["lines"], family
                )
            )
    return {seed: Run(r) for seed, r in records.items()}


def _line_cell(runs: Mapping[int, Run], metric: str) -> str:
    if not runs:
        return "not measured yet"
    values = [run_metrics(run)[metric] for run in runs.values()]
    low, high = _by_design_ci(list(runs.values()), metric)
    return f"{_mean_std(values)} [{low:.3f}, {high:.3f}]"


def _by_design_ci(runs: Sequence[Run], metric: str) -> tuple[float, float]:
    """Interval over designs: there are only 4 host circuits, too few to resample hosts."""
    single = [
        Run([DesignRecord(r.design, r.design, r.is_trojan, r.score, r.lines) for r in run.records])
        for run in runs
    ]
    return bootstrap_ci(single)[metric]


def _design_auroc(runs: Mapping[int, Run]) -> str:
    per_seed = []
    for run in runs.values():
        values = []
        for family in sorted({r.group for r in run.records}):
            part = Run([r for r in run.records if r.group == family])
            values.append(run_metrics(part)["design_auroc"])
        if np.isfinite(values).any():
            per_seed.append(float(np.nanmean(values)))
    return _mean_std(per_seed) if per_seed else "–"


def write_relabeled_report(paths: Mapping[str, str | Path], out: str | Path) -> Path:
    """Write the Markdown report.

    Args:
        paths: title of a graph setting -> its ``results.json``; the first is the primary one.
        out: the report file.
    """
    from argus.exp.report import markdown_table

    text = [
        "# E1: Phase 1 models with Phase 1 labels and with exact labels",
        "",
        "Generated by `argus exp relabel --report-only`; do not edit. Leave one Trust-Hub "
        "family out; protocol and models as in Phase 1, five seeds. Mean ± standard deviation "
        "over seeds; brackets: 95% bootstrap interval over designs. Node ROC-AUC and line "
        "metrics are averaged over designs, not pooled. Line metrics always use the exact "
        "lines. Design AUROC separates infected from clean designs within a family and is "
        "averaged over families; most families have one or two clean designs, so it is coarse.",
    ]
    for title, path in paths.items():
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        infected = [d for d in doc["designs"].values() if d["is_trojan"]]
        text += ["", f"## {title}", "", f"{len(infected)} infected and "
                 f"{len(doc['designs']) - len(infected)} clean designs.", ""]  # fmt: skip
        rows = []
        for family in sorted({d["family"] for d in infected}):
            own = [d for d in infected if d["family"] == family]
            shares = [
                f"{100 * np.mean([d[f'positives_{k}'] / d['nodes'] for d in own]):.2f}%"
                for k in LABELS
            ]
            rows.append(
                [family, str(len(own)), f"{np.mean([d['nodes'] for d in own]):.0f}", *shares]
            )
        text += [markdown_table(
            ["Family", "Infected designs", "Mean nodes", "Positive nodes, WL",
             "Positive nodes, exact"], rows)]  # fmt: skip
        for group, group_title in GROUPS.items():
            rows = [
                [
                    f"{model} {description}",
                    _node_auc(doc, "wl", "wl", model, group),
                    _node_auc(doc, "wl", "diff", model, group),
                    _node_auc(doc, "diff", "diff", model, group),
                ]
                for model, description in MODELS.items()
            ]
            header = ["Model", "WL / WL (as Phase 1)", "WL / exact", "exact / exact"]
            text += ["", f"### {group_title}", "", "Node ROC-AUC (training / test labels)", ""]
            text += [markdown_table(header, rows)]
            rows = []
            for model, description in MODELS.items():
                for labels in LABELS:
                    runs = _runs(doc, labels, model, group)
                    rows.append(
                        [
                            f"{model} {description}",
                            _LABEL_NAMES[labels],
                            _design_auroc(runs),
                            _line_cell(runs, "line_top1pct_recall"),
                            _line_cell(runs, "line_top5pct_recall"),
                        ]
                    )
            text += ["", markdown_table(
                ["Model", "Training labels", "Design AUROC", "Top-1% line recall",
                 "Top-5% line recall"], rows)]  # fmt: skip
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return path
