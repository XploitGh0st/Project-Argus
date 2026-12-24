"""Build the result tables from the committed run files (``argus exp report``).

Nothing here is typed by hand: every number is computed from ``results/v2/runs``. A cell shows
the mean over seeds (and folds, for S2 and S3), the standard deviation over seeds and the 95%
bootstrap interval over base designs. A run that is missing leaves "not measured yet".
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from argus.exp.claims import controls, verdicts
from argus.exp.figures import write_figures
from argus.exp.metrics import DesignRecord, Run, bootstrap_ci, run_metrics
from argus.exp.registry import DESCRIPTIONS, TEXT_VARIANTS, VARIANTS

__all__ = ["METRICS", "TESTS", "Cell", "Results", "markdown_table", "write_report"]

#: Metric key -> (column title, higher is better).
METRICS: dict[str, tuple[str, bool]] = {
    "design_auroc": ("AUROC", True),
    "design_pr_auc": ("PR-AUC", True),
    "design_accuracy": ("Accuracy", True),
    "design_balanced_accuracy": ("Balanced acc.", True),
    "design_precision": ("Precision", True),
    "design_recall": ("Recall", True),
    "design_f1": ("F1", True),
    "design_fpr": ("FPR", False),
    "design_fpr_at_90_recall": ("FPR@90R", False),
    "line_auroc": ("Line AUROC", True),
    "line_pr_auc": ("Line PR-AUC", True),
    "line_top1pct_recall": ("Top-1% recall", True),
    "line_top5pct_recall": ("Top-5% recall", True),
    "line_top5pct_recall_on_nodes": ("Top-5% recall, lines with a node", True),
    "line_hit_at_1": ("Hit@1", True),
    "line_hit_at_5": ("Hit@5", True),
    "line_hit_at_10": ("Hit@10", True),
    "line_mrr": ("MRR", True),
}

DESIGN_COLUMNS = (
    "design_auroc", "design_pr_auc", "design_accuracy", "design_balanced_accuracy",
    "design_f1", "design_fpr", "design_fpr_at_90_recall",
)  # fmt: skip
LINE_COLUMNS = (
    "line_auroc", "line_pr_auc", "line_top1pct_recall", "line_top5pct_recall",
    "line_top5pct_recall_on_nodes", "line_hit_at_1", "line_hit_at_5", "line_hit_at_10",
)  # fmt: skip

#: Test sets: name -> (split directory, datasets kept from the test records, title).
TESTS: dict[str, tuple[str, tuple[str, ...] | None, str]] = {
    "S1": ("S1", None, "S1 random split by base design"),
    "S2": ("S2", None, "S2 held-out Trojan type"),
    "S3": ("S3", None, "S3 held-out generator"),
    "S4-trusthub": ("S4", ("trusthub",), "S4 Trust-Hub (external)"),
    "S4-ghost": ("S4", ("ghost",), "S4 GHOST (external)"),
    "S4": ("S4", ("trusthub", "ghost", "clean_ip"), "S4 all external designs, with clean IP"),
    "S4-trusthub-canonical": (
        "S4",
        ("trusthub-canonical",),
        "S4 Trust-Hub, renamed and reformatted like the training set",
    ),
    "S4-ghost-canonical": (
        "S4",
        ("ghost-canonical",),
        "S4 GHOST, renamed and reformatted like the training set",
    ),
    "S5": ("S4", ("clean_ip",), "S5 clean real IP"),
}


#: What the pre-registration asks for: the folds of each split and the seeds.
N_FOLDS = {"S1": 1, "S2": 4, "S3": 2, "S4": 1}
SEEDS = (0, 1, 2, 3, 4)


# The upper limit ranks all Trojan lines first, also those without a graph node. A model that ranks
# only nodes can therefore score higher in this column, so the row is no limit there.
NOT_A_LIMIT = ("line_top5pct_recall_on_nodes",)


def _competes(model: str) -> bool:
    """Whether a row is a detector, not a reference for the lower or upper limit."""
    return model not in ("random", "best-possible") and "shuffled" not in model


@dataclass(frozen=True)
class Cell:
    """One metric of one model on one test set."""

    mean: float
    std: float
    low: float
    high: float
    n_runs: int

    def text(self) -> str:
        """``mean ± std [low, high]``."""
        if not np.isfinite(self.mean):
            return "–"
        return f"{self.mean:.3f} ± {self.std:.3f} [{self.low:.3f}, {self.high:.3f}]"


class Results:
    """All run files below a directory, with cached summaries."""

    def __init__(self, root: str | Path, n_resamples: int = 2000) -> None:
        from argus.exp.run import load_run

        self.n_resamples = n_resamples
        self.runs: dict[tuple[str, str], list[tuple[dict[str, Any], Run]]] = {}
        for path in sorted(Path(root).glob("*/*/*/seed*.json.gz")):
            doc, run = load_run(path)
            self.runs.setdefault((doc["split"], doc["model"]), []).append((doc, run))
        self._check_same_data()
        self._cells: dict[tuple[str, str], dict[str, Cell]] = {}

    def _check_same_data(self) -> None:
        """All models of a split, fold and seed must have seen the same designs and labels."""
        seen: dict[tuple[str, str, int], tuple[str, str]] = {}
        for (split, model), runs in self.runs.items():
            for doc, _ in runs:
                key = (split, doc["fold"], doc["seed"])
                first, data = seen.setdefault(key, (model, doc["data_key"]))
                if data != doc["data_key"]:
                    raise ValueError(
                        f"{split}/{doc['fold']} seed {doc['seed']}: {model} and {first} were run "
                        "on different data; run `argus exp run` again for both"
                    )

    def models(self, split: str) -> list[str]:
        """Models with at least one run on a split, in registry order."""
        order = list(DESCRIPTIONS)
        found = {model for s, model in self.runs if s == split}
        return sorted(found, key=lambda m: (order.index(m.split("/")[0]), m))

    def selected(
        self, test: str, model: str, keep: Callable[[DesignRecord], bool] | None = None
    ) -> list[tuple[dict[str, Any], Run]]:
        """Runs of a model with only the records of one test set."""
        split, groups, _ = TESTS[test]
        out = []
        for doc, run in self.runs.get((split, model), []):
            records = [
                r
                for r in run.records
                if (groups is None or r.group in groups) and (keep is None or keep(r))
            ]
            if records:
                out.append((doc, Run(records, run.threshold)))
        return out

    def complete(self, test: str, model: str) -> bool:
        """Whether a model has all registered seeds and folds of a test set."""
        found = {(d["fold"], d["seed"]) for d, _ in self.selected(test, model)}
        folds = {fold for fold, _ in found}
        return len(folds) == N_FOLDS[TESTS[test][0]] and found == {
            (f, s) for f in folds for s in SEEDS
        }

    def cells(self, test: str, model: str) -> dict[str, Cell]:
        """Every metric of a model on a test set; empty if it was not run."""
        key = (test, model)
        if key not in self._cells:
            self._cells[key] = summarize_runs(self.selected(test, model), self.n_resamples)
        return self._cells[key]


def summarize_runs(
    runs: Sequence[tuple[Mapping[str, Any], Run]], n_resamples: int = 2000
) -> dict[str, Cell]:
    """Mean over runs, standard deviation over seeds (folds averaged first), bootstrap CI."""
    if not runs:
        return {}
    values = [(doc["seed"], run_metrics(run)) for doc, run in runs]
    intervals = bootstrap_ci([run for _, run in runs], n_resamples)
    out = {}
    for name in METRICS:
        by_seed: dict[int, list[float]] = {}
        for seed, metrics in values:
            if np.isfinite(metrics.get(name, np.nan)):
                by_seed.setdefault(seed, []).append(metrics[name])
        if not by_seed:
            continue
        means = [float(np.mean(v)) for v in by_seed.values()]
        low, high = intervals.get(name, (np.nan, np.nan))
        std = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
        out[name] = Cell(float(np.mean(means)), std, low, high, len(runs))
    return out


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A GitHub Markdown table; the first column is left-aligned."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join([" --- "] + [" ---: "] * (len(header) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _title(model: str) -> str:
    base, *variants = model.split("/")
    text = DESCRIPTIONS[base].description
    return f"{text}, {', '.join(variants)}" if variants else text


def _metric_rows(
    results: Results, test: str, models: Sequence[str], columns: Sequence[str]
) -> list[list[str]]:
    cells = {m: results.cells(test, m) for m in models}
    best: dict[str, float] = {}
    for column in columns:
        # Controls and the chance level are not competitors.
        values = [c[column].mean for m, c in cells.items() if column in c and _competes(m)]
        if values:
            best[column] = max(values) if METRICS[column][1] else min(values)
    rows = []
    for model in models:
        row = [_title(model)]
        for column in columns:
            cell = cells[model].get(column)
            if cell is None or (model == "best-possible" and column in NOT_A_LIMIT):
                row.append("–" if cells[model] else "not measured yet")
                continue
            text = cell.text()
            competes = _competes(model)
            if competes and abs(cell.mean - best[column]) < 5e-4:
                mean, rest = text.split(" ", 1)
                text = f"**{mean}** {rest}"
            row.append(text)
        rows.append(row)
    return rows


def _counts(results: Results, test: str, model: str) -> str:
    runs = results.selected(test, model)
    if not runs:
        return "not measured yet"
    trojan = {r.design for _, run in runs for r in run.records if r.is_trojan}
    clean = {r.design for _, run in runs for r in run.records if not r.is_trojan}
    bases = {r.base for _, run in runs for r in run.records}
    return (
        f"{len(trojan)} Trojan and {len(clean)} clean designs from {len(bases)} base designs, "
        f"{len(runs)} trained models per row."
    )


def paired_difference(
    results: Results, test: str, model: str, reference: str, metric: str, n_resamples: int = 2000
) -> tuple[float, float, float] | None:
    """Mean difference of a metric between two models on the same runs, with a 95% interval.

    Both models see the same resampled base designs, so the interval is about the difference
    itself. ``None`` if the two do not have the same runs.
    """
    from argus.exp.metrics import bootstrap_samples

    a = {(d["fold"], d["seed"]): run for d, run in results.selected(test, model)}
    b = {(d["fold"], d["seed"]): run for d, run in results.selected(test, reference)}
    keys = sorted(set(a) & set(b))
    if not keys or set(a) != set(b):
        return None
    left = bootstrap_samples([a[k] for k in keys], n_resamples).get(metric)
    right = bootstrap_samples([b[k] for k in keys], n_resamples).get(metric)
    if left is None or right is None:
        return None
    point = float(np.nanmean([run_metrics(a[k])[metric] - run_metrics(b[k])[metric] for k in keys]))
    low, high = np.nanquantile(left - right, [0.025, 0.975])
    return point, float(low), float(high)


def _difference_rows(
    results: Results,
    tests: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    metric: str,
) -> list[list[str]]:
    rows = []
    for model, reference in pairs:
        row = [f"{_title(model)} − {_title(reference)}"]
        for test in tests:
            found = paired_difference(results, test, model, reference, metric, results.n_resamples)
            row.append(
                "not measured yet"
                if found is None
                else f"{found[0]:+.3f} [{found[1]:+.3f}, {found[2]:+.3f}]"
            )
        rows.append(row)
    return rows


def _fold_rows(
    results: Results, split: str, models: Sequence[str], metric: str
) -> tuple[list[str], list[list[str]]]:
    """One column per fold (Trojan type or generator), mean ± standard deviation over seeds."""
    values: dict[str, dict[str, list[float]]] = {}
    folds: set[str] = set()
    for model in models:
        for doc, run in results.runs.get((split, model), []):
            folds.add(doc["fold"])
            values.setdefault(model, {}).setdefault(doc["fold"], []).append(
                run_metrics(run).get(metric, float("nan"))
            )
    order = sorted(folds)
    rows = []
    for model in values:
        row = [_title(model)]
        for fold in order:
            found = values[model].get(fold)
            spread = float(np.std(found, ddof=1)) if found and len(found) > 1 else 0.0
            row.append(f"{np.mean(found):.3f} ± {spread:.3f}" if found else "not measured yet")
        rows.append(row)
    return order, rows


def _formal_rows(formal: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for dataset, own in formal.items():
        for k, c in own["k"].items():
            survival = c["true_alert_survival"]
            rows.append([
                dataset, str(own["designs"]), k,
                f"{c['false_alerts_per_design']:.2f}", f"{c['false_alerts_per_design_after']:.2f}",
                f"{c['true_alerts_kept']} of {c['true_alerts']}",
                "–" if survival is None else f"{survival:.1%}",
                f"{own['median_seconds_per_design']:.1f}",
            ])  # fmt: skip
    return rows


#: The one-page matrix: a few metrics of every model on every test set.
HEADLINE = (
    ("S1", "design_auroc"), ("S1", "design_accuracy"), ("S1", "line_top5pct_recall"),
    ("S2", "design_auroc"), ("S2", "line_top5pct_recall"),
    ("S3", "design_auroc"), ("S3", "line_top5pct_recall"),
    ("S4-trusthub", "design_auroc"), ("S4-trusthub", "line_top5pct_recall"),
    ("S4-ghost", "design_auroc"), ("S4-ghost", "line_top5pct_recall"),
    ("S5", "design_fpr"),
)  # fmt: skip


def _headline_rows(results: Results, models: Sequence[str]) -> list[list[str]]:
    rows = []
    for model in models:
        row = [_title(model)]
        for test, metric in HEADLINE:
            cell = results.cells(test, model).get(metric)
            row.append("not measured yet" if cell is None else f"{cell.mean:.3f} ± {cell.std:.3f}")
        rows.append(row)
    return rows


def _untrained_note(path: Path) -> list[str]:
    """How far from chance untrained networks are (``scripts/eval/untrained_control.py``)."""
    if not path.is_file():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    cell = {k: f"{doc['mean'][k]:.3f} ± {doc['std'][k]:.3f}" for k in doc["mean"]}
    return [
        f"For comparison, {len(doc['networks'])} networks with random weights that never saw a "
        f"label reach on S4 Trust-Hub a line AUROC of {cell['untrained_line_auroc']} and a design "
        f"AUROC of {cell['untrained_design_auroc']}; the random ranking has "
        f"{cell['random_line_auroc']} and {cell['random_design_auroc']} there. A control that is "
        "this far from the random ranking does not show a leak on that test set (amendment 15 of "
        "the pre-registration).",
        "",
    ]


MAIN_MODELS = (
    "random", "const-compare", "rarity", "llm-prompt", "hgb-62", "rgcn-62", "hgb-v2",
    "text-hgb", "text-net", "graph-rgcn", "fusion-hgb", "fusion-rgcn", "fusion-hgt",
    "best-possible",
)  # fmt: skip


def write_report(
    runs: str | Path, out: str | Path, n_resamples: int = 2000, best: str = "fusion-rgcn"
) -> dict[str, Path]:
    """Write ``REPORT.md``, ``matrix.csv``, ``matrix.json`` and ``figures/*.svg`` to ``out``.

    The table of the formal stage comes from ``<out>/formal_alerts.json`` (``argus exp formal``).

    Args:
        runs: directory with the run files.
        out: output directory.
        n_resamples: bootstrap resamples.
        best: the model named as Argus in E3, E4, E6 and E7 (fixed in the pre-registration).
    """
    results = Results(runs, n_resamples)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = [
        "# Argus v2 results",
        "",
        "Generated by `argus exp report`; do not edit. Cells: mean ± standard deviation over "
        "seeds [95% bootstrap interval over base designs]. Bold: best mean in the column "
        "(chance level and shuffled-label controls excluded). Definitions: "
        "`src/argus/exp/metrics.py`.",
        "",
    ]

    def table(title: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        text.extend([title, "", markdown_table(header, rows), ""])

    formal_path = out / "formal_alerts.json"
    formal = None
    if formal_path.is_file():
        formal = json.loads(formal_path.read_text(encoding="utf-8")).get("summary")
    tested = {m for _, m in results.runs}
    table(
        "## Summary",
        ["Model", *(f"{t} {METRICS[m][0]}" for t, m in HEADLINE)],
        _headline_rows(results, [m for m in MAIN_MODELS if m in tested]),
    )
    text += [
        "S5 has clean designs only: its false-positive rate is the share flagged at the threshold "
        "chosen on validation designs. Top-5% recall is the primary metric.",
        "",
    ]
    table(
        "## Pre-registered hypotheses",
        ["ID", "Claim", "Measured (Top-5% recall unless stated)", "Verdict"],
        verdicts(results, best, formal),
    )
    table(
        "## Controls: models trained on shuffled labels",
        ["Model", "Test set", "Line AUROC minus random", "Design AUROC minus random", "Result"],
        controls(results, (f"{best}/shuffled", "hgb-62/shuffled")),
    )
    text += _untrained_note(out / "untrained_control.json")
    for test, (split, _, title) in TESTS.items():
        text += [f"## {title}", "", _counts(results, test, best), ""]
        models = [m for m in MAIN_MODELS if (split, m) in results.runs]
        if not models:
            continue
        models += [m for m in results.models(split) if m.endswith("/shuffled")]
        # S5 has no Trojan designs, so only the false-positive rate is defined.
        levels: dict[str, tuple[str, ...]] = {
            "Design level": ("design_fpr",) if test == "S5" else DESIGN_COLUMNS
        }
        if test != "S5":
            levels["Line level"] = LINE_COLUMNS
        for level, columns in levels.items():
            table(
                level,
                ["Model", *(METRICS[c][0] for c in columns)],
                _metric_rows(results, test, models, columns),
            )
        if split in ("S2", "S3") and test == split:
            order, rows = _fold_rows(results, split, models, "line_top5pct_recall")
            table("Top-5% recall per fold", ["Model", *order], rows)
    tests = [t for t in TESTS if t not in ("S5", "S4") and not t.endswith("-canonical")]
    text += ["## E2: does fusion beat text only and graph only?", ""]
    pairs = [(best, m) for m in ("text-net", "graph-rgcn", "text-hgb", "hgb-62")]
    for metric in ("line_top5pct_recall", "design_auroc"):
        table(
            f"Difference in {METRICS[metric][0]} (paired bootstrap)",
            ["Comparison", *tests],
            _difference_rows(results, tests, pairs, metric),
        )
    text += ["## E3, E4 and ablations: what each input adds to the full model", ""]
    table(
        "Difference in Top-5% recall (paired bootstrap)",
        ["Comparison", *tests],
        _difference_rows(
            results, tests, [(best, f"{best}/{v}") for v in VARIANTS], "line_top5pct_recall"
        ),
    )
    for metric in ("line_top5pct_recall", "design_auroc"):
        table(
            f"Hashed tokens against a code language model as line embeddings, {METRICS[metric][0]}",
            ["Comparison", *tests],
            _difference_rows(
                results,
                tests,
                [(m, f"{m}/{v}") for v in TEXT_VARIANTS for m in ("text-hgb", best)],
                metric,
            ),
        )
    text += ["## E5: effect of the formal stage on the alerts", ""]
    if formal is None:
        text += ["not measured yet", ""]
    else:
        table(
            "An alert is dropped if its conditions are proved unreachable.",
            [
                "Test set", "Designs", "Top k", "False alerts per design", "after the checks",
                "True alerts kept", "Share kept", "Median s per design",
            ],
            _formal_rows(formal),
        )  # fmt: skip
    text += ["## E8: cost", "", _cost_table(results), ""]

    cells = [
        {
            "test": test, "model": model, "metric": metric, "mean": cell.mean, "std": cell.std,
            "ci_low": cell.low, "ci_high": cell.high, "n_runs": cell.n_runs,
        }
        for test, (split, _, _) in TESTS.items()
        for model in results.models(split)
        for metric, cell in results.cells(test, model).items()
    ]  # fmt: skip
    paths = {name: out / name for name in ("REPORT.md", "matrix.csv", "matrix.json")}
    paths["REPORT.md"].write_text("\n".join(text), encoding="utf-8", newline="\n")
    with paths["matrix.csv"].open("w", encoding="utf-8", newline="") as f:
        if cells:
            writer = csv.DictWriter(f, list(cells[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(
                {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
                for row in cells
            )
    paths["matrix.json"].write_text(
        json.dumps(cells, indent=1, default=float) + "\n", encoding="utf-8", newline="\n"
    )
    for path in write_figures(results, out / "figures", best, MAIN_MODELS):
        paths[path.name] = path
    return paths


def _cost_table(results: Results) -> str:
    rows = []
    for model in results.models("S1"):
        docs = [doc for doc, _ in results.runs[("S1", model)]]
        rows.append(
            [
                _title(model),
                f"{np.mean([d['fit_seconds'] for d in docs]):.1f}",
                f"{1000 * np.mean([d['predict_seconds_per_design'] for d in docs]):.1f}",
                docs[0]["environment"].get("device", "cpu"),
            ]
        )
    if not rows:
        return "not measured yet"
    return markdown_table(
        ["Model (S1)", "Training (s)", "Prediction (ms per design)", "GPU of the machine"], rows
    )
