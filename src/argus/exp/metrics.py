"""Design-level and line-level metrics with bootstrap confidence intervals.

Definitions:

* **Design score**: mean of the ``k`` largest line scores of a design.
* **Top-p% line recall**: share of a design's Trojan lines among its highest ``p`` percent of
  ranked lines (at least one line); averaged over designs with a Trojan.
* **Top-5% recall, lines with a node**: the same over the Trojan lines that carry a graph node.
  Models that score only nodes cannot find the others, so this compares them on equal terms.
* **Hit@n**: share of Trojan designs with at least one Trojan line among the top ``n`` lines.
* **FPR at 90% recall**: smallest false-positive rate over design thresholds that find at
  least 90% of the Trojan designs.

Ties are broken pessimistically: a Trojan line that shares its score with clean lines counts
as ranked after them, so a constant score cannot look good.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = [
    "METRIC_VERSION",
    "DesignRecord",
    "DesignResult",
    "Run",
    "best_f1_threshold",
    "bootstrap_ci",
    "bootstrap_samples",
    "design_score",
    "run_metrics",
    "summarize",
    "trojan_ranks",
]


#: Bump when a metric changes; finished runs are then repeated.
METRIC_VERSION = 2


@dataclass(frozen=True)
class DesignResult:
    """Scores of one test design (ranked lines only)."""

    design: str
    base: str
    is_trojan: bool
    scores: np.ndarray
    labels: np.ndarray
    group: str = ""
    has_node: np.ndarray | None = None

    @property
    def n_trojan_lines(self) -> int:
        """Number of Trojan lines among the ranked lines."""
        return int(self.labels.sum())


def design_score(scores: np.ndarray, k: int = 5) -> float:
    """Mean of the ``k`` largest line scores (fewer if the design is shorter)."""
    if len(scores) == 0:
        return 0.0
    k = min(k, len(scores))
    return float(np.mean(np.partition(scores, len(scores) - k)[-k:]))


def trojan_ranks(result: DesignResult) -> np.ndarray:
    """1-based ranks of the Trojan lines, ties broken against them, ascending."""
    order = np.lexsort((result.labels, -result.scores))
    return np.flatnonzero(result.labels[order] == 1) + 1


def _recall_on_nodes(result: DesignResult, budget: int) -> float:
    """Recall within ``budget`` lines over the Trojan lines with a graph node; NaN without any."""
    if result.has_node is None:
        return float("nan")
    order = np.lexsort((result.labels, -result.scores))
    wanted = (result.labels[order] == 1) & result.has_node[order]
    return float(wanted[:budget].sum() / wanted.sum()) if wanted.any() else float("nan")


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the largest F1 on validation data (midpoints between scores)."""
    values = np.unique(scores)
    if len(values) == 1:
        return float(values[0])
    candidates = np.concatenate([[values[0]], (values[1:] + values[:-1]) / 2])
    best, best_f1 = float(candidates[0]), -1.0
    for t in candidates:
        predicted = scores >= t
        tp = float(np.sum(predicted & (labels == 1)))
        f1 = 2 * tp / max(1.0, float(predicted.sum() + (labels == 1).sum()))
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def _line_row(result: DesignResult) -> dict[str, float]:
    """Localization metrics of one design; empty if it has no Trojan lines."""
    n, positives = len(result.scores), result.n_trojan_lines
    if positives == 0 or positives == n:
        return {}
    ranks = trojan_ranks(result)
    row = {
        "line_auroc": float(roc_auc_score(result.labels, result.scores)),
        "line_pr_auc": float(average_precision_score(result.labels, result.scores)),
        "line_mrr": 1.0 / float(ranks[0]),
    }
    for percent in (1, 5):
        budget = max(1, int(np.ceil(n * percent / 100)))
        row[f"line_top{percent}pct_recall"] = float(np.mean(ranks <= budget))
        if percent == 5:
            row["line_top5pct_recall_on_nodes"] = _recall_on_nodes(result, budget)
    for top in (1, 5, 10):
        row[f"line_hit_at_{top}"] = float(ranks[0] <= top)
    # Recall when the budget is exactly the number of Trojan lines.
    row["line_r_precision"] = float(np.mean(ranks <= positives))
    return row


@dataclass(frozen=True)
class DesignRecord:
    """All that the metrics need to know about one tested design; small enough to commit."""

    design: str
    base: str
    is_trojan: bool
    score: float
    lines: Mapping[str, float] = field(default_factory=dict)
    group: str = ""

    @classmethod
    def of(cls, result: DesignResult, k: int = 5) -> DesignRecord:
        """Reduce line scores to the design score and the per-design line metrics."""
        return cls(
            result.design,
            result.base,
            result.is_trojan,
            design_score(result.scores, k),
            _line_row(result),
            result.group,
        )


@dataclass(frozen=True)
class Run:
    """Test records of one trained model and its design threshold from validation data."""

    records: Sequence[DesignRecord]
    threshold: float | None = None


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


class _Table:
    """Per-design values of a run, so that a weighted (resampled) metric is a matrix product.

    ``evaluate(weights)`` takes ``[resamples, designs]`` counts and returns one value per
    resample; a single row of ones gives the plain metric.
    """

    def __init__(self, run: Run) -> None:
        self.labels = np.array([r.is_trojan for r in run.records], dtype=float)
        self.scores = np.array([r.score for r in run.records])
        self.threshold = run.threshold
        rows = [r.lines for r in run.records]
        names = next((list(row) for row in rows if row), [])
        self.line_names = names
        values = np.array([[row.get(n, np.nan) for n in names] for row in rows])
        self.line_known = np.isfinite(values).astype(float)
        self.line_values = np.nan_to_num(values)
        self.order = np.argsort(-self.scores, kind="stable")
        ordered = self.scores[self.order]
        # First index of every run of equal scores, highest scores first.
        self.levels = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])

    def evaluate(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        w = weights[:, self.order]
        y = self.labels[self.order]
        positive = np.add.reduceat(w * y, self.levels, axis=1)
        negative = np.add.reduceat(w * (1 - y), self.levels, axis=1)
        tp, fp = np.cumsum(positive, axis=1), np.cumsum(negative, axis=1)
        n_pos, n_neg = tp[:, -1], fp[:, -1]
        wins = (negative * (tp - positive / 2)).sum(axis=1)
        precision = _divide(tp, tp + fp)
        ap = np.nansum(np.nan_to_num(precision) * positive, axis=1)
        enough = np.argmax(tp >= 0.9 * n_pos[:, None] - 1e-9, axis=1)
        fp_there = np.take_along_axis(fp, enough[:, None], axis=1)[:, 0]
        both = n_pos * n_neg
        out = {
            "design_auroc": _divide(wins, both),
            "design_pr_auc": _divide(ap, n_pos),
            "design_fpr_at_90_recall": np.where(both > 0, _divide(fp_there, n_neg), np.nan),
        }
        if self.threshold is not None:
            flagged = (self.scores >= self.threshold).astype(float)
            tp1 = weights @ (flagged * self.labels)
            fp1 = weights @ (flagged * (1 - self.labels))
            recall, fpr = _divide(tp1, n_pos), _divide(fp1, n_neg)
            out.update(
                design_accuracy=_divide(tp1 + n_neg - fp1, n_pos + n_neg),
                design_balanced_accuracy=(recall + 1 - fpr) / 2,
                design_precision=np.where(
                    n_pos > 0, np.nan_to_num(_divide(tp1, tp1 + fp1)), np.nan
                ),
                design_recall=recall,
                design_f1=np.where(n_pos > 0, _divide(2 * tp1, tp1 + fp1 + n_pos), np.nan),
                design_fpr=fpr,
            )
        if self.line_names:
            means = _divide(weights @ self.line_values, weights @ self.line_known)
            out.update({name: means[:, i] for i, name in enumerate(self.line_names)})
        return out


def run_metrics(run: Run) -> dict[str, float]:
    """All design-level and line-level metrics of one run."""
    values = _Table(run).evaluate(np.ones((1, len(run.records))))
    return {name: float(v[0]) for name, v in values.items()}


def summarize(
    results: Sequence[DesignResult], k: int = 5, threshold: float | None = None
) -> dict[str, float]:
    """All design-level and line-level metrics of a test set."""
    return run_metrics(Run([DesignRecord.of(r, k) for r in results], threshold))


def bootstrap_samples(
    runs: Sequence[Run], n_resamples: int = 2000, seed: int = 0
) -> dict[str, np.ndarray]:
    """Bootstrap distribution of every metric, averaged over runs.

    Base designs are resampled, not single designs: all versions of a base are nearly the same
    circuit, and one base can be a test design in several runs (seeds). Each resample draws the
    bases once and applies the draw to every run. Two models with the same test designs get the
    same draws, so their distributions can be subtracted.
    """
    bases = sorted({r.base for run in runs for r in run.records})
    position = {base: i for i, base in enumerate(bases)}
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(bases), np.full(len(bases), 1 / len(bases)), size=n_resamples)
    values: dict[str, list[np.ndarray]] = {}
    for run in runs:
        columns = [position[r.base] for r in run.records]
        for name, value in _Table(run).evaluate(counts[:, columns].astype(float)).items():
            values.setdefault(name, []).append(value)
    out = {}
    for name, per_run in values.items():
        stacked = np.stack(per_run)
        known = np.isfinite(stacked)
        out[name] = _divide(np.where(known, stacked, 0).sum(axis=0), known.sum(axis=0))
    return out


def bootstrap_ci(
    runs: Sequence[Run], n_resamples: int = 2000, level: float = 0.95, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Percentile intervals of :func:`bootstrap_samples`."""
    tail = (1 - level) / 2
    out = {}
    for name, sample in bootstrap_samples(runs, n_resamples, seed).items():
        known = sample[np.isfinite(sample)]
        if len(known):
            out[name] = (float(np.quantile(known, tail)), float(np.quantile(known, 1 - tail)))
    return out
