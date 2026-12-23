"""Figures of the evaluation as SVG files (needs matplotlib, the ``[report]`` extra).

Dot plots with 95% bootstrap intervals. Argus is blue, everything else gray; all values are also in
the tables of the report.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from argus.exp.report import Results

__all__ = ["write_figures"]

_ARGUS, _OTHER, _TEXT, _MUTED, _GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e3e3e3"
_SHORT = {
    "random": "Random ranking",
    "rarity": "Rarity ranking",
    "const-compare": "Constant rule",
    "llm-prompt": "Prompted LLM",
    "hgb-62": "Phase 1 HGB",
    "rgcn-62": "Phase 1 R-GCN",
    "hgb-v2": "HGB, graph v2",
    "text-hgb": "Text only, HGB",
    "text-net": "Text only, network",
    "graph-rgcn": "Graph only, R-GCN",
    "graph-hgt": "Graph only, HGT",
    "fusion-hgb": "Fusion HGB",
    "fusion-rgcn": "Argus (fusion R-GCN)",
    "fusion-hgt": "Fusion HGT",
    "best-possible": "Best possible",
}
_VARIANTS = {
    "no-cdep": "without control dependence",
    "cdep-v1": "with Phase 1 control rule",
    "no-rarity": "without rarity",
    "no-struct": "without structural features",
    "untyped": "with untyped edges",
    "no-messages": "without message passing",
    "verilog-coder": "with language model embeddings",
}


def _panels(count: int, rows: int, width: float) -> tuple[Any, Any]:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, 1.1 + 0.27 * rows))
    axes = figure.subplots(1, count, sharey=True, squeeze=False)[0]
    return figure, axes


def _style(axis: Any, title: str) -> None:
    axis.set_title(title, fontsize=9, color=_TEXT, loc="left")
    axis.tick_params(length=0, labelsize=8, colors=_MUTED)
    axis.grid(axis="x", color=_GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _points(axis: Any, rows: Sequence[tuple[float, float, float] | None], highlight: int) -> None:
    for y, row in enumerate(rows):
        if row is None:
            continue
        mean, low, high = row
        color = _ARGUS if y == highlight else _OTHER
        axis.plot([low, high], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
        axis.plot(mean, y, "o", color=color, markersize=6.5, markeredgecolor="white")


def _save(figure: Any, path: Path) -> Path:
    import matplotlib

    # A fixed salt and no date keep the bytes of an unchanged figure identical.
    with matplotlib.rc_context({"svg.hashsalt": "argus", "svg.fonttype": "none"}):
        figure.savefig(path, format="svg", metadata={"Date": None}, bbox_inches="tight")
    return path


def write_figures(
    results: Results, out: str | Path, best: str, models: Sequence[str]
) -> list[Path]:
    """Write ``localization.svg``, ``detection.svg`` and ``ablations.svg``.

    Args:
        results: all runs.
        out: output directory.
        best: the model called Argus.
        models: models to compare, best-known order.

    Returns:
        The files written; an empty list if matplotlib is missing.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return []
    from argus.exp.report import paired_difference

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tests = {
        "S1": "S1 random split", "S2": "S2 new Trojan type", "S3": "S3 new generator",
        "S4-trusthub": "S4 Trust-Hub", "S4-ghost": "S4 GHOST",
    }  # fmt: skip
    written = []
    shown = [m for m in models if any(results.cells(t, m) for t in tests)][::-1]
    for name, metric, label in (
        ("localization", "line_top5pct_recall", "Share of Trojan lines among the top 5% of lines"),
        ("detection", "design_auroc", "Design AUROC"),
    ):
        if not shown:
            continue
        figure, axes = _panels(len(tests), len(shown), 11)
        for axis, (test, title) in zip(axes, tests.items(), strict=True):
            cells = [results.cells(test, m).get(metric) for m in shown]
            _points(
                axis,
                [None if c is None else (c.mean, c.low, c.high) for c in cells],
                shown.index(best) if best in shown else -1,
            )
            _style(axis, title)
            axis.set_xlim(-0.03, 1.03)
            axis.set_xticks([0, 0.5, 1])
        axes[0].set_yticks(range(len(shown)), [_SHORT.get(m, m) for m in shown], color=_TEXT)
        figure.supxlabel(f"{label} (mean and 95% interval)", fontsize=8.5, color=_MUTED)
        figure.tight_layout()
        written.append(_save(figure, out / f"{name}.svg"))

    variants = [v for v in _VARIANTS if results.cells("S2", f"{best}/{v}")][::-1]
    if variants:
        figure, (axis,) = _panels(1, len(variants), 6.5)
        rows = [
            paired_difference(
                results, "S2", best, f"{best}/{v}", "line_top5pct_recall", results.n_resamples
            )
            for v in variants
        ]
        _points(axis, rows, -1)
        axis.axvline(0, color=_MUTED, linewidth=1.2, dashes=(6, 4))
        _style(axis, "S2: gain of Argus over the same model ...")
        axis.set_yticks(range(len(variants)), [_VARIANTS[v] for v in variants], color=_TEXT)
        axis.set_xlabel("Difference in Top-5% recall (95% interval)", fontsize=8.5, color=_MUTED)
        figure.tight_layout()
        written.append(_save(figure, out / "ablations.svg"))
    return written
