"""Decide the pre-registered hypotheses H1 to H6 (``docs/preregistration_v2.md``) from the runs.

The rules are those of the pre-registration; nothing is decided by hand. A hypothesis stays open
until all registered seeds and folds of the models it compares are there.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from argus.exp.report import Results

__all__ = ["MISSING", "PRIMARY", "controls", "verdicts"]

PRIMARY = "line_top5pct_recall"
MISSING = "not measured yet"
_HARD = ("S2", "S3", "S4-trusthub")
_NAMES = {"S2": "S2", "S3": "S3", "S4-trusthub": "S4 Trust-Hub"}


def _verdict(holds: Mapping[str, bool | None]) -> str:
    if any(v is None for v in holds.values()):
        return MISSING
    good = [name for name, v in holds.items() if v]
    if len(good) == len(holds):
        return "Supported"
    return f"Supported only on {', '.join(good)}" if good else "Not supported"


def _differences(
    results: Results, tests: tuple[str, ...], model: str, references: tuple[str, ...]
) -> tuple[str, dict[str, bool | None]]:
    from argus.exp.report import paired_difference

    if any(not results.complete(t, m) for t in tests for m in (model, *references)):
        return MISSING, {_NAMES[t]: None for t in tests}
    measured: list[str] = []
    holds: dict[str, bool | None] = {}
    for test in tests:
        found = [
            paired_difference(results, test, model, r, PRIMARY, results.n_resamples)
            for r in references
        ]
        if any(f is None for f in found):
            holds[_NAMES[test]] = None
            measured.append(f"{_NAMES[test]}: {MISSING}")
            continue
        known = [f for f in found if f is not None]
        holds[_NAMES[test]] = all(low > 0 for _, low, _ in known)
        parts = [
            f"{point:+.3f} [{low:+.3f}, {high:+.3f}] vs. `{r}`"
            for r, (point, low, high) in zip(references, known, strict=True)
        ]
        measured.append(f"{_NAMES[test]}: {', '.join(parts)}")
    return "; ".join(measured), holds


def controls(results: Results, models: tuple[str, ...]) -> list[list[str]]:
    """Leakage check of models trained on shuffled labels: rows ``[model, test, differences, ok]``.

    A control passes if its line AUROC and design AUROC do not differ from a random ranking of the
    same designs (the interval includes 0) or differ by less than 0.05.
    """
    from argus.exp.report import paired_difference

    rows = []
    for model in models:
        for test, title in {"S1": "S1", **_NAMES}.items():
            found = [
                paired_difference(results, test, model, "random", m, results.n_resamples)
                for m in ("line_auroc", "design_auroc")
            ]
            if any(f is None for f in found):
                rows.append([f"`{model}`", title, MISSING, MISSING, MISSING])
                continue
            known = [f for f in found if f is not None]
            passed = all(low <= 0 <= high or abs(point) < 0.05 for point, low, high in known)
            cells = [f"{point:+.3f} [{low:+.3f}, {high:+.3f}]" for point, low, high in known]
            rows.append([f"`{model}`", title, *cells, "Pass" if passed else "FAIL"])
    return rows


def verdicts(
    results: Results, best: str, formal: Mapping[str, Any] | None = None
) -> list[list[str]]:
    """Rows ``[id, claim, measured, verdict]``.

    Args:
        results: all runs.
        best: the model called Argus.
        formal: the ``summary`` of :func:`argus.exp.formal_eval.check_designs`.
    """
    rows = []

    def compare(name: str, claim: str, tests: tuple[str, ...], references: tuple[str, ...]) -> None:
        measured, holds = _differences(results, tests, best, references)
        rows.append([name, claim, measured, _verdict(holds)])

    compare("H1", "Fusion localizes better than text only and graph only", _HARD,
            ("text-net", "graph-rgcn"))  # fmt: skip
    compare("H2", "v2 control-dependence edges help", ("S2",), (f"{best}/no-cdep",))
    compare("H3", "Rarity v2 helps", ("S2",), (f"{best}/no-rarity",))

    claim = "Formal checks remove false alerts and keep true triggers (top 10)"
    if formal is None or "all" not in formal:
        rows.append(["H4", claim, MISSING, MISSING])
    else:
        top = formal["all"]["k"]["10"]
        removed = top["false_alerts_per_design"] - top["false_alerts_per_design_after"]
        survival = top["true_alert_survival"]
        kept = MISSING if survival is None else f"{survival:.1%}"
        before = top["false_alerts_per_design"]
        rows.append([
            "H4", claim,
            f"{removed:.2f} of {before:.2f} false alerts removed per design; "
            f"{kept} of the true alerts kept ({formal['all']['designs']} designs)",
            MISSING if survival is None
            else "Supported" if removed >= 1 and survival >= 0.95 else "Not supported",
        ])  # fmt: skip

    values = {
        t: results.cells(t, best).get(PRIMARY) if results.complete(t, best) else None
        for t in ("S1", *_HARD)
    }
    claim = "A random split overstates performance"
    if any(c is None for c in values.values()):
        rows.append(["H5", claim, MISSING, MISSING])
    else:
        means = {t: c.mean for t, c in values.items() if c is not None}
        measured = ", ".join(f"{_NAMES.get(t, t)} {m:.3f}" for t, m in means.items())
        holds: dict[str, bool | None] = {_NAMES[t]: means["S1"] > means[t] for t in _HARD}
        rows.append(["H5", claim, measured, _verdict(holds)])

    compare("H6", "Argus beats the retrained Phase 1 model", ("S3", "S4-trusthub"), ("hgb-62",))
    return rows
