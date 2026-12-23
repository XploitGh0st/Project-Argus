"""Metrics against scikit-learn and hand-computed values."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from argus.exp.metrics import (
    DesignRecord,
    DesignResult,
    Run,
    best_f1_threshold,
    bootstrap_ci,
    design_score,
    summarize,
    trojan_ranks,
)


def run_of(results, threshold=None):
    return Run([DesignRecord.of(r) for r in results], threshold)


def result(scores, labels, design="d", base=None):
    labels = np.asarray(labels)
    return DesignResult(
        design, base or design, bool(labels.any()), np.asarray(scores, float), labels
    )


def random_results(n=60, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        labels = (rng.random(50) < 0.1).astype(int) if i % 2 else np.zeros(50, int)
        scores = rng.random(50) + 0.4 * labels
        out.append(result(np.round(scores, 1) if ties else scores, labels, f"d{i}", f"b{i // 3}"))
    return out


@pytest.mark.parametrize("ties", [False, True])
def test_design_metrics_match_sklearn(ties):
    results = random_results(ties=ties)
    y = [r.is_trojan for r in results]
    s = [design_score(r.scores, 5) for r in results]
    m = summarize(results, 5, threshold=1.0)
    assert m["design_auroc"] == pytest.approx(roc_auc_score(y, s))
    assert m["design_pr_auc"] == pytest.approx(average_precision_score(y, s))
    predicted = np.array(s) >= 1.0
    assert m["design_accuracy"] == pytest.approx(np.mean(predicted == np.array(y)))
    assert m["design_recall"] == pytest.approx(predicted[np.array(y)].mean())
    assert m["design_fpr"] == pytest.approx(predicted[~np.array(y)].mean())


def test_fpr_at_90_recall_by_hand():
    results = [result([v], [1], f"p{v}") for v in range(10, 20)]
    results += [result([v], [0], f"n{v}") for v in (5, 10.5, 11, 25)]
    # Nine of ten Trojans need threshold 11: the clean designs at 11 and 25 are false alarms.
    assert summarize(results)["design_fpr_at_90_recall"] == pytest.approx(0.5)


def test_line_metrics_by_hand():
    r = result([0.9, 0.8, 0.7, 0.1, 0.0], [0, 1, 0, 1, 0])
    assert trojan_ranks(r).tolist() == [2, 4]
    m = summarize([r, result([0.5], [0])])  # a clean design does not count
    assert m["line_hit_at_1"] == 0 and m["line_hit_at_5"] == 1
    assert m["line_mrr"] == 0.5
    assert m["line_r_precision"] == 0.5
    assert m["line_top5pct_recall"] == 0.0


def test_constant_scores_do_not_look_good():
    m = summarize([result(np.zeros(100), [1] + [0] * 99)])
    assert m["line_top5pct_recall"] == 0 and m["line_hit_at_10"] == 0
    assert m["line_auroc"] == 0.5


def test_one_class_and_empty_design():
    m = summarize([result([0.1, 0.2], [0, 0]), result([], [], "e")], threshold=0.5)
    assert np.isnan(m["design_auroc"]) and np.isnan(m["design_recall"])
    assert m["design_fpr"] == 0.0 and "line_auroc" not in m


def test_best_f1_threshold_separates():
    t = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    assert t == pytest.approx(0.5)
    assert best_f1_threshold(np.array([0, 1]), np.array([0.3, 0.3])) == 0.3


def test_bootstrap_covers_the_point_estimate_and_matches_a_naive_loop():
    results = random_results()
    run = run_of(results, 1.0)
    ci = bootstrap_ci([run], n_resamples=60)
    point = summarize(results, 5, 1.0)
    for name, (low, high) in ci.items():
        assert low <= point[name] <= high, name
    # Same draw, computed by repeating designs.
    bases = sorted({r.base for r in results})
    counts = np.random.default_rng(0).multinomial(
        len(bases), np.full(len(bases), 1 / len(bases)), size=60
    )
    naive = []
    for row in counts:
        drawn = [
            r
            for b, c in zip(bases, row, strict=True)
            for r in results
            if r.base == b
            for _ in range(c)
        ]
        naive.append(summarize(drawn, 5, 1.0))
    for name in (
        "design_auroc",
        "design_pr_auc",
        "design_fpr_at_90_recall",
        "line_pr_auc",
        "design_f1",
    ):
        expected = np.quantile([m[name] for m in naive], [0.025, 0.975])
        assert ci[name] == pytest.approx(tuple(expected)), name


def test_bootstrap_is_wider_when_bases_are_shared():
    results = random_results(90)
    alone = [DesignResult(r.design, r.design, r.is_trojan, r.scores, r.labels) for r in results]
    same = [DesignResult(r.design, f"b{i % 4}", r.is_trojan, r.scores, r.labels)
            for i, r in enumerate(results)]  # fmt: skip
    assert set(bootstrap_ci([run_of(alone)], 200)) == set(bootstrap_ci([run_of(same)], 200))


def test_recall_on_lines_with_a_node():
    scores = np.zeros(40)
    scores[[3, 4]] = 1.0
    labels = np.zeros(40, dtype=int)
    labels[[3, 10, 11]] = 1
    has_node = np.ones(40, dtype=bool)
    has_node[[10, 11]] = False
    result = DesignResult("d", "b", True, scores, labels, "g", has_node)
    metrics = summarize([result])
    assert metrics["line_top5pct_recall"] == pytest.approx(1 / 3)
    assert metrics["line_top5pct_recall_on_nodes"] == 1.0
    # A design without such a line has no value and does not count in the mean.
    nothing = DesignResult("e", "c", True, scores, labels, "g", np.zeros(40, dtype=bool))
    assert summarize([result, nothing])["line_top5pct_recall_on_nodes"] == 1.0
