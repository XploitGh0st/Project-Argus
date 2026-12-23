"""The decision rules of the pre-registration on made-up numbers."""

import pytest

from argus.exp import report
from argus.exp.claims import MISSING, PRIMARY, controls, verdicts
from argus.exp.report import Cell


class FakeResults:
    n_resamples = 10

    def __init__(self, means, complete=True):
        self.means = means
        self.all_runs = complete

    def complete(self, test, model):
        return self.all_runs

    def cells(self, test, model):
        mean = self.means.get(test)
        return {} if mean is None else {PRIMARY: Cell(mean, 0, mean, mean, 1)}


def formal(after, kept):
    row = {"false_alerts_per_design": 5.0, "false_alerts_per_design_after": after,
           "true_alert_survival": kept}  # fmt: skip
    return {"all": {"designs": 3, "k": {"10": row}}}


def decide(monkeypatch, difference, means, formal_summary=None):
    monkeypatch.setattr(report, "paired_difference", lambda *a: difference(*a[1:4]))
    rows = verdicts(FakeResults(means), "argus", formal_summary)
    return {row[0]: row[3] for row in rows}


def test_all_supported(monkeypatch):
    means = {"S1": 0.9, "S2": 0.8, "S3": 0.7, "S4-trusthub": 0.5}
    found = decide(monkeypatch, lambda *_: (0.1, 0.05, 0.2), means, formal(3.0, 0.97))
    assert set(found) == {f"H{i}" for i in range(1, 7)}
    assert set(found.values()) == {"Supported"}


def test_partial_negative_and_missing(monkeypatch):
    def difference(test, model, reference):
        if reference == "argus/no-rarity":
            return None
        return (0.1, 0.05, 0.2) if test == "S2" else (0.1, -0.01, 0.2)

    means = {"S1": 0.9, "S2": 0.95, "S3": 0.7, "S4-trusthub": 0.5}
    found = decide(monkeypatch, difference, means, formal(4.5, 0.99))
    assert found["H1"] == "Supported only on S2"
    assert found["H2"] == "Supported"
    assert found["H3"] == MISSING
    assert found["H4"] == "Not supported"
    assert found["H5"] == "Supported only on S3, S4 Trust-Hub"
    assert found["H6"] == "Not supported"


def test_controls(monkeypatch):
    found = {"S1": (0.01, -0.1, 0.1), "S2": (0.04, 0.01, 0.06), "S3": (0.2, 0.1, 0.3)}
    monkeypatch.setattr(report, "paired_difference", lambda *a: found.get(a[1]))
    rows = controls(FakeResults({}), ("argus/shuffled",))
    assert [row[-1] for row in rows] == ["Pass", "Pass", "FAIL", MISSING]


def test_nothing_is_decided_from_some_of_the_seeds(monkeypatch):
    monkeypatch.setattr(report, "paired_difference", lambda *a: (0.1, 0.05, 0.2))
    means = {"S1": 0.9, "S2": 0.8, "S3": 0.7, "S4-trusthub": 0.5}
    rows = verdicts(FakeResults(means, complete=False), "argus", None)
    assert {row[3] for row in rows} == {MISSING}


@pytest.mark.parametrize("means", [{}, {"S1": 0.9}])
def test_nothing_is_decided_without_runs(monkeypatch, means):
    found = decide(monkeypatch, lambda *_: None, means)
    assert set(found.values()) == {MISSING}
