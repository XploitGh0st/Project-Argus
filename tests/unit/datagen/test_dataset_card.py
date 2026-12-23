import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "eval" / "dataset_card.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("dataset_card", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_numbers_are_named(script):
    text = script.card({}, {})
    assert "| Infected samples | not measured yet |" in text
    assert "None" not in text


def test_the_card_discloses_shortcuts_and_the_faulty_filter(script):
    flag = {"infected": 0.75, "own_clean": None, "clean": 0.1, "by_type": {"T1": 1.0},
            "design_auroc": 0.825}  # fmt: skip
    model = {"line_auroc": 0.95, "top5_recall": 0.4, "design_auroc": 0.93}
    gate = {
        "near_duplicates": {"similarity": 0.6, "pairs": 13, "designs": 26},
        "artefacts": {"flags": {"a rule": flag}, "classifiers": {"kinds": model}},
    }
    text = script.card({}, gate)
    assert "| a rule | 75.0% | - | 10.0% | 100.0% | 0.825 |" in text
    assert "| kinds | 0.95 | 0.4 | 0.93 |" in text
    assert "13 pairs (26 designs)" in text
    assert "duplicate filter was faulty" in script.card({}, {})


def test_numbers_come_from_the_reports(script):
    row = {"jobs": 8, "passed": 6, "passed_first": 5, "pass_rate": 0.75}
    gate = {
        "samples": 1234,
        "by_generator": {"m": row},
        "by_generator_and_type": {"m": {"T1": 4, "T3": 2}},
        "final_reasons": {"no_effect": 2},
        "generation_runs": [
            {"generator": "m", "jobs": 8, "attempts": 10, "parallel": 4, "seconds": 20.0,
             "completion_tokens": 1000}
        ],
        "config": {"cycles": 10000},
    }  # fmt: skip
    text = script.card({"rows": 5, "frontend_ok": 9, "frontend_rate": 0.9}, gate)
    assert "| Infected samples | 1,234 |" in text
    assert "| T3 denial of service | 2 | 2 |" in text
    assert "| m | 8 | 6 | 5 | 75.0% |" in text
    assert "9 (90.0%)" in text
    assert "| m | 8 | 10 | 4 | 20.0 | 50.0 |" in text
    assert "10,000 random cycles" in text
