"""Splits never share a base design, and hold out what they claim to hold out."""

import pytest

from argus.dataset import Sample
from argus.exp.splits import Fold, check_fold, make_folds


def sample(id_, base, kind=None, generator=None, dataset="generated", text=None):
    return Sample(
        id=id_, dataset=dataset, base=base, family=base, files={"a.v": text or f"module {id_};"},
        is_trojan=kind is not None, trojan_type=kind, generator=generator,
    )  # fmt: skip


GENERATED = [
    s
    for b in range(40)
    for s in [
        sample(f"b{b}", f"b{b}"),
        *[
            sample(f"b{b}-{k}-{g}", f"b{b}", k, g)
            for k in ("T1", "T2", "T3", "T4")
            for g in ("qwen", "gemma")
        ],
    ]
]
EXTERNAL = [
    sample("th", "aes", "T2", "trusthub", "trusthub"),
    sample("th0", "aes", dataset="trusthub"),
]
BY_ID = {s.id: s for s in GENERATED + EXTERNAL}


@pytest.mark.parametrize("split, count", [("S1", 1), ("S2", 4), ("S3", 2), ("S4", 1)])
def test_folds_are_disjoint_by_base(split, count):
    folds = make_folds(split, GENERATED, EXTERNAL, seed=3)
    assert len(folds) == count
    for fold in folds:
        parts = [{BY_ID[i].base for i in part} for part in (fold.train, fold.val, fold.test)]
        assert all(parts)
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_s2_holds_out_the_type():
    for fold in make_folds("S2", GENERATED):
        kind = fold.name.removeprefix("type-")
        assert all(BY_ID[i].trojan_type != kind for i in fold.train + fold.val)
        assert {BY_ID[i].trojan_type for i in fold.test} == {kind, None}


def test_s3_holds_out_the_generator():
    for fold in make_folds("S3", GENERATED):
        held_out = fold.name.removeprefix("test-")
        assert held_out not in {BY_ID[i].generator for i in fold.train + fold.val}
        assert {BY_ID[i].generator for i in fold.test} == {held_out, None}


def test_s4_tests_only_on_external_designs():
    [fold] = make_folds("S4", GENERATED, EXTERNAL)
    assert set(fold.test) == {"th", "th0"}
    assert set(fold.train) | set(fold.val) == {s.id for s in GENERATED}


def test_seed_changes_the_partition():
    a, b = (make_folds("S1", GENERATED, seed=s)[0] for s in (0, 1))
    assert set(a.test) != set(b.test)
    assert make_folds("S1", GENERATED, seed=0)[0] == a


def test_leakage_check():
    same_text = {
        "x": sample("x", "b1", text="module m;"), "y": sample("y", "b2", text="module m;"),
    }  # fmt: skip
    with pytest.raises(ValueError, match="text"):
        check_fold(Fold("S1", "f", ("x",), (), ("y",)), same_text)
    same_base = {"x": sample("x", "b1"), "y": sample("y", "b1")}
    with pytest.raises(ValueError, match="base"):
        check_fold(Fold("S1", "f", ("x",), ("y",), ()), same_base)
    with pytest.raises(ValueError, match="unique"):
        make_folds("S4", GENERATED, GENERATED[:1])


def test_unknown_split():
    with pytest.raises(ValueError, match="S9"):
        make_folds("S9", GENERATED)
