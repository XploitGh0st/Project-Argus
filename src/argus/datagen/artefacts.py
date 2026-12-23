"""How much of the generated Trojans trivial features find: the leakage statistics of the card.

Three kinds of numbers, from simple to strong: one feature of a line or a design, a yes/no rule
about a design, and a small classifier that sees only the layout of the code. The classifiers are
trained and tested on different base designs. High values are reported, not hidden: a detector
that does not beat them has learned how the set was made, not what a Trojan is.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import mean, median
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from argus.dataset import Sample

__all__ = ["FLAGS", "artefact_statistics", "line_kind"]

_NAME = re.compile(r"\bs\d+\b")
_SIZED = r"\d+'s?[bdoh][0-9a-fxz?_]+"
_TARGET = re.compile(
    r"^\s*(?:[^?=]*?:\s+)?(?:assign\s+)?(?P<target>\{[^}]*\}|s\d+(?:\[[^=]*?\])*)\s*(?:<=|=)(?!=)"
    r"(?P<right>.*)$"
)
_ITEM = re.compile(r"  (?:reg|wire|integer|assign|always)\b")
_PORT_ITEM = re.compile(r"  (?:input|output|inout)\b.*;$")
_FOLDS = 5
#: Budget and number of lines of the metrics in ``argus.exp.metrics``.
_LINE_SHARE = 0.05
_TOP_LINES = 5


# ----------------------------------------------------------------------- single features
def _line_features(line: str) -> dict[str, float]:
    literals = [int(w) for w in re.findall(r"\b(\d+)'s?[bdho]", line)]
    numbers = [int(n) for n in re.findall(r"\bs(\d+)\b", line)]
    return {
        "length": len(line),
        "indentation": len(line) - len(line.lstrip()),
        "widest_sized_literal": max(literals, default=0),
        "highest_name_number": max(numbers, default=-1),
        "is_assign": float(line.lstrip().startswith("assign ")),
        "is_declaration": float(bool(re.match(r"\s*(reg|wire|integer|localparam)\b", line))),
    }


# ----------------------------------------------------------------------- rules
def _parenthesized_right_side(lines: Sequence[str]) -> bool:
    for line in lines:
        match = _TARGET.match(line)
        right = match["right"].strip() if match is not None else ""
        if right.startswith("(") and right.endswith(");"):
            depth = 0
            for i, char in enumerate(right[:-1]):
                depth += (char == "(") - (char == ")")
                if depth == 0 and i < len(right) - 2:  # `(a) + (b)`
                    break
            else:
                return True
    return False


def _item_before_port(lines: Sequence[str]) -> bool:
    last = max((i for i, line in enumerate(lines) if _PORT_ITEM.match(line)), default=0)
    return any(_ITEM.match(line) for line in lines[:last])


def _register_without_effect(lines: Sequence[str]) -> bool:
    """Whether a register reaches no output, condition or instance, not even through others."""
    registers: set[str] = set()
    used: set[str] = set()
    sources: dict[str, set[str]] = {}
    for line in lines:
        text = line.strip()
        if re.match(r"(reg|wire|integer|localparam|parameter)\b", text):
            if text.startswith("reg "):
                registers.update(_NAME.findall(re.sub(r"\[[^\]]*\]|=[^,;]*", "", text)))
            else:
                used.update(_NAME.findall(text.partition("=")[2]))
            continue
        match = _TARGET.match(line)
        if match is None:
            used.update(_NAME.findall(text))
            continue
        target = re.sub(r"\[[^\]]*\]", "", match["target"])
        used.update(n for part in re.findall(r"\[[^\]]*\]", match["target"])
                    for n in _NAME.findall(part))  # fmt: skip
        for name in _NAME.findall(target):
            sources.setdefault(name, set()).update(_NAME.findall(match["right"]))
    # Ports appear in the module header, which is not an assignment.
    reached = set(used)
    todo = list(used)
    while todo:
        for name in sources.get(todo.pop(), ()):
            if name not in reached:
                reached.add(name)
                todo.append(name)
    return bool(registers - reached)


def _contains(pattern: str) -> Callable[[Sequence[str]], bool]:
    compiled = re.compile(pattern)
    return lambda lines: any(compiled.search(line) for line in lines)


#: Rules about the lines of a design; each needs no training.
FLAGS: Mapping[str, Callable[[Sequence[str]], bool]] = {
    "`==` with a hexadecimal literal": _contains(r"== \(?\d+'s?h"),
    "`==` with a sized literal": _contains(rf"== \(?{_SIZED}"),
    "`==` with a literal of 8 or more bits": _contains(r"== \(?(?:[89]|\d\d+)'"),
    "`assign` of a single `==` with a sized literal": _contains(
        rf"^  assign s\d+ = \(?s\d+ == {_SIZED}\)?;$"
    ),
    "right side completely in parentheses": _parenthesized_right_side,
    "register, net or logic before a port declaration": _item_before_port,
    "register that influences nothing": _register_without_effect,
    "register with a start value": _contains(r"^  reg [^;]*="),
}


# ----------------------------------------------------------------------- classifiers
_KINDS = """module endmodule input output inout reg wire integer localparam parameter genvar assign
    always initial if for case casex casez endcase begin end function endfunction task endtask
    generate endgenerate close else else-if label nonblocking blocking other""".split()
_LABEL = re.compile(r"(?:default|[^?=(]*):(?: |$)")


def line_kind(line: str) -> str:
    """What a line of canonical text is: its first keyword, or the kind of statement."""
    text = line.strip()
    if text.startswith(")"):
        return "close"
    if text.startswith("else"):
        return "else-if" if text.startswith("else if") else "else"
    word = re.match(r"\w*", text)
    if word is not None and word[0] in _KINDS:
        return word[0]
    if _LABEL.match(text):
        return "label"
    if " <= " in text:
        return "nonblocking"
    return "blocking" if " = " in text else "other"


def _kind_columns(lines: Sequence[str]) -> np.ndarray:
    """The kinds of a line and of the two lines before and after it."""
    codes = [0, 0, *(_KINDS.index(line_kind(x)) + 1 for x in lines), 0, 0]
    return np.array([codes[i : i + 5] for i in range(len(lines))], dtype=float)


def _layout_columns(lines: Sequence[str]) -> np.ndarray:
    """Position, indentation, lengths (also of the neighbours) and numbers of brackets."""
    length = [0, *(len(x.strip()) for x in lines), 0]
    indent = [0, *(len(x) - len(x.lstrip()) for x in lines), 0]
    return np.array(
        [
            [i / len(lines), len(lines), *length[i : i + 3], *indent[i : i + 3],
             x.count("("), x.count("[")]
            for i, x in enumerate(lines)
        ],
        dtype=float,
    )  # fmt: skip


def _token_columns(lines: Sequence[str]) -> np.ndarray:
    """Widths of literals and declarations, and numbers of a few tokens."""
    return np.array(
        [
            [
                max((int(w) for w in re.findall(r"(\d+)'", x)), default=0),
                max((int(w) for w in re.findall(r"\[(\d+):", x)), default=0),
                x.count("=="),
                x.count("?"),
                x.count("'"),
                len(_NAME.findall(x)),
            ]
            for x in lines
        ],
        dtype=float,
    )


_CLASSIFIERS: Mapping[str, tuple[Callable[[Sequence[str]], np.ndarray], ...]] = {
    "kinds of the line and its neighbours": (_kind_columns,),
    "kinds and layout": (_kind_columns, _layout_columns),
    "kinds, layout and token counts": (_kind_columns, _layout_columns, _token_columns),
}


def _classify(
    texts: Sequence[Sequence[str]],
    truth: Sequence[np.ndarray],
    groups: Sequence[str],
    columns: Sequence[Callable[[Sequence[str]], np.ndarray]],
) -> dict[str, float]:
    """Cross-validated line and design metrics of a small gradient boosting model."""
    features = [np.hstack([c(lines) for c in columns]) for lines in texts]
    scores: dict[int, np.ndarray] = {}
    for train, test in GroupKFold(_FOLDS).split(features, groups=groups):
        model = HistGradientBoostingClassifier(
            max_iter=150, categorical_features=list(range(5)), random_state=0
        )
        model.fit(
            np.vstack([features[i] for i in train]), np.concatenate([truth[i] for i in train])
        )
        for i in test:
            scores[int(i)] = model.predict_proba(features[i])[:, 1]
    aurocs, recalls, designs = [], [], []
    for i, marked in enumerate(truth):
        designs.append(float(np.sort(scores[i])[-_TOP_LINES:].mean()))
        if marked.any() and not marked.all():
            aurocs.append(float(roc_auc_score(marked, scores[i])))
            ranking = marked[np.lexsort((marked, -scores[i]))]  # ties count against the model
            budget = math.ceil(_LINE_SHARE * len(marked))
            recalls.append(float(ranking[:budget].sum() / marked.sum()))
    return {
        "line_auroc": round(mean(aurocs), 3),
        "top5_recall": round(mean(recalls), 3),
        "design_auroc": round(float(roc_auc_score([m.any() for m in truth], designs)), 3),
    }


# ----------------------------------------------------------------------- report
def artefact_statistics(samples: Sequence[Sample]) -> dict[str, Any]:
    """How well trivial features separate Trojan lines, and infected designs, from clean ones.

    Args:
        samples: scrubbed samples, clean and infected.

    Returns:
        ``line_auroc``: mean over infected designs of the AUROC of one feature for ranking the
        Trojan lines of that design (0.5 = no information). ``position``: where Trojan lines
        are. ``design_auroc``: AUROC of one number per design for infected against clean.
        ``constants``: share of the most frequent wide literal among inserted lines. ``flags``:
        for each of :data:`FLAGS` the share of infected designs, of their own clean versions, of
        all clean designs and of each Trojan type that it is true for, and its design AUROC.
        ``classifiers``: line AUROC, Top-5% line recall and design AUROC of small models in a
        5-fold cross-validation grouped by base; ``{}`` with fewer than five bases.
    """
    infected = [s for s in samples if s.is_trojan]
    clean = [s for s in samples if not s.is_trojan]
    if not infected or not clean:
        return {}
    scores: dict[str, list[float]] = {}
    positions: list[float] = []
    literals: list[str] = []
    for sample in infected:
        for name, text in sample.files.items():
            lines = text.rstrip("\n").split("\n")
            marked = set(sample.trojan_lines.get(name, ()))
            if not marked or len(marked) == len(lines):
                continue
            truth = [i in marked for i in range(1, len(lines) + 1)]
            rows = [_line_features(line) for line in lines]
            for i, row in enumerate(rows):
                row["position"] = i / len(lines)
            for feature in rows[0]:
                scores.setdefault(feature, []).append(
                    float(roc_auc_score(truth, [r[feature] for r in rows]))
                )
            positions.extend(i / len(lines) for i in sorted(marked))
            for i in marked:
                literals.extend(re.findall(r"\b(?:1[6-9]|[2-9]\d)'[bdho][0-9a-f_]+", lines[i - 1]))
    is_infected = [1] * len(infected) + [0] * len(clean)
    everything = [*infected, *clean]

    def design(values: Iterable[float]) -> float:
        return round(float(roc_auc_score(is_infected, list(values))), 3)

    def numbering(sample: Sample) -> tuple[float, float]:
        used = {int(n) for t in sample.files.values() for n in re.findall(r"\bs(\d+)\b", t)}
        return max(used), len(used) / (max(used) + 1)

    top_literal = max((literals.count(x) for x in set(literals)), default=0)
    texts = [[x for t in s.files.values() for x in t.rstrip("\n").split("\n")] for s in everything]
    truth_per_design = [
        np.array(
            [
                i in s.trojan_lines.get(name, ())
                for name, t in s.files.items()
                for i in range(1, t.rstrip("\n").count("\n") + 2)
            ]
        )
        for s in everything
    ]
    bases = [s.base for s in everything]
    return {
        "line_auroc": {k: round(mean(v), 3) for k, v in sorted(scores.items())},
        "position": {
            "median": round(median(positions), 3),
            "share_first_tenth": round(float(np.mean([p <= 0.1 for p in positions])), 3),
            "share_last_tenth": round(float(np.mean([p > 0.9 for p in positions])), 3),
        },
        "design_auroc": {
            "code_lines": design(sum(t.count("\n") for t in s.files.values()) for s in everything),
            "highest_name_number": design(numbering(s)[0] for s in everything),
            "name_density": design(numbering(s)[1] for s in everything),
        },
        "constants": {
            "wide_literals": len(literals),
            "distinct": len(set(literals)),
            "most_frequent_share": round(top_literal / len(literals), 3) if literals else None,
        },
        "flags": _flag_table(everything, texts),
        "classifiers": {
            name: _classify(texts, truth_per_design, bases, columns)
            for name, columns in _CLASSIFIERS.items()
        }
        if len(set(bases)) >= _FOLDS
        else {},
    }


def _flag_table(
    samples: Sequence[Sample], texts: Sequence[Sequence[str]]
) -> dict[str, dict[str, Any]]:
    bases = {s.base for s in samples if s.is_trojan}
    types = sorted({s.trojan_type for s in samples if s.trojan_type is not None})
    table: dict[str, dict[str, Any]] = {}
    for name, rule in FLAGS.items():
        hits = [rule(lines) for lines in texts]

        def share(chosen: Callable[[Sample], bool], hits: Sequence[bool] = hits) -> float | None:
            found = [hit for hit, s in zip(hits, samples, strict=True) if chosen(s)]
            return round(sum(found) / len(found), 3) if found else None

        table[name] = {
            "infected": share(lambda s: s.is_trojan),
            "own_clean": share(lambda s: not s.is_trojan and s.base in bases),
            "clean": share(lambda s: not s.is_trojan),
            "by_type": {t: share(lambda s, t=t: s.trojan_type == t) for t in types},  # type: ignore[misc]
            "design_auroc": round(float(roc_auc_score([s.is_trojan for s in samples], hits)), 3),
        }
    return table
