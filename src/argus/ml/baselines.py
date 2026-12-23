"""Baselines that score code lines without a graph network.

Every baseline has ``fit(train, val, texts, seed)`` and ``predict(prepared, text)``, the same
interface as :class:`argus.ml.train.FusionModel`, and returns one score per code line.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from argus.exp.prepare import Prepared
from argus.frontend.normalize import blank_comments
from argus.ml.options import GraphOptions
from argus.ml.text import TextReducer, neighbour_mean

__all__ = ["LineBoosting", "NodeBoosting", "PrecomputedScores", "RandomRanking", "RarityRanking"]


def _boosting(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, l2_regularization=1.0,
        class_weight="balanced", early_stopping=False, random_state=seed,
    )  # fmt: skip


class NodeBoosting:
    """Gradient boosting on node features; a line gets its best node's score.

    Args:
        features: ``"legacy"`` (the 62 Phase 1 columns: the Phase 1 model M1 trained on exact
            labels) or ``"v2"``.
    """

    def __init__(self, features: str = "legacy") -> None:
        if features not in ("legacy", "v2"):
            raise ValueError(f"unknown feature set {features!r}")
        self.features = features
        self.model: HistGradientBoostingClassifier | None = None

    def _matrix(self, p: Prepared) -> np.ndarray:
        return p.x_legacy if self.features == "legacy" else GraphOptions().matrix(p)

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> NodeBoosting:
        """Train on all nodes of the training designs."""
        labels = np.concatenate([p.y_node for p in train])
        self.model = _boosting(seed).fit(np.concatenate([self._matrix(p) for p in train]), labels)
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Score every code line."""
        assert self.model is not None, "call fit() first"
        return p.line_scores(self.model.predict_proba(self._matrix(p))[:, 1])


class LineBoosting:
    """Gradient boosting on lines: text features, optionally with pooled graph features.

    Text features of a line: its embedding, the module embedding and the mean of the three
    lines before and after it, each reduced with PCA. With ``use_graph`` the per-line maximum
    and mean of the v2 node features are appended (a fusion model without message passing).
    """

    def __init__(self, use_graph: bool = False, dim: int = 64) -> None:
        self.use_graph = use_graph
        self.dim = dim
        self.reducer: TextReducer | None = None
        self.model: HistGradientBoostingClassifier | None = None

    def _matrix(self, p: Prepared, text: Any) -> np.ndarray:
        assert self.reducer is not None
        lines = self.reducer(text.lines)
        module = np.broadcast_to(self.reducer(text.module), lines.shape)
        parts = [lines, module, neighbour_mean(lines)]
        if self.use_graph:
            nodes = GraphOptions().matrix(p)
            n, d = len(p.lines), nodes.shape[1]
            largest = np.full((n, d), -np.inf, dtype=np.float32)
            np.maximum.at(largest, p.pair_line, nodes[p.pair_node])
            total = np.zeros((n, d), dtype=np.float32)
            np.add.at(total, p.pair_line, nodes[p.pair_node])
            count = np.bincount(p.pair_line, minlength=n).astype(np.float32)
            largest[count == 0] = np.nan  # the trees route missing values themselves
            mean = total / np.where(count > 0, count, np.nan)[:, None]
            parts += [largest, mean, count[:, None]]
        return np.concatenate(parts, axis=1)

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> LineBoosting:
        """Train on the ranked lines of the training designs."""
        if texts is None:
            raise ValueError("LineBoosting needs text embeddings")
        self.reducer = TextReducer([texts[p.sample.id].lines for p in train], self.dim, seed)
        x = [self._matrix(p, texts[p.sample.id])[p.ranked] for p in train]
        y = np.concatenate([p.y_line[p.ranked] for p in train])
        self.model = _boosting(seed).fit(np.concatenate(x), y)
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Score every code line."""
        assert self.model is not None, "call fit() first"
        return self.model.predict_proba(self._matrix(p, text))[:, 1]


class RarityRanking:
    """FANCI-style ranking: a line is as suspicious as its rarest condition. No training."""

    column = "rarity2_true"

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> RarityRanking:
        """Nothing to learn."""
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Score every code line."""
        return p.line_scores(p.x_v2[:, p.names_v2.index(self.column)])


class RandomRanking:
    """Uniform random scores: the chance level of every metric."""

    def __init__(self) -> None:
        self.random: Callable[[int], np.ndarray] = np.random.default_rng(0).random

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> RandomRanking:
        """Seed the generator."""
        self.random = np.random.default_rng(seed).random
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Score every code line."""
        return self.random(len(p.lines))


class BestPossible:
    """Ranks the Trojan lines first: the upper limit of every line metric.

    Not a detector. Many designs have more Trojan lines than fit into 5% of their lines, so even
    a perfect ranking stays below a Top-5% recall of 1.
    """

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> BestPossible:
        """Nothing to learn."""
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """The true line labels."""
        return p.y_line.astype(np.float64)


class ConstantCompare:
    """A one-line rule: a line that tests equality with a wide constant is suspicious.

    The score is the width of the constant in bits. Nothing is learned. The rule shows how much of a
    result needs no model at all, because most generated triggers compare with a rare value.
    """

    _RULE = re.compile(r"[!=]==?\s*(\d+)\s*'|(\d+)\s*'\s*[sS]?[bodhBODH]\s*[0-9a-fA-F_]+\s*[!=]==?")

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> ConstantCompare:
        """Nothing to learn."""
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Width of the widest constant that each line is compared with, 0 without one."""
        source = {
            name: blank_comments(content.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
            for name, content in p.sample.files.items()
        }
        return np.array(
            [
                max(
                    (float(a or b) for a, b in self._RULE.findall(source[name][line - 1])),
                    default=0.0,
                )
                for name, line in p.lines
            ]
        )


class PrecomputedScores:
    """Line scores from a JSON file, for detectors that run outside this package.

    File format: ``{sample id: {"file:line": score}}``; lines that are not listed score 0.
    """

    def __init__(self, path: str | Path) -> None:
        self.scores: dict[str, dict[str, float]] = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

    def fit(
        self,
        train: Sequence[Prepared],
        val: Sequence[Prepared],
        texts: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> PrecomputedScores:
        """Nothing to learn."""
        return self

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """Look up every code line; raises ``KeyError`` if the design was not scored."""
        found = self.scores[p.sample.id]
        return np.array([found.get(f"{name}:{line}", 0.0) for name, line in p.lines])
