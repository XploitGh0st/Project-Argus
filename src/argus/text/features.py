"""Features of the text-only baseline: one row per code line.

A row is ``[line vector | module vector of the line's module | mean of the neighbouring line
vectors]``. :class:`TextFeaturizer` optionally reduces it with a PCA that must be fitted on
training designs only.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from argus.text.embed import LineEmbeddings

__all__ = ["TextFeaturizer", "line_features", "neighbour_means"]


def neighbour_means(
    lines: NDArray[np.floating], segment: NDArray[np.integer], radius: int = 3
) -> NDArray[np.float32]:
    """Mean vector of up to ``radius`` lines before and after each line, without the line itself.

    Args:
        lines: ``[n, d]`` line vectors.
        segment: ``[n]`` non-decreasing module number of each line; neighbours stay inside it.
        radius: lines on each side.

    Returns:
        ``[n, d]``; zeros for a line without neighbours.
    """
    if radius < 1:
        raise ValueError(f"radius must be at least 1, not {radius}")
    n = len(lines)
    out = np.zeros(lines.shape, dtype=np.float32)
    counts = np.zeros(n, dtype=np.float32)
    for offset in range(1, min(radius, n - 1) + 1):
        same = segment[offset:] == segment[:-offset]
        rows = np.flatnonzero(same)
        out[rows] += lines[rows + offset]
        out[rows + offset] += lines[rows]
        counts[rows] += 1
        counts[rows + offset] += 1
    out /= np.maximum(counts, 1)[:, None]
    return out


def line_features(embeddings: LineEmbeddings, radius: int = 3) -> NDArray[np.float32]:
    """``[n_code_lines, 3 d]`` features, aligned to ``argus.dataset.code_lines(files)``."""
    lines = embeddings.lines.astype(np.float32)
    modules = embeddings.modules.astype(np.float32)[embeddings.module_index]
    return np.concatenate(
        [lines, modules, neighbour_means(lines, embeddings.segment, radius)], axis=1
    )


class TextFeaturizer:
    """:func:`line_features` with an optional PCA.

    Args:
        n_components: output dimension; ``None`` keeps all ``3 d`` columns.
        radius: see :func:`line_features`.
        max_fit_lines: the PCA is fitted on a uniform random sample of at most this many
            training lines, which bounds its memory.
        seed: seed of the sample and of the randomized PCA.
    """

    def __init__(
        self,
        n_components: int | None = 128,
        *,
        radius: int = 3,
        max_fit_lines: int = 20_000,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.radius = radius
        self.max_fit_lines = max_fit_lines
        self.seed = seed
        self._pca: PCA | None = None

    def fit(self, training: Iterable[LineEmbeddings]) -> TextFeaturizer:
        """Fit the PCA. Pass training designs only; they are read once, one at a time.

        Raises:
            ValueError: there are fewer lines (or columns) than components.
        """
        if self.n_components is None:
            return self
        rng = np.random.default_rng(self.seed)
        # Reservoir sampling: every line draws a key, the smallest keys stay.
        keys = np.empty(0)
        rows: NDArray[np.float32] | None = None
        for embeddings in training:
            new_keys = rng.random(len(embeddings.lines))
            limit = float(np.max(keys)) if len(keys) >= self.max_fit_lines else np.inf
            chosen = new_keys < limit
            if not chosen.any():
                continue
            new_rows = line_features(embeddings, self.radius)[chosen]
            keys = np.concatenate([keys, new_keys[chosen]])
            rows = new_rows if rows is None else np.concatenate([rows, new_rows])
            if len(keys) > self.max_fit_lines:
                keep = np.argpartition(keys, self.max_fit_lines)[: self.max_fit_lines]
                keys, rows = keys[keep], rows[keep]
        if rows is None or min(rows.shape) < self.n_components:
            shape = (0, 0) if rows is None else rows.shape
            raise ValueError(f"cannot fit {self.n_components} components on a {shape} matrix")
        self._pca = PCA(self.n_components, svd_solver="randomized", random_state=self.seed)
        self._pca.fit(rows)
        return self

    def transform(self, embeddings: LineEmbeddings) -> NDArray[np.float32]:
        """Features of one design, one row per code line.

        Raises:
            RuntimeError: a PCA was requested but :meth:`fit` was not called.
        """
        features = line_features(embeddings, self.radius)
        if self.n_components is None:
            return features
        if self._pca is None:
            raise RuntimeError("fit the PCA on training designs first")
        return self._pca.transform(features).astype(np.float32)
