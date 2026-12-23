"""Text embeddings as model input: dimension reduction fitted on training lines only."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["TextReducer", "neighbour_mean"]


class TextReducer:
    """PCA of line embeddings, whitened; module embeddings go through the same projection."""

    def __init__(self, lines: Sequence[np.ndarray], dim: int = 128, seed: int = 0) -> None:
        """Fit on the line embeddings of the training designs.

        Args:
            lines: one ``[n lines, d]`` array per training design.
            dim: output size (smaller if there are fewer lines or input dimensions).
            seed: for the subsample and the randomized solver.
        """
        from sklearn.decomposition import PCA

        rng = np.random.default_rng(seed)
        # The same few hosts occur many times; at most 400 lines per design keeps large
        # designs from dominating and the fit fast.
        sampled = np.concatenate(
            [
                x[np.sort(rng.choice(len(x), min(len(x), 400), replace=False))].astype(np.float32)
                for x in lines
                if len(x)
            ]
        )
        if len(sampled) > 40_000:
            sampled = sampled[rng.choice(len(sampled), 40_000, replace=False)]
        dim = min(dim, *sampled.shape)
        pca = PCA(dim, svd_solver="randomized", random_state=seed).fit(sampled)
        self.mean = pca.mean_.astype(np.float32)
        scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-8))
        self.components = (pca.components_ / scale[:, None]).astype(np.float32)

    @property
    def dim(self) -> int:
        """Output size."""
        return len(self.components)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Project ``[..., d]`` embeddings."""
        return ((x.astype(np.float32) - self.mean) @ self.components.T).astype(np.float32)

    def state(self) -> dict[str, Any]:
        """Arrays to store with a checkpoint."""
        return {"mean": self.mean, "components": self.components}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> TextReducer:
        """Inverse of :meth:`state`."""
        reducer = cls.__new__(cls)
        reducer.mean = np.asarray(state["mean"], dtype=np.float32)
        reducer.components = np.asarray(state["components"], dtype=np.float32)
        return reducer


def neighbour_mean(x: np.ndarray, radius: int = 3) -> np.ndarray:
    """Mean of up to ``radius`` lines before and after each line, without the line itself."""
    n = len(x)
    if n == 0:
        return x.copy()
    total = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype=np.float64)])
    first = np.maximum(0, np.arange(n) - radius)
    last = np.minimum(n, np.arange(n) + radius + 1)
    count = np.maximum(1, last - first - 1)
    return ((total[last] - total[first] - x) / count[:, None]).astype(np.float32)
