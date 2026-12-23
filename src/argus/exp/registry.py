"""The models of the evaluation, by name.

A name is ``model`` or ``model/variant``. Variants of a network change one input
(:class:`argus.ml.tensors.GraphOptions`); ``/shuffled`` works with every model and trains on
permuted labels, as the leakage control.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Protocol

import numpy as np

from argus.exp.prepare import Prepared

__all__ = [
    "DESCRIPTIONS",
    "MODEL_VERSION",
    "SHUFFLED",
    "TEXT_VARIANTS",
    "VARIANTS",
    "Detector",
    "ModelSpec",
    "embedding_model",
    "make_model",
    "needs",
    "settings",
]

SHUFFLED = "shuffled"

#: Bump when the code of any model changes its predictions; finished runs are then repeated.
MODEL_VERSION = 1


class Detector(Protocol):
    """What the runner expects of a model."""

    def fit(self, train: Any, val: Any, texts: dict[str, Any] | None = None, seed: int = 0) -> Any:
        """Train on prepared samples."""

    def predict(self, p: Prepared, text: Any | None = None) -> np.ndarray:
        """One score per code line."""


@dataclass(frozen=True)
class ModelSpec:
    """What a model name stands for."""

    description: str
    text: bool = False
    network: Mapping[str, Any] | None = None


DESCRIPTIONS: dict[str, ModelSpec] = {
    "random": ModelSpec("Random ranking (chance level)"),
    "rarity": ModelSpec("FANCI-style rarity ranking"),
    "best-possible": ModelSpec("Upper limit: the true Trojan lines first"),
    "const-compare": ModelSpec("Hand-written rule: comparison with a wide constant"),
    "llm-prompt": ModelSpec("Prompted open LLM (zero-shot)"),
    "hgb-62": ModelSpec("HGB, 62 Phase 1 features (Phase 1 M1, exact labels)"),
    "rgcn-62": ModelSpec(
        "R-GCN, 62 Phase 1 features and edges (after Phase 1 M3, exact labels)",
        network={"use_text": False, "legacy_features": True, "control_dep": "v1"},
    ),
    "hgb-v2": ModelSpec("HGB, v2 graph features"),
    "text-hgb": ModelSpec("Text only: HGB on line embeddings", text=True),
    "fusion-hgb": ModelSpec("HGB on line embeddings and v2 graph features", text=True),
    "text-net": ModelSpec(
        "Text only: network over the line chain", text=True, network={"use_graph": False}
    ),
    "graph-rgcn": ModelSpec("Graph only: R-GCN, v2 graph", network={"use_text": False}),
    "graph-hgt": ModelSpec("Graph only: HGT, v2 graph", network={"use_text": False, "arch": "hgt"}),
    "fusion-rgcn": ModelSpec("Argus fusion R-GCN", text=True, network={}),
    "fusion-hgt": ModelSpec("Argus fusion HGT", text=True, network={"arch": "hgt"}),
}

VARIANTS: dict[str, dict[str, Any]] = {
    "no-cdep": {"control_dep": "none"},
    "cdep-v1": {"control_dep": "v1"},
    "no-rarity": {"rarity_v2": False},
    "no-struct": {"structural": False},
    "untyped": {"typed_edges": False},
    "no-messages": {"arch": "mlp"},
}

#: Variants of the models with text: the same model on the embeddings of a code language model.
TEXT_VARIANTS = {"verilog-coder": "verilog-coder-1.5b"}


def _parse(name: str) -> tuple[ModelSpec, dict[str, Any]]:
    base, *variants = name.split("/")
    if base not in DESCRIPTIONS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(DESCRIPTIONS)}")
    spec = DESCRIPTIONS[base]
    changes: dict[str, Any] = {}
    for variant in variants:
        if variant == SHUFFLED or (variant in TEXT_VARIANTS and spec.text):
            continue
        if variant not in VARIANTS or spec.network is None:
            raise ValueError(f"model {base!r} has no variant {variant!r}")
        changes.update(VARIANTS[variant])
    return spec, changes


def needs(name: str) -> bool:
    """Whether the model needs text embeddings; raises ``ValueError`` for an unknown name."""
    return _parse(name)[0].text


def embedding_model(name: str, default: str | None) -> str | None:
    """Which embeddings a model reads: those of its variant, else ``default``; None without text."""
    if not needs(name):
        return None
    chosen = [TEXT_VARIANTS[v] for v in name.split("/")[1:] if v in TEXT_VARIANTS]
    return chosen[-1] if chosen else default


def _train_config(name: str, train: Mapping[str, Any] | None) -> Any:
    from argus.ml.options import GraphOptions
    from argus.ml.train import TrainConfig

    spec, changes = _parse(name)
    values = {**(train or {}), **(spec.network or {}), **changes}
    inputs = {f.name for f in fields(GraphOptions)}
    options = GraphOptions(**{k: v for k, v in values.items() if k in inputs})
    config = TrainConfig(**{k: v for k, v in values.items() if k not in inputs})
    return replace(config, options=options)


def settings(name: str, train: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every setting of a network, defaults included; empty for the other models."""
    return asdict(_train_config(name, train)) if _parse(name)[0].network is not None else {}


def make_model(
    name: str, train: Mapping[str, Any] | None = None, llm_scores: str | None = None
) -> Detector:
    """Create an untrained model.

    Args:
        name: a key of :data:`DESCRIPTIONS`, optionally with variants.
        train: overrides of :class:`argus.ml.train.TrainConfig` for the networks.
        llm_scores: file with the prompted LLM's line scores (for ``llm-prompt``).
    """
    from argus.ml import baselines

    if _parse(name)[0].network is not None:
        from argus.ml.train import FusionModel

        return FusionModel(_train_config(name, train))
    base = name.split("/")[0]
    if base == "llm-prompt":
        if llm_scores is None:
            raise ValueError("llm-prompt needs the `llm_scores` file of the experiment config")
        return baselines.PrecomputedScores(llm_scores)
    simple: dict[str, Any] = {
        "random": baselines.RandomRanking,
        "rarity": baselines.RarityRanking,
        "best-possible": baselines.BestPossible,
        "const-compare": baselines.ConstantCompare,
        "hgb-62": lambda: baselines.NodeBoosting("legacy"),
        "hgb-v2": lambda: baselines.NodeBoosting("v2"),
        "text-hgb": baselines.LineBoosting,
        "fusion-hgb": lambda: baselines.LineBoosting(use_graph=True),
    }
    return simple[base]()
