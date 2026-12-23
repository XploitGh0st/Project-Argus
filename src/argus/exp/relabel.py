"""E1: the Phase 1 models with exact labels, next to the Phase 1 labels (plan WP3).

Protocol of Phase 1 (``scripts/v1/evaluate_lofo.py``), kept as it was: leave one Trust-Hub
family out, train on infected designs only, all positive nodes plus 20 negatives per positive,
families weighted equally, the same hyperparameters. What changes:

* labels: ``wl`` (Phase 1, structural difference after three WL rounds) or ``diff`` (exact, from
  the source diff), for training; every model is tested against both;
* five seeds instead of one;
* metrics per design, not per pooled family, plus design-level scores (clean versions are the
  negatives) and line-level scores;
* a control with shuffled training labels, as in Phase 1.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from argus.cache import cache_key, cache_root
from argus.dataset import Sample
from argus.exp.metrics import DesignRecord, DesignResult
from argus.exp.prepare import line_arrays, line_pairs
from argus.graph.digraph import GraphConfig, build_graph

__all__ = [
    "LABELS",
    "MODELS",
    "RelabeledDesign",
    "evaluate_fold",
    "prepare_design",
    "prepare_pairs",
]

#: Names of Phase 1.
MODELS = {
    "B0": "Decision tree, depth 3",
    "M1": "HGB (Phase 1 primary)",
    "M2": "HGB without control features",
    "M3": "Typed R-GCN",
    "M4": "R-GCN with one relation",
    "M5": "Mean of M1 and M3",
    "M1-shuffled": "M1 on shuffled labels (control)",
}
LABELS = ("wl", "diff")
_VERSION = 1
_RELATION = {
    "data": 0, "cond": 0, "register": 0, "control_dep_v1": 1, "fsm_trans": 2,
}  # fmt: skip


@dataclass(frozen=True)
class RelabeledDesign:
    """Phase 1 features and edges of one design with both label sets."""

    id: str
    family: str
    base: str
    is_trojan: bool
    x: np.ndarray
    names: tuple[str, ...]
    edge_index: np.ndarray
    edge_type: np.ndarray
    y_diff: np.ndarray
    y_wl: np.ndarray
    pair_node: np.ndarray
    pair_line: np.ndarray
    ranked: np.ndarray
    y_line: np.ndarray

    def labels(self, kind: str) -> np.ndarray:
        """Node labels of one kind."""
        return self.y_wl if kind == "wl" else self.y_diff

    def record(self, scores: np.ndarray, top_k: int = 5) -> DesignRecord:
        """Design and line metrics of node scores."""
        line_scores = np.zeros(len(self.y_line))
        np.maximum.at(line_scores, self.pair_line, scores[self.pair_node])
        return DesignRecord.of(
            DesignResult(
                self.id, self.base, self.is_trojan,
                line_scores[self.ranked], self.y_line[self.ranked], self.family,
            ),
            top_k,
        )  # fmt: skip


def prepare_design(
    sample: Sample, clean: Sample | None, config: GraphConfig | None = None
) -> RelabeledDesign:
    """Features and labels of a design (cached). ``clean`` is needed for the WL labels.

    The default graph keeps tables unrolled, as Phase 1 did.
    """
    from argus.features.v2 import legacy_matrix
    from argus.labels.diff import node_labels, wl_node_labels
    from argus.trusthub import GRAPH_VERSION

    config = config or GraphConfig(collapse_tables_from=None)
    sources = dict(sample.files)
    if clean is not None:
        sources.update({f"clean/{name}": text for name, text in clean.files.items()})
    key = cache_key(
        sources,
        {
            "version": _VERSION, "graph": GRAPH_VERSION, "config": vars(config), "top": sample.top,
            "labels": {k: list(v) for k, v in sample.trojan_lines.items()},
        },
    )  # fmt: skip
    path = cache_root() / "relabel" / f"{key}.npz"
    if not path.is_file():
        graph = build_graph(dict(sample.files), sample.top, config=config)
        x, names = legacy_matrix(graph)
        y_wl = np.zeros(len(graph.nodes), dtype=np.int8)
        if sample.is_trojan:
            if clean is None:
                raise ValueError(f"{sample.id}: WL labels need the clean version")
            clean_graph = build_graph(dict(clean.files), clean.top, config=config)
            y_wl = wl_node_labels(clean_graph, graph)
        lines, ranked, y_line = line_arrays(sample)
        pair_node, pair_line = line_pairs(graph, lines)
        index = {node.id: i for i, node in enumerate(graph.nodes)}
        edges = [
            (index[e.src], index[e.dst], _RELATION[e.kind])
            for e in graph.edges
            if e.kind in _RELATION
        ]
        table = np.array(edges, dtype=np.int32).reshape(-1, 3)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(
            temporary, x=x.astype(np.float32), names=np.array(names), edge_index=table[:, :2].T,
            edge_type=table[:, 2], y_diff=node_labels(graph, sample.trojan_lines), y_wl=y_wl,
            pair_node=pair_node, pair_line=pair_line, ranked=ranked, y_line=y_line,
        )  # fmt: skip
        os.replace(temporary, path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files if name != "names"}
        names = [str(n) for n in data["names"]]
    return RelabeledDesign(
        sample.id, sample.family, sample.base, sample.is_trojan, names=tuple(names), **arrays
    )


def _warm(job: tuple[Sample, Sample | None, GraphConfig]) -> None:
    prepare_design(*job)


def prepare_pairs(
    samples: Sequence[Sample], config: GraphConfig, jobs: int = 3
) -> list[RelabeledDesign]:
    """Prepare Trust-Hub samples; the clean partner is the clean sample of the same base."""
    clean = {s.base: s for s in samples if not s.is_trojan}
    work = [(s, clean.get(s.base), config) for s in samples]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(_warm, work))
    return [prepare_design(*job) for job in work]


# ------------------------------------------------------------------------------ models
class _Rgcn:
    """Phase 1's two-layer R-GCN (hidden size 32, 50 epochs, first 3 designs per family)."""

    def __init__(self, n_relations: int, seed: int, device: str) -> None:
        self.n_relations = n_relations
        self.seed = seed
        self.device = device

    def _graph(self, d: RelabeledDesign) -> tuple[Any, Any, Any]:
        import torch

        kind = d.edge_type if self.n_relations > 1 else np.zeros_like(d.edge_type)
        return (
            torch.as_tensor(d.x, device=self.device),
            torch.as_tensor(d.edge_index.astype(np.int64), device=self.device),
            torch.as_tensor(kind.astype(np.int64), device=self.device),
        )

    def _forward(self, x: Any, edges: Any, kind: Any, training: bool) -> Any:
        from torch.nn import functional as F

        hidden = F.relu(self.layers[0](x, edges, kind))
        return self.layers[1](F.dropout(hidden, 0.2, training), edges, kind)

    def fit(self, designs: Sequence[RelabeledDesign], labels: str, pos_weight: float) -> _Rgcn:
        import torch
        from torch_geometric.nn import RGCNConv

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.layers = torch.nn.ModuleList(
            [
                RGCNConv(designs[0].x.shape[1], 32, num_relations=self.n_relations),
                RGCNConv(32, 2, num_relations=self.n_relations),
            ]
        ).to(self.device)
        optimizer = torch.optim.Adam(self.layers.parameters(), lr=0.01)
        loss_function = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, pos_weight], dtype=torch.float32, device=self.device)
        )
        graphs = [
            (
                *self._graph(d),
                torch.as_tensor(d.labels(labels).astype(np.int64), device=self.device),
            )
            for d in designs
            if d.edge_index.shape[1]
        ]
        for _ in range(50):
            optimizer.zero_grad()
            for x, edges, kind, y in graphs:
                loss = loss_function(self._forward(x, edges, kind, True), y) / len(graphs)
                loss.backward()
            optimizer.step()
        return self

    def predict(self, d: RelabeledDesign) -> np.ndarray:
        import torch

        with torch.no_grad():
            logits = self._forward(*self._graph(d), False)
            return torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()


def evaluate_fold(
    designs: Sequence[RelabeledDesign], held_out: str, labels: str, seed: int, device: str = "cpu"
) -> dict[str, dict[str, np.ndarray]]:
    """Train every Phase 1 model without one family.

    Args:
        designs: all prepared designs.
        held_out: the family left out of training.
        labels: ``wl`` or ``diff``, for training.
        seed: sampling and model seed.
        device: for the R-GCNs.

    Returns:
        ``{model: {design id: node scores}}`` for the designs of the held-out family.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier

    train = [d for d in designs if d.family != held_out and d.is_trojan and d.labels(labels).any()]
    test = [d for d in designs if d.family == held_out]
    rng = np.random.RandomState(seed)
    x_parts, y_parts, families = [], [], []
    for d in train:
        y = d.labels(labels)
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(negative) > 20 * len(positive):
            negative = rng.choice(negative, size=20 * len(positive), replace=False)
        chosen = np.concatenate([positive, negative])
        rng.shuffle(chosen)
        x_parts.append(d.x[chosen])
        y_parts.append(y[chosen])
        families += [d.family] * len(chosen)
    x, y = np.concatenate(x_parts), np.concatenate(y_parts)
    size = {f: families.count(f) for f in set(families)}
    weight = np.array([1.0 / size[f] for f in families])
    weight = weight / weight.sum() * len(weight)
    names = train[0].names
    plain = [i for i, name in enumerate(names) if "ctrl" not in name]

    def boosting() -> Any:
        return HistGradientBoostingClassifier(
            max_iter=200, l2_regularization=1.0, random_state=seed
        )

    tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=seed)
    tree.fit(x, y, sample_weight=weight)
    m1 = boosting().fit(x, y, sample_weight=weight)
    m2 = boosting().fit(x[:, plain], y, sample_weight=weight)
    control = boosting().fit(x, rng.permutation(y), sample_weight=weight)
    first = []
    for family in sorted({d.family for d in train}):
        first += [d for d in train if d.family == family][:3]
    pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))
    m3 = _Rgcn(3, seed, device).fit(first, labels, pos_weight)
    m4 = _Rgcn(1, seed, device).fit(first, labels, pos_weight)
    out: dict[str, dict[str, np.ndarray]] = {name: {} for name in MODELS}
    for d in test:
        out["B0"][d.id] = tree.predict_proba(d.x)[:, 1]
        out["M1"][d.id] = m1.predict_proba(d.x)[:, 1]
        out["M2"][d.id] = m2.predict_proba(d.x[:, plain])[:, 1]
        out["M1-shuffled"][d.id] = control.predict_proba(d.x)[:, 1]
        out["M3"][d.id] = m3.predict(d)
        out["M4"][d.id] = m4.predict(d)
        out["M5"][d.id] = 0.5 * out["M1"][d.id] + 0.5 * out["M3"][d.id]
    return out
