"""Prepared samples to tensors for the graph networks.

Besides the graph's own nodes, every code line gets a *line node*. It carries the line's text
embedding and is connected to the graph nodes on that line (``on_line``) and to the next line
(``next_line``). Line nodes give lines without any graph node (``begin``, port lists, ...) a
score, and let text and graph exchange information. In a graph-only model they have no text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from argus.exp.prepare import Prepared
from argus.graph.digraph import EDGE_KINDS

__all__ = ["RELATIONS", "Batch", "FeatureScaler", "GraphOptions", "TextTable", "collate"]

#: Relations of the network; each also exists reversed (index + ``len(RELATIONS)``).
RELATIONS = ("data", "cond", "register", "control_dep", "fsm_trans", "on_line", "next_line")


@dataclass(frozen=True)
class GraphOptions:
    """Which inputs a model variant sees (the ablation flags).

    Attributes:
        use_text: line and module embeddings.
        use_graph: graph edges and node features; without them only line nodes remain.
        control_dep: ``"v2"``, ``"v1"`` or ``"none"``.
        rarity_v2: the columns with ``rarity2`` in their name.
        structural: the ``struct_*`` columns.
        typed_edges: ``False`` merges all graph relations into one.
        legacy_features: use the 62 Phase 1 columns instead of the v2 columns.
    """

    use_text: bool = True
    use_graph: bool = True
    control_dep: str = "v2"
    rarity_v2: bool = True
    structural: bool = True
    typed_edges: bool = True
    legacy_features: bool = False

    def __post_init__(self) -> None:
        if self.control_dep not in ("v2", "v1", "none"):
            raise ValueError(f"control_dep must be v2, v1 or none, not {self.control_dep!r}")
        if not (self.use_text or self.use_graph):
            raise ValueError("a model needs text, graph or both")

    def matrix(self, p: Prepared) -> np.ndarray:
        """Node features of a sample under these options."""
        if self.legacy_features:
            return p.x_legacy
        keep = [
            i
            for i, name in enumerate(p.names_v2)
            if (self.rarity_v2 or "rarity2" not in name)
            and (self.structural or not name.startswith("struct_"))
            and (not name.startswith("cdep_") or name.startswith(f"cdep_{self.control_dep}_"))
        ]
        return p.x_v2[:, keep]

    def edges(self, p: Prepared) -> tuple[np.ndarray, np.ndarray]:
        """``(edge_index, relation)`` of the graph edges under these options."""
        relation = np.full(len(EDGE_KINDS), -1, dtype=np.int64)
        for name in ("data", "cond", "register", "fsm_trans"):
            relation[EDGE_KINDS.index(name)] = RELATIONS.index(name)
        if self.control_dep != "none":
            kind = "control_dep" if self.control_dep == "v2" else "control_dep_v1"
            relation[EDGE_KINDS.index(kind)] = RELATIONS.index("control_dep")
        mapped = relation[p.edge_kind]
        keep = mapped >= 0
        if not self.typed_edges:
            mapped = np.zeros_like(mapped)
        return p.edge_index[:, keep], mapped[keep]


class FeatureScaler:
    """Signed log compression, then standardization fitted on training nodes only."""

    def __init__(self, matrices: Sequence[np.ndarray]) -> None:
        stacked = self._squash(np.concatenate(matrices))
        self.mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        self.std = np.where(std > 1e-6, std, 1.0)

    @staticmethod
    def _squash(x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x.astype(np.float32), posinf=0.0, neginf=0.0)
        return np.sign(x) * np.log1p(np.abs(x))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Scale a matrix; values are clipped to +-8 standard deviations."""
        return np.clip((self._squash(x) - self.mean) / self.std, -8, 8).astype(np.float32)


@dataclass(frozen=True)
class TextTable:
    """Text inputs of one sample after dimension reduction."""

    lines: np.ndarray  # [n code lines, d]
    module: np.ndarray  # [d]


@dataclass
class Batch:
    """Disjoint union of samples. Node order per sample: graph nodes, then line nodes."""

    x: torch.Tensor  # scaled node features; zero for line nodes
    is_line: torch.Tensor  # bool per node
    text: torch.Tensor | None  # [lines in batch, d]
    module: torch.Tensor | None  # [samples in batch, d]
    line_of: torch.Tensor  # row of `text` per node, -1 = no line
    sample_of: torch.Tensor  # sample index per node
    edge_index: torch.Tensor
    relation: torch.Tensor
    y: torch.Tensor  # node labels; for line nodes the line label
    pair_node: torch.Tensor  # node (graph or line node) ...
    pair_line: torch.Tensor  # ... and the batch-wide code line it scores
    ranked: torch.Tensor  # bool per code line
    y_line: torch.Tensor
    line_sample: torch.Tensor  # sample index per code line
    y_design: torch.Tensor

    def to(self, device: torch.device | str) -> Batch:
        """Move every tensor."""
        moved = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in vars(self).items()
        }
        return Batch(**moved)


def collate(
    samples: Sequence[Prepared],
    options: GraphOptions,
    scaler: FeatureScaler,
    texts: Sequence[TextTable] | None,
) -> Batch:
    """Build one batch.

    Args:
        samples: prepared samples.
        options: the model variant's inputs.
        scaler: fitted on the training nodes under the same options.
        texts: one table per sample; required when ``options.use_text``.
    """
    if options.use_text and texts is None:
        raise ValueError("this variant uses text; pass one TextTable per sample")
    on_line, next_line = RELATIONS.index("on_line"), RELATIONS.index("next_line")
    parts: dict[str, list[np.ndarray]] = {name: [] for name in (
        "x", "is_line", "line_of", "sample_of", "edge_index", "relation", "y",
        "pair_node", "pair_line", "ranked", "y_line", "line_sample",
    )}  # fmt: skip
    node_offset = line_offset = 0
    for i, p in enumerate(samples):
        features = scaler(options.matrix(p))
        n_graph = p.n_nodes if options.use_graph else 0
        n_lines = len(p.lines)
        line_nodes = np.arange(n_graph, n_graph + n_lines)
        line_of = np.full(n_graph + n_lines, -1, dtype=np.int64)
        edges, relations = [], []
        if options.use_graph:
            line_of[p.pair_node[::-1]] = p.pair_line[::-1]  # first line of a table node wins
            graph_edges, relation = options.edges(p)
            edges += [graph_edges, np.stack([p.pair_node, n_graph + p.pair_line])]
            relations += [relation, np.full(len(p.pair_node), on_line)]
        line_of[line_nodes] = np.arange(n_lines)
        edges.append(np.stack([line_nodes[:-1], line_nodes[1:]]))
        relations.append(np.full(max(0, n_lines - 1), next_line))
        pair_node = [line_nodes, p.pair_node] if options.use_graph else [line_nodes]
        pair_line = [np.arange(n_lines), p.pair_line] if options.use_graph else [np.arange(n_lines)]
        parts["x"].append(
            np.concatenate(
                [features[:n_graph], np.zeros((n_lines, features.shape[1]), dtype=np.float32)]
            )
        )
        parts["is_line"].append(np.arange(n_graph + n_lines) >= n_graph)
        parts["line_of"].append(np.where(line_of >= 0, line_of + line_offset, -1))
        parts["sample_of"].append(np.full(n_graph + n_lines, i))
        parts["edge_index"].append(np.concatenate(edges, axis=1) + node_offset)
        parts["relation"].append(np.concatenate(relations))
        parts["y"].append(np.concatenate([p.y_node[:n_graph], p.y_line]))
        parts["pair_node"].append(np.concatenate(pair_node) + node_offset)
        parts["pair_line"].append(np.concatenate(pair_line) + line_offset)
        parts["ranked"].append(p.ranked)
        parts["y_line"].append(p.y_line)
        parts["line_sample"].append(np.full(n_lines, i))
        node_offset += n_graph + n_lines
        line_offset += n_lines

    def tensor(name: str, dtype: torch.dtype, axis: int = 0) -> torch.Tensor:
        return torch.as_tensor(np.concatenate(parts[name], axis=axis), dtype=dtype)

    use_text = options.use_text and texts is not None
    return Batch(
        x=tensor("x", torch.float32),
        is_line=tensor("is_line", torch.bool),
        text=(
            torch.as_tensor(np.concatenate([t.lines for t in texts]), dtype=torch.float32)
            if use_text and texts is not None
            else None
        ),
        module=(
            torch.as_tensor(np.stack([t.module for t in texts]), dtype=torch.float32)
            if use_text and texts is not None
            else None
        ),
        line_of=tensor("line_of", torch.long),
        sample_of=tensor("sample_of", torch.long),
        edge_index=tensor("edge_index", torch.long, axis=1),
        relation=tensor("relation", torch.long),
        y=tensor("y", torch.float32),
        pair_node=tensor("pair_node", torch.long),
        pair_line=tensor("pair_line", torch.long),
        ranked=tensor("ranked", torch.bool),
        y_line=tensor("y_line", torch.float32),
        line_sample=tensor("line_sample", torch.long),
        y_design=torch.tensor([float(p.sample.is_trojan) for p in samples]),
    )
