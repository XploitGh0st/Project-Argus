"""Which inputs a model variant sees. Kept apart from the tensors so that it needs no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from argus.exp.prepare import Prepared
from argus.graph.digraph import EDGE_KINDS

__all__ = ["RELATIONS", "GraphOptions"]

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
