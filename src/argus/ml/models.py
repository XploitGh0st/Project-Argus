"""Graph networks for Trojan localization: a relational GCN and a heterogeneous transformer."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from argus.ml.tensors import RELATIONS, Batch

__all__ = ["FusionNet", "RelationalAttention", "RelationalConv", "line_logits"]

_N_RELATIONS = 2 * len(RELATIONS)  # forward and reverse


class RelationalConv(nn.Module):
    """R-GCN layer with basis decomposition (Schlichtkrull et al., 2018).

    Computes ``W0 h_i + sum_r 1/|N_r(i)| sum_{j in N_r(i)} W_r h_j`` with
    ``W_r = sum_b a_rb V_b``, in one pass over all edges.
    """

    def __init__(self, dim: int, n_relations: int = _N_RELATIONS, n_bases: int = 6) -> None:
        super().__init__()
        self.n_relations = n_relations
        self.bases = nn.Linear(dim, dim * n_bases, bias=False)
        self.coefficients = nn.Parameter(torch.empty(n_relations, n_bases))
        nn.init.xavier_uniform_(self.coefficients)
        self.own = nn.Linear(dim, dim)
        self.n_bases = n_bases

    def forward(self, h: torch.Tensor, edges: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        """One round of message passing."""
        source, target = edges
        n, dim = h.shape
        slot = target * self.n_relations + relation
        degree = torch.zeros(n * self.n_relations, device=h.device).index_add_(
            0, slot, torch.ones_like(slot, dtype=h.dtype)
        )
        weight = self.coefficients[relation] / degree[slot].unsqueeze(1)
        messages = self.bases(h).view(n, self.n_bases, dim)[source]
        messages = torch.einsum("eb,ebd->ed", weight, messages)
        out = self.own(h)
        return out.index_add(0, target, messages.to(out.dtype))


class RelationalAttention(nn.Module):
    """Attention over typed edges (after the heterogeneous graph transformer, Hu et al., 2020).

    All nodes share one node type, so queries, keys and values are shared and each relation has
    its own key and value offsets and prior weight.
    """

    def __init__(self, dim: int, n_relations: int = _N_RELATIONS, heads: int = 4) -> None:
        super().__init__()
        self.heads, self.size = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.key_offset = nn.Embedding(n_relations, dim)
        self.value_offset = nn.Embedding(n_relations, dim)
        self.prior = nn.Embedding(n_relations, heads)
        nn.init.zeros_(self.prior.weight)
        self.own = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, edges: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        """One round of attention."""
        source, target = edges
        shape = (-1, self.heads, self.size)
        query = self.query(h)[target].view(shape)
        key = (self.key(h)[source] + self.key_offset(relation)).view(shape)
        value = (self.value(h)[source] + self.value_offset(relation)).view(shape)
        score = (query * key).sum(-1) / self.size**0.5 + self.prior(relation)
        index = target.unsqueeze(1).expand_as(score)
        largest = torch.full((len(h), self.heads), -torch.inf, device=h.device, dtype=score.dtype)
        largest = largest.scatter_reduce(0, index, score.detach(), reduce="amax")
        weight = (score - largest[target]).exp()
        total = torch.zeros_like(largest).scatter_add(0, index, weight)
        weight = weight / total[target].clamp_min(1e-9)
        messages = (value * weight.unsqueeze(-1)).flatten(1)
        gathered = torch.zeros_like(h).index_add(0, target, messages.to(h.dtype))
        return self.own(h) + self.out(gathered)


class FusionNet(nn.Module):
    """Node classifier over graph nodes and line nodes; returns one logit per node.

    Input of a node: its scaled graph features, plus linear projections of the text embedding
    of its line and of the design's module embedding. A node without a line gets a learned
    "no line" vector instead.

    Args:
        n_features: graph features per node.
        text_dim: size of the text embeddings; 0 for a model without text.
        arch: ``"rgcn"``, ``"hgt"`` or ``"mlp"`` (no message passing).
        dim: hidden size.
        layers: message-passing rounds.
        dropout: dropout rate on inputs and hidden states.
    """

    def __init__(
        self,
        n_features: int,
        text_dim: int = 0,
        arch: str = "rgcn",
        dim: int = 128,
        layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if arch not in ("rgcn", "hgt", "mlp"):
            raise ValueError(f"unknown architecture {arch!r}")
        self.features = nn.Linear(n_features, dim)
        self.line_token = nn.Parameter(torch.zeros(dim))
        self.text = nn.Linear(text_dim, dim) if text_dim else None
        self.module = nn.Linear(text_dim, dim) if text_dim else None
        self.no_line = nn.Parameter(torch.zeros(dim))
        layer = {"rgcn": RelationalConv, "hgt": RelationalAttention}.get(arch)
        self.convs = nn.ModuleList(
            layer(dim) if layer else nn.Linear(dim, dim) for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers + 1))
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.arch = arch

    def forward(self, batch: Batch) -> torch.Tensor:
        """Logits, one per node of the batch."""
        h = self.features(batch.x) + batch.is_line.unsqueeze(1) * self.line_token
        if self.text is not None and self.module is not None:
            if batch.text is None or batch.module is None:
                raise ValueError("the model expects text embeddings")
            has_line = batch.line_of >= 0
            text = self.text(batch.text)[batch.line_of.clamp_min(0)]
            h = h + torch.where(has_line.unsqueeze(1), text, self.no_line)
            h = h + self.module(batch.module)[batch.sample_of]
        first = h = F.dropout(F.gelu(self.norms[0](h)), self.dropout, self.training)
        edges = torch.cat([batch.edge_index, batch.edge_index.flip(0)], dim=1)
        relation = torch.cat([batch.relation, batch.relation + len(RELATIONS)])
        for conv, norm in zip(self.convs, self.norms[1:], strict=True):
            step = conv(h) if self.arch == "mlp" else conv(h, edges, relation)
            h = h + F.dropout(F.gelu(norm(step)), self.dropout, self.training)
        # In bfloat16 many lines would get exactly the same logit, and ties count as misses.
        with torch.autocast(h.device.type, enabled=False):
            return self.head(torch.cat([h, first], dim=1).float()).squeeze(1)


def line_logits(batch: Batch, logits: torch.Tensor) -> torch.Tensor:
    """Logit of each code line: the largest logit among its graph nodes and its line node."""
    out = torch.full((len(batch.y_line),), -torch.inf, device=logits.device, dtype=logits.dtype)
    return out.scatter_reduce(0, batch.pair_line, logits[batch.pair_node], reduce="amax")
