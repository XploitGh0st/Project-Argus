"""Turn a :class:`~argus.dataset.Sample` into the arrays every model uses, with a disk cache.

Lines, not nodes, are what Argus reports, so a prepared sample links the two: ``pair_node`` /
``pair_line`` list which graph nodes sit on which code line. ``ranked`` marks the lines that
line-level metrics rank: lines with at least one identifier or number. Lines such as ``end`` or
``);`` carry no information of their own and would only add noise to a ranking.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from argus.cache import cache_key, cache_root
from argus.dataset import Sample, code_lines
from argus.frontend.normalize import KEYWORDS, blank_comments, tokenize
from argus.graph.digraph import EDGE_KINDS, Digraph, GraphConfig, build_graph

__all__ = [
    "PREPARE_VERSION",
    "Prepared",
    "line_arrays",
    "line_pairs",
    "prepare",
    "prepare_all",
    "prepare_graph",
]

#: Bump when the arrays of an unchanged sample change.
PREPARE_VERSION = 2


@dataclass(frozen=True)
class Prepared:
    """Model-ready arrays of one sample.

    Attributes:
        sample: the sample itself.
        x_legacy: the 62 Phase 1 features per node.
        x_v2: the v2 features per node (names in ``names_v2``).
        edge_index: ``[2, m]`` source and target node indices.
        edge_kind: index into :data:`argus.graph.digraph.EDGE_KINDS` per edge.
        pair_node, pair_line: node-to-line incidence (a table node covers several lines).
        y_node: exact node labels.
        lines: ``(file, line)`` of every code line.
        ranked: which lines take part in line-level metrics.
        y_line: exact line labels.
    """

    sample: Sample
    x_legacy: np.ndarray
    x_v2: np.ndarray
    names_legacy: tuple[str, ...]
    names_v2: tuple[str, ...]
    edge_index: np.ndarray
    edge_kind: np.ndarray
    pair_node: np.ndarray
    pair_line: np.ndarray
    y_node: np.ndarray
    lines: tuple[tuple[str, int], ...]
    ranked: np.ndarray
    y_line: np.ndarray

    @property
    def n_nodes(self) -> int:
        """Number of graph nodes."""
        return len(self.x_v2)

    @property
    def has_node(self) -> np.ndarray:
        """Which code lines carry a graph node."""
        out = np.zeros(len(self.lines), dtype=bool)
        out[self.pair_line] = True
        return out

    def line_scores(self, node_scores: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Score of a line = largest score among its nodes; ``fill`` for lines without nodes."""
        out = np.full(len(self.lines), -np.inf, dtype=np.float64)
        np.maximum.at(
            out, self.pair_line, np.asarray(node_scores, dtype=np.float64)[self.pair_node]
        )
        out[np.isneginf(out)] = fill
        return out


def line_arrays(sample: Sample) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]:
    """Code lines of a sample, which of them are ranked, and their exact labels."""
    lines = code_lines(sample.files)
    texts = {
        name: blank_comments(text.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
        for name, text in sample.files.items()
    }
    ranked = np.array(
        [
            any(
                t.kind == "number" or (t.kind == "ident" and t.text not in KEYWORDS)
                for t in tokenize(texts[name][number - 1])
            )
            for name, number in lines
        ],
        dtype=bool,
    )
    trojan = {(name, n) for name, numbers in sample.trojan_lines.items() for n in numbers}
    y_line = np.array([key in trojan for key in lines], dtype=np.int8)
    return lines, ranked, y_line


def line_pairs(graph: Digraph, lines: Sequence[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Node-to-line incidence: node index and index into ``lines`` of every pair."""
    position = {key: i for i, key in enumerate(lines)}
    pair_node: list[int] = []
    pair_line: list[int] = []
    for i, node in enumerate(graph.nodes):
        if node.file is None or node.line is None:
            continue
        name = graph.files[node.file]
        for number in range(node.line, (node.line_end or node.line) + 1):
            j = position.get((name, number))
            if j is not None:
                pair_node.append(i)
                pair_line.append(j)
    return np.array(pair_node, dtype=np.int32), np.array(pair_line, dtype=np.int32)


def prepare_graph(sample: Sample, graph: Digraph) -> Prepared:
    """Compute the arrays of ``sample`` from its graph (no cache)."""
    from argus.features.v2 import legacy_matrix, node_matrix
    from argus.labels.diff import node_labels

    lines, ranked, y_line = line_arrays(sample)
    pair_node, pair_line = line_pairs(graph, lines)
    index = {node.id: i for i, node in enumerate(graph.nodes)}
    edges = np.array([[index[e.src], index[e.dst]] for e in graph.edges], dtype=np.int32)
    x_legacy, names_legacy = legacy_matrix(graph)
    x_v2, names_v2 = node_matrix(graph)
    return Prepared(
        sample=sample,
        x_legacy=np.asarray(x_legacy, dtype=np.float32),
        x_v2=np.asarray(x_v2, dtype=np.float32),
        names_legacy=tuple(names_legacy),
        names_v2=tuple(names_v2),
        edge_index=edges.reshape(-1, 2).T,
        edge_kind=np.array([EDGE_KINDS.index(e.kind) for e in graph.edges], dtype=np.int8),
        pair_node=pair_node,
        pair_line=pair_line,
        y_node=node_labels(graph, sample.trojan_lines).astype(np.int8),
        lines=tuple(lines),
        ranked=ranked,
        y_line=y_line,
    )


_ARRAYS = ("x_legacy", "x_v2", "edge_index", "edge_kind", "pair_node", "pair_line", "y_node")


def prepare(sample: Sample, config: GraphConfig | None = None) -> Prepared:
    """:func:`prepare_graph` with a cache keyed by source text, labels and graph options."""
    from argus.trusthub import GRAPH_VERSION

    config = config or GraphConfig()
    key = cache_key(
        sample.files,
        {
            "top": sample.top,
            "graph": GRAPH_VERSION,
            "prepare": PREPARE_VERSION,
            "config": vars(config),
            "labels": {k: list(v) for k, v in sample.trojan_lines.items()},
        },
    )
    path = cache_root() / "prepared" / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            lines, ranked, y_line = line_arrays(sample)
            return Prepared(
                sample=sample,
                names_legacy=tuple(str(n) for n in data["names_legacy"]),
                names_v2=tuple(str(n) for n in data["names_v2"]),
                lines=tuple(lines),
                ranked=ranked,
                y_line=y_line,
                **{name: data[name] for name in _ARRAYS},
            )
    prepared = prepare_graph(sample, build_graph(dict(sample.files), sample.top, config=config))
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        names_legacy=np.array(prepared.names_legacy),
        names_v2=np.array(prepared.names_v2),
        **{name: getattr(prepared, name) for name in _ARRAYS},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(buffer.getvalue())
    os.replace(temporary, path)
    return prepared


def _warm(sample: Sample) -> str | None:
    try:
        prepare(sample)
    except MemoryError:
        raise  # a full machine must stop the run, not shrink the test set
    except Exception as exc:  # noqa: BLE001 - reported per sample by prepare_all
        return f"{type(exc).__name__}: {exc}"[:300]
    return None


def prepare_all(
    samples: Iterable[Sample], jobs: int | None = None
) -> tuple[list[Prepared], dict[str, str]]:
    """Prepare many samples in parallel.

    Returns:
        The prepared samples in input order, and ``{sample id: error}`` for the failures.

    Raises:
        MemoryError: a design did not fit; use fewer ``jobs`` (an AES design needs about 1 GB).
    """
    samples = list(samples)
    jobs = jobs or min(3, os.cpu_count() or 1)
    if jobs > 1 and len(samples) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            errors: Sequence[str | None] = list(pool.map(_warm, samples, chunksize=4))
    else:
        errors = [_warm(s) for s in samples]
    failed = {s.id: e for s, e in zip(samples, errors, strict=True) if e is not None}
    return [prepare(s) for s in samples if s.id not in failed], failed
