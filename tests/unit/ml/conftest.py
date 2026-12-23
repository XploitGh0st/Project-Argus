"""Synthetic prepared samples: a planted signal in features, edges and text."""

from types import SimpleNamespace

import numpy as np
import pytest

from argus.dataset import Sample
from argus.exp.prepare import Prepared

N_LINES = 30
KINDS = 6


def make_prepared(i, trojan, rng):
    text = "\n".join(f"assign s{j} = s{j + 1};" for j in range(N_LINES))
    trojan_lines = tuple(range(10, 13)) if trojan else ()
    sample = Sample(
        id=f"d{i}{'t' if trojan else 'c'}", dataset="generated", base=f"b{i}", family="f",
        files={"a.v": text}, is_trojan=trojan, trojan_lines={"a.v": trojan_lines} if trojan else {},
        trojan_type="T1" if trojan else None,
    )  # fmt: skip
    n = 2 * (N_LINES - 2)  # the last two lines have no node
    pair_line = np.repeat(np.arange(N_LINES - 2), 2).astype(np.int32)
    y_line = np.zeros(N_LINES, dtype=np.int8)
    y_line[[k - 1 for k in trojan_lines]] = 1
    y_node = y_line[pair_line]
    x = rng.normal(size=(n, 6)).astype(np.float32)
    x[:, 4] += 2.0 * y_node
    edges = np.stack([np.arange(n - 1), np.arange(1, n)]).astype(np.int32)
    return Prepared(
        sample=sample, x_legacy=x[:, :3], x_v2=x, names_legacy=("a", "b", "c"),
        names_v2=("a", "b", "cdep_v2_in", "struct_x", "rarity2_true", "d"),
        edge_index=edges, edge_kind=(np.arange(n - 1) % KINDS).astype(np.int8),
        pair_node=np.arange(n, dtype=np.int32), pair_line=pair_line, y_node=y_node,
        lines=tuple(("a.v", j + 1) for j in range(N_LINES)), ranked=np.ones(N_LINES, dtype=bool),
        y_line=y_line,
    )  # fmt: skip


@pytest.fixture(scope="session")
def designs():
    rng = np.random.default_rng(0)
    return [make_prepared(i, t, rng) for i in range(24) for t in (False, True)]


@pytest.fixture(scope="session")
def texts(designs):
    rng = np.random.default_rng(1)
    out = {}
    for p in designs:
        lines = rng.normal(size=(len(p.lines), 16)).astype(np.float16)
        lines[:, 0] += 2 * p.y_line
        out[p.sample.id] = SimpleNamespace(lines=lines, module=lines.mean(axis=0))
    return out
