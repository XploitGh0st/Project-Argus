"""Graph construction: data-flow graph, FSM extraction and the Phase 1 digraph.

    from argus.graph import build_cfg, build_dfg, merge_graphs
    dfg = build_dfg("out/ast.pkl")          # or a pyverilog Source node + top_module
    cfg = build_cfg("out/ast.pkl")
    digraph = merge_graphs(cfg.to_dict(), dfg.to_dict())

Modules (formerly the ``argus_dfg``, ``argus_cfg`` and ``argus_digraph`` packages):

* :mod:`argus.graph.analysis` - pyverilog dataflow analysis on an AST.
* :mod:`argus.graph.dfg` / :mod:`argus.graph.dfg_types` - data-flow graph (DFG 1.0).
* :mod:`argus.graph.fsm` / :mod:`argus.graph.fsm_types` - name-hinted FSM extraction (CFG 1.0).
* :mod:`argus.graph.merge_v1` / :mod:`argus.graph.digraph_v1_types` - Phase 1 digraph 1.0.
* :mod:`argus.graph.inputs` - loaders for the AST, CFG and DFG hand-off files.
"""

from argus.graph.dfg import build_dfg
from argus.graph.dfg_types import DFGResult
from argus.graph.digraph_v1_types import DigraphResult
from argus.graph.fsm import DEFAULT_FSM_HINTS, build_cfg
from argus.graph.fsm_types import CFGResult
from argus.graph.merge_v1 import merge_graphs

__all__ = [
    "DEFAULT_FSM_HINTS",
    "CFGResult",
    "DFGResult",
    "DigraphResult",
    "build_cfg",
    "build_dfg",
    "merge_graphs",
]
