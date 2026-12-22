"""Argus: find hardware Trojans in Verilog RTL.

Subpackages:

* :mod:`argus.frontend` - Verilog loading, normalization and parsing (pyverilog AST).
* :mod:`argus.graph` - data-flow graph, FSM extraction and the Phase 1 dependency digraph.
* :mod:`argus.labels` - node labels for training (Phase 1 ``wl`` module).
* :mod:`argus.features` - node features (Phase 1 ``legacy`` 62-column set).
* :mod:`argus.scan` - end-to-end scan used by ``argus scan``.
"""

__version__ = "0.2.0.dev0"

__all__ = ["__version__"]
