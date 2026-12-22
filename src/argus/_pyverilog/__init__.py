"""Runtime patches for pyverilog.

Importing this package does **not** patch pyverilog. Call :func:`ensure_patched` before
running pyverilog's parser or dataflow analysis; the parser and analysis entry points
(:func:`argus.frontend.parse_verilog_text`, :func:`argus.graph.analysis.analyze_ast`)
already do.
"""

from __future__ import annotations

__all__ = ["ensure_patched", "is_patched"]


def ensure_patched() -> None:
    """Apply the pyverilog performance and bug-fix patches once per process.

    Safe to call any number of times; only the first call changes pyverilog.
    """
    from argus._pyverilog.patches import apply_pyverilog_patches

    apply_pyverilog_patches()


def is_patched() -> bool:
    """Return whether :func:`ensure_patched` has already patched pyverilog."""
    from argus._pyverilog import patches

    return patches._PATCHED
