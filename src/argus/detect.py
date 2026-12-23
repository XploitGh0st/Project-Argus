"""End-to-end v2 scan: Verilog to ranked source lines, optionally confirmed formally.

    parse -> digraph 2.0 -> features (+ line embeddings) -> fusion network -> ranked lines
    -> formal check of the conditions behind the top alerts

The checkpoint says which embeddings it needs and which design score counts as suspicious; the
threshold was chosen on validation data when the model was trained.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from argus.frontend.source import HEADER_SUFFIXES, load_sources

__all__ = [
    "DEFAULT_CHECKPOINT",
    "GRAPH_CHECKPOINT",
    "detect",
    "format_report",
    "load_design",
    "rerank",
]

#: The released model in a source checkout.
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "v2" / "model.pt"
#: The graph-only model; it needs no language model.
GRAPH_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("model-graph.pt")

#: How a formal status moves an alert: proved unreachable alerts go to the end.
_FORMAL_ORDER = {
    "reachable_from_reset": 0,
    "reachable_under_abstraction": 0,
    "unknown": 0,
    "unreachable": 1,
}


_TESTBENCH = re.compile(r"(^test|^tb|_tb$|_test$)", re.IGNORECASE)


def load_design(target: str | Path) -> tuple[dict[str, str], list[str]]:
    """Read a Verilog file, or all Verilog and header files below a folder.

    Args:
        target: a file, or a folder; in a folder, files that look like testbenches are skipped.

    Returns:
        File name (relative to the folder) to text in sorted order, and folders in which
        ``include`` files outside the design may lie.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: there is no Verilog file.
    """
    path = Path(target).resolve()
    if not path.exists():
        raise FileNotFoundError(f"{target} does not exist")
    if path.is_file():
        return {path.name: path.read_text(encoding="utf-8", errors="replace")}, [str(path.parent)]
    files = {
        f.relative_to(path).as_posix(): f.read_text(encoding="utf-8", errors="replace")
        for f in sorted(path.rglob("*"))
        if f.is_file()
        and f.suffix.lower() in (".v", *HEADER_SUFFIXES)
        and not _TESTBENCH.search(f.stem)
    }
    if not any(name.lower().endswith(".v") for name in files):
        raise ValueError(f"no Verilog file in {target} (testbenches are skipped)")
    return files, []


def rerank(alerts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move alerts whose conditions are proved unreachable to the end.

    Reachability is no evidence for a Trojan (almost every condition is reachable), so the
    other alerts keep their order.
    """
    ordered = sorted(alerts, key=lambda a: (_FORMAL_ORDER[a.get("status", "unknown")], a["rank"]))
    return [{**alert, "rank": i} for i, alert in enumerate(ordered, start=1)]


def _embed(files: Mapping[str, str], model_key: str, root: Path, device: str | None) -> Any:
    from argus.text.embed import create_embedder, embed_designs, load_embeddings

    found = load_embeddings(files, model_key, root)
    if found is None:
        embed_designs([files], create_embedder(model_key, device=device), root)
        found = load_embeddings(files, model_key, root)
    if found is None:
        raise ValueError("the design has no code lines")
    return found


def detect(
    files: Mapping[str, str],
    top: str | None = None,
    *,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    top_k: int = 10,
    threshold: float | None = None,
    confirm: bool = False,
    formal: Any | None = None,
    include_dirs: Sequence[str] = (),
    embeddings_root: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Scan one design.

    Args:
        files: file name to Verilog text.
        top: top module; detected if omitted.
        checkpoint: a model written by :meth:`argus.ml.train.FusionModel.save`.
        top_k: number of alerts (source lines) to report.
        threshold: suspicious if the design score is at least this; default: the checkpoint's.
        confirm: check the conditions behind the alerts with the formal stage.
        formal: :class:`argus.formal.FormalConfig` for ``confirm``.
        include_dirs: folders searched for ``include`` files.
        embeddings_root: where line embeddings are cached; default: a temporary folder.
        device: ``cpu`` or ``cuda``; default: the GPU if there is one.

    Returns:
        A JSON-ready report with ``verdict`` (``suspicious`` or ``no_finding``), ``score``,
        ``threshold``, ``warnings`` (such as a missing include) and ``alerts`` (rank, file, line,
        code, score and, with ``confirm``, the formal result).

    Raises:
        FileNotFoundError: the checkpoint does not exist.
        ValueError: the design has no code.
    """
    from argus.dataset import Sample
    from argus.exp.metrics import design_score
    from argus.exp.prepare import prepare_graph
    from argus.graph.digraph import build_graph
    from argus.ml.train import FusionModel

    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"no model at {checkpoint}")
    model, extra = FusionModel.load(checkpoint, device)
    unit = load_sources(dict(files), include_dirs)
    graph = build_graph(unit, top)
    sample = Sample(
        id="scan", dataset="scan", base="scan", family="scan", files=dict(files), is_trojan=False
    )
    prepared = prepare_graph(sample, graph)
    if not prepared.ranked.any():
        raise ValueError("the design has no code lines")
    text = None
    if model.config.options.use_text:
        with tempfile.TemporaryDirectory() as temporary:
            text = _embed(files, extra["embeddings"], Path(embeddings_root or temporary), device)
    scores = model.predict(prepared, text)
    score = design_score(scores[prepared.ranked], model.config.top_k)
    limit = float(extra["threshold"]) if threshold is None else threshold
    order = [i for i in np.argsort(-scores, kind="stable") if prepared.ranked[i]][:top_k]
    source = {name: content.splitlines() for name, content in files.items()}
    alerts: list[dict[str, Any]] = []
    for rank, i in enumerate(order, start=1):
        name, line = prepared.lines[i]
        alerts.append(
            {
                "rank": rank,
                "file": name,
                "line": line,
                "score": round(float(scores[i]), 6),
                "code": source[name][line - 1].strip(),
            }
        )
    if confirm:
        from argus.formal import confirm_alerts

        results = confirm_alerts(
            files, graph.top_module, [(a["file"], a["line"]) for a in alerts], formal
        )
        for alert, result in zip(alerts, results, strict=True):
            alert.update({k: result[k] for k in ("status", "detail", "witness", "conditions")})
        alerts = rerank(alerts)
    return {
        "schema": "argus-scan/2.0",
        "verdict": "suspicious" if score >= limit else "no_finding",
        "score": round(score, 6),
        "threshold": round(limit, 6),
        "top_module": graph.top_module,
        "model": str(checkpoint),
        "nodes": len(graph.nodes),
        "lines": int(prepared.ranked.sum()),
        "warnings": list(unit.warnings),
        "alerts": alerts,
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Plain-text version of a :func:`detect` report."""
    lines = [
        f"top module : {report['top_module']} ({report['lines']} lines, {report['nodes']} nodes)",
        f"verdict    : {report['verdict']} "
        f"(score {report['score']:.4f}, threshold {report['threshold']:.4f})",
        *(f"warning    : {w}" for w in report["warnings"]),
        "",
        "Most suspicious lines:",
    ]
    for alert in report["alerts"]:
        status = f"  [{alert['status']}]" if "status" in alert else ""
        lines.append(
            f"{alert['rank']:>3}. {alert['score']:.4f}  {alert['file']}:{alert['line']}{status}"
        )
        lines.append(f"       {alert['code'][:100]}")
    lines += ["", "A ranking is a hint for a reviewer, not proof of a Trojan or of its absence."]
    return "\n".join(lines)
