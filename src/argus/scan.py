"""End-to-end Phase 1 scan: Verilog -> digraph -> 62 legacy features -> HGB model -> ranked nodes.

This is ``scripts/v1/scan.py`` split into functions so that ``argus scan`` and
``argus graph build`` can share it. The steps, their order and the output fields are
unchanged from Phase 1:

    normalize -> parse -> CFG + DFG -> merge (digraph 1.0) -> node features -> predict
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_META_PATH",
    "DEFAULT_MODEL_PATH",
    "build_digraph",
    "format_text_report",
    "load_target_files",
    "scan",
]

TB_RE = re.compile(r"(^test|^tb|_tb$|_test$)", re.IGNORECASE)

# The Phase 1 model lives in the repository (models/v1-hgb/); see docs for its provenance.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = _REPO_ROOT / "models" / "v1-hgb" / "model.joblib"
DEFAULT_META_PATH = _REPO_ROOT / "models" / "v1-hgb" / "metadata.json"


def load_target_files(target_path: Path) -> dict[str, str]:
    """Read the Verilog sources to scan.

    Args:
        target_path: a ``.v`` file, or a folder searched recursively for ``*.v``. Files whose
            stem looks like a testbench (``tb_*``, ``*_tb``, ``test*``, ``*_test``) are skipped.

    Returns:
        Mapping from file path to file text, in sorted path order.

    Raises:
        FileNotFoundError: ``target_path`` does not exist.
        ValueError: no non-testbench Verilog file was found.
    """
    if not target_path.exists():
        raise FileNotFoundError(f"Target path does not exist: {target_path}")

    text_by_file = {}
    if target_path.is_file():
        text_by_file[str(target_path)] = target_path.read_text(encoding="utf-8", errors="replace")
    else:
        for f in sorted(target_path.rglob("*.v")):
            if not TB_RE.search(f.stem):
                text_by_file[str(f)] = f.read_text(encoding="utf-8", errors="replace")

    if not text_by_file:
        raise ValueError(f"No non-testbench Verilog files found in {target_path}")
    return text_by_file


def build_digraph(files: dict[str, str], top: str | None = None) -> tuple[dict[str, Any], str]:
    """Build the Phase 1 dependency digraph (schema 1.0) for a set of Verilog files.

    Args:
        files: mapping from file path to Verilog text (see :func:`load_target_files`).
        top: top module name; auto-detected from the normalized text when ``None``.

    Returns:
        ``(digraph, top_module)``, where ``digraph`` is the ``DigraphResult.to_dict()`` document.
    """
    from argus.frontend import parse_verilog_text
    from argus.frontend.preprocess import find_top_module, normalize_verilog
    from argus.graph.dfg import build_dfg
    from argus.graph.fsm import build_cfg
    from argus.graph.merge_v1 import merge_graphs

    normalized_text, _norm_log = normalize_verilog(files)

    top_mod = top
    if not top_mod:
        top_mod = find_top_module(normalized_text)

    ast_artifact = parse_verilog_text(normalized_text)
    pyverilog_ast = getattr(ast_artifact, "ast", ast_artifact)

    cfg = build_cfg(pyverilog_ast, top_mod)
    dfg = build_dfg(pyverilog_ast, top_mod)
    merged_g = merge_graphs(cfg.to_dict(), dfg.to_dict())
    return merged_g.to_dict(), top_mod


def scan(
    target: str | Path,
    top: str | None = None,
    *,
    threshold: float | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_META_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scan a design with the Phase 1 HGB model.

    Args:
        target: Verilog file or folder.
        top: top module; auto-detected when ``None``.
        threshold: suspicion threshold; defaults to the model's ``decision_threshold``
            metadata, or 0.05 if the metadata has none.
        model_path: ``model.joblib`` of a scikit-learn classifier with ``predict_proba``.
        metadata_path: ``metadata.json`` next to the model (optional file).

    Returns:
        ``(report, digraph)``. ``report`` has the fields of the Phase 1 JSON output
        (``status``, ``target``, ``top_module``, ``threshold``, ``total_nodes``,
        ``flagged_nodes_count``, ``suspicion_fraction``, ``flagged_nodes``); for an empty
        design it is ``{"status": "clean", "total_nodes": 0, "flagged": []}`` as in Phase 1.

    Raises:
        FileNotFoundError: the target or the model file does not exist.
    """
    import joblib

    from argus.features.legacy import node_features

    target_path = Path(target).resolve()
    model_path = Path(model_path).resolve()
    meta_path = Path(metadata_path).resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}.")

    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if threshold is None:
        threshold = metadata.get("decision_threshold", 0.05)

    files = load_target_files(target_path)
    digraph, top_mod = build_digraph(files, top)

    X, _feature_cols, node_ids = node_features(digraph)

    if len(node_ids) == 0:
        return {"status": "clean", "total_nodes": 0, "flagged": []}, digraph

    probs = model.predict_proba(X)[:, 1]

    node_info = {}
    nodes_list = digraph.get("nodes", []) if isinstance(digraph, dict) else digraph.nodes
    for n in nodes_list:
        nid = n.get("id") if isinstance(n, dict) else n.id
        ntype = n.get("type") if isinstance(n, dict) else n.type
        nlabel = n.get("label") if isinstance(n, dict) else n.label
        nterm = n.get("termtype") if isinstance(n, dict) else n.termtype
        node_info[nid] = {"type": ntype, "label": nlabel or "", "termtype": nterm or ""}

    flagged: list[dict[str, Any]] = []
    for i, nid in enumerate(node_ids):
        p = float(probs[i])
        if p >= threshold:
            info = node_info.get(nid, {})
            flagged.append(
                {
                    "id": nid,
                    "type": info.get("type", "unknown"),
                    "label": info.get("label", ""),
                    "termtype": info.get("termtype", ""),
                    "probability": round(p, 4),
                }
            )

    flagged.sort(key=lambda x: x["probability"], reverse=True)
    for rank, item in enumerate(flagged, start=1):
        item["rank"] = rank

    total_nodes = len(node_ids)
    flagged_count = len(flagged)
    is_suspect = flagged_count > 0

    report = {
        "status": "trojan_suspect" if is_suspect else "clean",
        "target": str(target_path),
        "top_module": top_mod,
        "threshold": threshold,
        "total_nodes": total_nodes,
        "flagged_nodes_count": flagged_count,
        "suspicion_fraction": round(flagged_count / total_nodes, 4) if total_nodes > 0 else 0.0,
        "flagged_nodes": flagged,
    }
    return report, digraph


def format_text_report(report: dict[str, Any]) -> str:
    """Render a :func:`scan` report as the Phase 1 plain-text table.

    Args:
        report: the first value returned by :func:`scan`.

    Returns:
        The report text, without a trailing newline.
    """
    if report.get("total_nodes", 0) == 0:
        return "Scan complete: 0 nodes extracted (empty design)."

    flagged = report["flagged_nodes"]
    flagged_count = report["flagged_nodes_count"]
    total_nodes = report["total_nodes"]
    bar = "================================================================"
    lines = [
        bar,
        "ARGUS HARDWARE TROJAN SCANNER REPORT",
        bar,
        f"Target:       {report['target']}",
        f"Top Module:   {report['top_module']}",
        f"Threshold:    {report['threshold']:.4f}",
        f"Total Nodes:  {total_nodes}",
        f"Flagged Nodes: {flagged_count} ({flagged_count / total_nodes * 100:.2f}%)",
        "----------------------------------------------------------------",
    ]
    if report["status"] == "trojan_suspect":
        lines.append("STATUS: [!] TROJAN SUSPECT IDENTIFIED")
        lines.append("Top Suspicious Nodes:")
        lines.append(
            f"  {'Rank':4s} | {'Probability':11s} | {'Type':10s} | {'Identifier':35s} | {'Label'}"
        )
        lines.append(f"  {'-' * 4} | {'-' * 11} | {'-' * 10} | {'-' * 35} | {'-' * 15}")
        for item in flagged[:25]:
            lines.append(
                f"  #{item['rank']:<3d} | {item['probability']:.4f}      | {item['type']:10s} | "
                f"{item['id']:35s} | {item['label']}"
            )
        if flagged_count > 25:
            lines.append(f"  ... and {flagged_count - 25} more flagged nodes.")
    else:
        lines.append("STATUS: [OK] CLEAN (No suspicious nodes found)")
    lines.append(bar)
    return "\n".join(lines)
