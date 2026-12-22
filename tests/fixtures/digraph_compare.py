"""Compare Phase 1 digraph documents.

``argus.graph.merge_v1`` adds ``control_dep`` edges while iterating over Python sets of
node IDs, so their order in the ``edges`` list depends on the per-process string hash
seed (``PYTHONHASHSEED``). This was already true before WP0 (checked against the
pre-restructure code with seeds 0-5). Tests therefore compare the edge list as a multiset.
"""

from __future__ import annotations

import json
from typing import Any


def canonical_digraph(doc: dict[str, Any]) -> dict[str, Any]:
    """Return ``doc`` with its edges sorted, so that edge order does not matter."""
    out = dict(doc)
    out["edges"] = sorted(doc["edges"], key=lambda e: json.dumps(e, sort_keys=True))
    return out
