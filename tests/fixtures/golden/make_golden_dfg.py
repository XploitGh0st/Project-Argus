"""Regenerate the DFG golden files and their mock AST pickles.

    python tests/fixtures/golden/make_golden_dfg.py

Writes ``tests/fixtures/golden/v1/dfg/<name>.ast.pkl`` and ``<name>.dfg.json``.
Golden files change only through this script, and the diff must be reviewed.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tests/fixtures, for ast_builders

from ast_builders import ALL_BUILDERS  # noqa: E402

from argus.graph.dfg import build_dfg  # noqa: E402
from argus.graph.inputs import AST_KIND, AST_SCHEMA  # noqa: E402

EXPECTED_DIR = HERE / "v1" / "dfg"


def make_golden() -> None:
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)

    for name, builder in ALL_BUILDERS.items():
        print(f"Building golden for {name}...")
        ast, top = builder()

        # 1. Dump AST pickle (what parser would produce)
        pkl_path = EXPECTED_DIR / f"{name}.ast.pkl"
        payload = {
            "kind": AST_KIND,
            "schema_version": AST_SCHEMA,
            "top_module": top,
            "ast": ast,
        }
        with pkl_path.open("wb") as fh:
            pickle.dump(payload, fh)

        # 2. Extract DFG and dump JSON
        result = build_dfg(ast, top)
        json_path = EXPECTED_DIR / f"{name}.dfg.json"

        with json_path.open("w") as fh:
            json.dump(result.to_dict(), fh, indent=2)

    print("Done!")


if __name__ == "__main__":
    make_golden()
