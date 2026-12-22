"""Regenerate the CFG golden files and the pre-pickled mock ASTs.

    python tests/fixtures/golden/make_golden_cfg.py

Writes
  tests/fixtures/ast_pkl/<name>.ast.pkl      - mock ``ast.pkl`` files (AST contract 1.0)
  tests/fixtures/golden/v1/cfg/<name>.cfg.json - golden CFG documents

The golden files are regression anchors; ``tests/unit/graph/test_fsm.py`` ALSO asserts the
expected FSM structure by hand, so a wrong golden cannot silently pass.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
sys.path.insert(0, str(FIXTURES))  # for ast_builders

from ast_builders import ALL_BUILDERS  # noqa: E402

from argus.graph.fsm import build_cfg  # noqa: E402


def main() -> None:
    pkl_dir = FIXTURES / "ast_pkl"
    expected_dir = HERE / "v1" / "cfg"
    pkl_dir.mkdir(exist_ok=True)
    expected_dir.mkdir(parents=True, exist_ok=True)
    sys.setrecursionlimit(20000)
    for name, builder in ALL_BUILDERS.items():
        ast, top = builder()
        payload = {
            "schema_version": "1.0",
            "kind": "ast",
            "top_module": top,
            "source_files": [f"<stub:{name}>"],
            "ast": ast,
        }
        with (pkl_dir / f"{name}.ast.pkl").open("wb") as fh:
            pickle.dump(payload, fh, protocol=4)
        doc = build_cfg(ast, top).to_dict()
        (expected_dir / f"{name}.cfg.json").write_text(
            json.dumps(doc, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
