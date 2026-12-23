"""The Colab notebook: valid structure, no stored outputs, cells that parse."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[3] / "notebooks" / "colab" / "01_embed.ipynb"


def test_notebook_is_clean():
    doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert (doc["nbformat"], doc["nbformat_minor"]) == (4, 5)
    ids = [cell["id"] for cell in doc["cells"]]
    assert len(set(ids)) == len(ids)
    code = [cell for cell in doc["cells"] if cell["cell_type"] == "code"]
    assert code
    for cell in code:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
        lines = "".join(cell["source"]).split("\n")
        # Shell and magic lines are not Python; keep their indentation.
        lines = [
            line[: len(line) - len(line.lstrip())] + "pass"
            if line.lstrip().startswith(("!", "%"))
            else line
            for line in lines
        ]
        ast.parse("\n".join(lines))
