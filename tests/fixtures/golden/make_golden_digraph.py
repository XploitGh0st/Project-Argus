"""Regenerate the digraph 2.0 golden files (`make golden`)."""

import json
from pathlib import Path

from argus.graph.digraph import build_graph

FIXTURES = Path(__file__).parents[1]
OUT = Path(__file__).parent / "v2" / "digraph"

#: Golden name -> fixture files, relative to tests/fixtures/verilog.
DESIGNS = {
    "trojan_trigger": ["trojan_trigger.v"],
    "fsm_traffic_light": ["fsm_traffic_light.v"],
    "hier_top": ["provenance/hier_top.v", "provenance/hier_leaf.v"],
}


def document(names: list[str]) -> str:
    """The golden text of a design; file names are relative to the fixture folder."""
    texts = {n: (FIXTURES / "verilog" / n).read_text(encoding="utf-8") for n in names}
    return json.dumps(build_graph(texts).to_dict(), indent=1) + "\n"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for design, names in DESIGNS.items():
        (OUT / f"{design}.json").write_text(document(names), encoding="utf-8", newline="\n")
        print("wrote", OUT / f"{design}.json")
