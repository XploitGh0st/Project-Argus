"""Write docs/dataset_card.md from the reports of ``argus dataset corpus`` and ``build``.

Usage::

    python scripts/eval/dataset_card.py [--corpus results/dataset/corpus.json]
        [--gate results/dataset/gate.json] [-o docs/dataset_card.md]

Every number in the card comes from these two files; what they do not hold is shown as
"not measured yet".
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MISSING = "not measured yet"
TYPES = {
    "T1": "functional change",
    "T2": "information leak",
    "T3": "denial of service",
    "T4": "performance degradation",
}


def value(doc: Mapping[str, Any], *keys: str) -> str:
    """A nested value as text; percentages for keys that end in ``rate``."""
    found: Any = doc
    for key in keys:
        found = found.get(key) if isinstance(found, Mapping) else None
    if found is None:
        return MISSING
    if keys[-1].endswith("rate"):
        return f"{found:.1%}"
    return f"{found:,}" if isinstance(found, int) else str(found)


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """A Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def pass_table(rows: Mapping[str, Mapping[str, Any]], title: str) -> str:
    """Jobs and accepted samples per group."""
    if not rows:
        return MISSING
    return table(
        [title, "Jobs", "Accepted", "Accepted at first reply", "Pass rate"],
        [
            [k, r["jobs"], r["passed"], r["passed_first"], f"{r['pass_rate']:.1%}"]
            for k, r in rows.items()
        ],
    )


def reason_table(rows: Mapping[str, int]) -> str:
    """Rejections per reason."""
    if not rows:
        return MISSING
    return table(["Reason", "Count"], [[f"`{k}`", v] for k, v in rows.items()])


def flag_table(flags: Mapping[str, Mapping[str, Any]]) -> str:
    """How often a rule about a whole design holds, and its AUROC as a detector."""
    if not flags:
        return MISSING

    def share(number: float | None) -> str:
        return "-" if number is None else f"{number:.1%}"

    types = sorted({t for row in flags.values() for t in row["by_type"]})
    return table(
        ["Rule", "Infected", "Own clean versions", "All clean", *types, "Design AUROC"],
        [
            [
                name,
                *(share(row[k]) for k in ("infected", "own_clean", "clean")),
                *(share(row["by_type"].get(t)) for t in types),
                row["design_auroc"],
            ]
            for name, row in flags.items()
        ],
    )


def classifier_table(rows: Mapping[str, Mapping[str, float]]) -> str:
    """Cross-validated results of the layout classifiers."""
    if not rows:
        return MISSING
    return table(
        ["The classifier sees", "Line AUROC", "Top-5% line recall", "Design AUROC"],
        [[k, r["line_auroc"], r["top5_recall"], r["design_auroc"]] for k, r in rows.items()],
    )


def card(corpus: Mapping[str, Any], gate: Mapping[str, Any]) -> str:
    """The text of the dataset card."""
    generators = sorted(gate.get("by_generator", {}))
    counts = gate.get("by_generator_and_type", {})
    per_type = (
        table(
            ["Type", *generators, "Total"],
            [
                [f"{t} {name}", *(n := [counts.get(g, {}).get(t, 0) for g in generators]), sum(n)]
                for t, name in TYPES.items()
            ],
        )
        if generators
        else MISSING
    )
    runs = [r for r in gate.get("generation_runs", []) if r.get("seconds")]
    speed = (
        table(
            ["Generator", "Jobs", "Replies", "Parallel", "Seconds", "Tokens written per second"],
            [
                [
                    r["generator"],
                    r["jobs"],
                    r["attempts"],
                    r["parallel"],
                    r["seconds"],
                    round(r["completion_tokens"] / r["seconds"], 1),
                ]
                for r in runs
            ],
        )
        if runs
        else MISSING
    )
    artefacts = gate.get("artefacts", {})
    line_auroc = artefacts.get("line_auroc", {})
    design_auroc = artefacts.get("design_auroc", {})
    artefact_table = (
        table(
            ["Feature", "Ranks", "AUROC"],
            [[k.replace("_", " "), "lines of a design", v] for k, v in line_auroc.items()]
            + [[k.replace("_", " "), "designs", v] for k, v in design_auroc.items()],
        )
        if line_auroc
        else MISSING
    )
    copies = {k: value(gate, "near_duplicates", k) for k in ("similarity", "pairs", "designs")}
    lines = gate.get("trojan_lines_per_sample", {})
    line_range = " / ".join(value(lines, k) for k in ("min", "median", "max"))
    parsed = f"{value(corpus, 'frontend_ok')} ({value(corpus, 'frontend_rate')})"
    cycles = value(gate, "config", "cycles")
    constants = {
        k: value(artefacts, "constants", k) for k in ("most_frequent_share", "wide_literals")
    }
    return f"""# Dataset card: generated Trojans

This file is written by `scripts/eval/dataset_card.py` from `results/dataset/corpus.json` and
`results/dataset/gate.json`. Do not edit it by hand.

## Purpose

Clean and infected versions of small Verilog designs, for training and testing detectors of
hardware Trojans. The infected versions are written by local language models and pass an
automatic quality gate. The RTL is not in the repository; `data/generated/README.md` says how to
build it.

## Size

| | |
| --- | --- |
| Infected samples | {value(gate, "samples")} |
| Clean designs | {value(gate, "clean_designs")} |
| Clean designs with at least one infected version | {value(gate, "bases_with_trojans")} |
| Trojan lines per sample (min / median / max) | {line_range} |

{per_type}

## Clean designs

Source: `{value(corpus, "source")}` (`shailja/Verilog_GitHub` on Hugging Face, Verilog files from
public GitHub repositories). The collection does not record the license of single files, which is
one reason why no design is redistributed here.

| Step | Files |
| --- | --- |
| Rows read | {value(corpus, "rows")} |
| Left after the text filters and exact duplicates | {value(corpus, "candidates")} |
| Visited in random order | {value(corpus, "visited")} |
| Accepted by Icarus Verilog | {value(corpus, "iverilog_ok")} |
| Of these, parsed by the front end (decision D2) | {parsed} |
| Accepted | {value(corpus, "accepted")} |

Rejected by the tools:

{reason_table(corpus.get("tool_rejected", {}))}

Designs that share a quarter or more of their token shingles with a Trust-Hub or GHOST design are
excluded, so the test hosts do not enter training.

**The duplicate filter was faulty when this corpus was selected.** Its 128 min-hashes were in
effect one, so it kept some near-copies as different designs and rejected some designs that are no
copies; the `near_duplicate` row counts what it rejected, not true duplicates. The filter is
corrected, but the corpus was not selected again, because all insertions refer to it. An exact
comparison finds {copies["pairs"]} pairs ({copies["designs"]} designs) with a similarity
of {copies["similarity"]} or more among the accepted designs. The evaluation therefore groups
similar hosts (`argus.external.similarity.host_groups`) and keeps a group on one side of a split.
Anybody who uses the data with other splits must do the same.

## Quality gate

Every accepted sample parses, builds a graph and compiles; keeps all outputs equal to the clean
design for {cycles} random cycles per seed while its trigger stays at 0; shows its
payload when the trigger is forced; and has a trigger that the formal stage found reachable.

{pass_table(gate.get("by_generator", {}), "Generator")}

{pass_table(gate.get("by_type", {}), "Type")}

{pass_table(gate.get("by_style", {}), "Trigger style")}

Synthesis check with Yosys (`clean`: no loop, no second driver; `not_run`: no Yosys):

{reason_table(gate.get("synthesis", {})).replace("Reason", "Status")}

Reachability of the trigger:

{reason_table(gate.get("formal", {})).replace("Reason", "Status")}

Rejected jobs (last reply of each job):

{reason_table(gate.get("final_reasons", {}))}

Rejected first replies:

{reason_table(gate.get("first_attempt_reasons", {}))}

## Generation runs

{speed}

## Leakage checks

Comments are removed, both versions go through the same formatter, and all identifiers are
replaced by random `s<number>` names shared by the versions of a design. Sized literals are printed
in hexadecimal and redundant parentheses are dropped in clean and infected designs alike.
Declarations are inserted among the declarations after the last port declaration, logic among the
logic of the host, next to an item of the same kind if there is one.

What remains can still be used as a shortcut. This section measures how far a detector gets that
knows nothing about Trojans. Compare every result on this set with these numbers.

One feature alone (AUROC 0.5: no information; 0 or 1: perfect):

{artefact_table}

One rule about the whole design, without any training. The share of designs for which it holds:

{flag_table(artefacts.get("flags", {}))}

A small gradient boosting model per line, in a 5-fold cross-validation grouped by `base`. It never
sees a name, a value or the logic of a line. "Kinds" are categories such as `assign`, `reg`,
`else` or nonblocking assignment, of the line and of the two lines before and after it; "layout"
adds position, lengths, indentation and numbers of brackets; "token counts" adds the widths of
literals and declarations and the numbers of names, literals, `==` and `?`. The design score is the
mean of the five highest line scores.

{classifier_table(artefacts.get("classifiers", {}))}

Part of these scores is the Trojan itself: an insertion does add a comparison, a register and an
assignment. The rest is the common shape of the insertions, and it is the same for all Trojan types
and both generators, so held-out types or generators do not remove it.

Trojan lines in the first tenth of the file: {value(artefacts, "position", "share_first_tenth")};
in the last tenth: {value(artefacts, "position", "share_last_tenth")}; median relative position:
{value(artefacts, "position", "median")}. Most frequent wide constant among inserted lines:
share {constants["most_frequent_share"]} of {constants["wide_literals"]} wide constants.

## Limits

- The hosts are single modules of up to 300 lines without memory initialisation, vendor
  primitives or test code. Larger, hierarchical designs are not represented.
- The trigger style, the watched signals and the constants are drawn by the generator script; the
  model writes the logic. The set is as diverse as these choices.
- Every trigger ends in a comparison with a constant, mostly a wide one, and usually has its own
  one-bit signal, as the prompts ask for. "An `assign` of one comparison with a wide literal" finds
  most infected designs and few clean ones. No formatting can remove this. A detector trained on
  this set can rely on it, and will then miss Trojans that are triggered in another way.
- The payload of a T4 sample is a register that switches while the trigger is 1 and drives nothing
  else. The simulation measures its activity; a synthesis tool would remove it unless told to keep
  it, and a detector may learn "register that influences nothing" instead of the attack. The rule
  table above shows how often this rule holds for each type.
- "Reachable under abstraction" means reachable if the registers can take the needed values; it
  is weaker than a trace from reset.
- A mutation of a design cannot be told from a legitimate extra feature by its text alone; the
  labels say what was inserted, not what is malicious in every context.
- Split by `base`: all versions of one clean design belong to the same side of a split.
"""


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Write the dataset card from the reports.")
    parser.add_argument("--corpus", default="results/dataset/corpus.json")
    parser.add_argument("--gate", default="results/dataset/gate.json")
    parser.add_argument("-o", "--output", default="docs/dataset_card.md")
    args = parser.parse_args()
    documents = []
    for name in (args.corpus, args.gate):
        path = Path(name)
        documents.append(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {})
    output = Path(args.output)
    output.write_text(card(*documents), encoding="utf-8", newline="\n")
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
