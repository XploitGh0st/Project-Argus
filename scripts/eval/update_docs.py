"""Copy result tables and the example output into the README and docs, between markers.

``<!-- name:begin -->`` and ``<!-- name:end -->`` enclose generated text, so no number in these
files is typed by hand. Run it after ``argus exp report`` (``make report`` does both).

Usage::

    python scripts/eval/update_docs.py [--check] [--example]

``--check`` changes nothing and exits with 1 if a file is out of date. ``--example`` also runs
``argus scan`` on the README fixture and stores its output.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path("results/v2/REPORT.md")
EXAMPLE = Path("results/v2/example_scan.txt")
FIXTURE = "tests/fixtures/verilog/trojan_trigger.v"


def section(text: str, title: str) -> str:
    """The body of a ``## title`` section of the report."""
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if found is None:
        raise ValueError(f"{REPORT} has no section {title!r}")
    return found.group(1).strip()


def replace(text: str, name: str, body: str) -> str:
    """Put ``body`` between the markers ``name``."""
    pattern = re.compile(rf"(<!-- {name}:begin -->\n).*?(<!-- {name}:end -->)", re.S)
    out, count = pattern.subn(lambda m: f"{m.group(1)}\n{body}\n\n{m.group(2)}", text)
    if count != 1:
        raise ValueError(f"expected one pair of {name!r} markers, found {count}")
    return out


def main() -> int:
    """Update or check the files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--example", action="store_true")
    args = parser.parse_args()
    if args.example:
        command = ["scan", FIXTURE, "--no-text", "--top-k", "3", "--confirm", "--device", "cpu"]
        done = subprocess.run(
            [sys.executable, "-m", "argus", *command],
            capture_output=True, text=True, cwd=ROOT, check=False,
        )  # fmt: skip
        if done.returncode == 2:
            raise SystemExit(done.stderr)
        shown = f"$ argus {' '.join(command[:-2])}\n{done.stdout.strip()}\n"
        (ROOT / EXAMPLE).write_text(shown, encoding="utf-8", newline="\n")

    report = (ROOT / REPORT).read_text(encoding="utf-8")
    summary = section(report, "Summary")
    verdicts = section(report, "Pre-registered hypotheses")
    # Headings one level down, without the title and the generated-file note.
    body = re.sub(r"^## ", "### ", report[report.index("## ") :].strip(), flags=re.M)
    body = body.replace("](figures/", "](https://raw.githubusercontent.com/XploitGh0st/"
                        "Project-Argus/main/results/v2/figures/")  # fmt: skip
    example = (ROOT / EXAMPLE).read_text(encoding="utf-8").strip()
    blocks = {
        "README.md": {
            "example": f"```console\n{example}\n```",
            "results": f"{summary}\n\n![Localization on all test sets]"
            f"(results/v2/figures/localization.svg)\n\n**Pre-registered hypotheses**\n\n{verdicts}",
        },
        "docs/results.md": {"report": body},
    }
    stale = []
    for name, parts in blocks.items():
        path = ROOT / name
        old = path.read_text(encoding="utf-8")
        new = old
        for marker, text in parts.items():
            new = replace(new, marker, text)
        if new != old:
            stale.append(name)
            if not args.check:
                path.write_text(new, encoding="utf-8", newline="\n")
    print("out of date:" if args.check else "updated:", ", ".join(stale) or "nothing")
    return int(args.check and bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())
