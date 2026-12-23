"""Select clean host designs from an open Verilog corpus.

The source is a CSV file with one Verilog file per row (``shailja/Verilog_GitHub`` on Hugging
Face). Cheap text filters run on every row; the survivors are visited in the order of their
content hash, a reproducible random order, and go through the tools until enough designs are
accepted.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from argus.cache import atomic_write_text
from argus.datagen.design import DesignError, analyze, parse_design
from argus.datagen.format import FormatError, format_verilog, join_operators, source_tokens
from argus.datagen.gate import TestbenchConfig, clean_activity
from argus.datagen.notation import canonical_literal, redundant_parentheses
from argus.datagen.tools import (
    InlineExecutor,
    ToolError,
    compile_verilog,
    find_tool,
    time_limit,
    yosys_check,
)
from argus.dataset import Sample, write_samples
from argus.frontend.normalize import KEYWORDS, blank_comments, tokenize
from argus.frontend.preprocess import TopModuleError
from argus.graph.digraph import digraph_from_artifact

__all__ = [
    "CorpusConfig",
    "HostIndex",
    "NearDuplicates",
    "build_corpus",
    "iter_corpus",
    "quick_reject",
    "similar_pairs",
    "shingles",
]

#: File name of every generated design.
DESIGN_FILE = "design.v"

#: Length of the simulation that finds out which signals random inputs move.
_ACTIVITY_CYCLES = 2000

_MODULE = re.compile(r"^[ \t]*(?:module|macromodule)\s+(\w+)", re.M)
_TESTBENCH_WORDS = re.compile(
    r"\$(display|write|monitor|strobe|finish|stop|random|time|realtime|dumpfile|dumpvars|readmem"
    r"|fopen|fwrite|fdisplay|fscanf|fclose)|\binitial\b|\bforever\b|\bfork\b|\bforce\b|\bevent\b"
    r"|\bwait\b|\breal\b|\bspecify\b|\bprimitive\b"
)
_DELAY = re.compile(r"(?:<=|=|;|\)|\bbegin)\s*#\s*[\d(`A-Za-z]")
_VENDOR = re.compile(
    r"\b(BUFG|IBUFG?|OBUFT?|IOBUF|FDC?R?P?E?|LUT[1-6]|RAMB\w+|DCM\w*|MMCM\w*|PLL\w*|SRL16E?"
    r"|altsyncram|altpll|altera_\w+|lpm_\w+|cyclone\w*|stratix\w*|XOR2X\w+|sky130_\w+|DSP48\w*"
    r"|MUXF[78]|CARRY4|SB_\w+)\b"
)
_AES = re.compile(r"\b\w*(aes|rijndael|sub_?bytes|shift_?rows|mix_?col|s_?box)\w*\b", re.I)


@dataclass(frozen=True)
class CorpusConfig:
    """Options of :func:`build_corpus`.

    Attributes:
        target: stop after this many accepted designs.
        min_lines: fewest code lines of the canonical text.
        max_lines: most code lines of the canonical text (larger designs do not fit the
            context window of the local models).
        duplicate_similarity: designs this similar (estimated Jaccard) are duplicates.
        host_containment: designs that share this much with a test host are excluded.
        analysis_seconds: limit for parsing and for the graph of one design.
        min_input_bits: fewest data input bits; fewer leave no room for a rare trigger.
    """

    target: int = 500
    min_lines: int = 30
    max_lines: int = 300
    duplicate_similarity: float = 0.6
    host_containment: float = 0.25
    analysis_seconds: float = 10.0
    min_input_bits: int = 2


# ----------------------------------------------------------------------- text level
def iter_corpus(path: str | Path) -> Iterator[str]:
    """Texts of the corpus, one per CSV row; a row cut off by a partial download is skipped."""
    csv.field_size_limit(2**31 - 1)
    with Path(path).open(encoding="utf-8", errors="replace", newline="") as fh:
        rows = csv.reader(line.replace("\0", "") for line in fh)
        header = next(rows, None)
        if not header or "text" not in header:
            raise ValueError(f"{path}: expected a CSV file with a 'text' column")
        column = header.index("text")
        for row in rows:
            if len(row) > column:
                yield row[column]


def quick_reject(text: str) -> str | None:
    """Reason to drop a file without running any tool, or ``None``."""
    if not 30 <= text.count("\n") + 1 <= 1200:
        return "size"
    code = blank_comments(text)
    if len(code) > 60_000:
        return "size"
    if len(_MODULE.findall(code)) != 1:
        return "not_one_module"
    if "endmodule" not in code:
        return "no_endmodule"
    if not re.search(r"always\s*@\s*\(\s*(posedge|negedge)\b", code):
        return "no_clocked_always"
    if not re.search(r"\boutput\b", code):
        return "no_output"
    if "`include" in code:
        return "include"
    if _TESTBENCH_WORDS.search(code) or '"' in code:
        return "testbench_construct"
    if _DELAY.search(code):
        return "delay"
    if _VENDOR.search(code):
        return "vendor_primitive"
    if _AES.search(code):
        return "test_host_name"
    return None


def _shape(texts: Iterable[str]) -> list[str]:
    """Token texts with identifiers replaced by ``I``."""
    return [
        "I" if t.kind == "ident" and t.text not in KEYWORDS else re.sub(r"\s", "", t.text).lower()
        for text in texts
        for t in tokenize(blank_comments(text))
    ]


def _shape_in_one_notation(text: str) -> list[str]:
    """Like :func:`_shape`, with canonical literals and without redundant parentheses."""
    code = blank_comments(text)
    texts: list[str] = []
    kinds: list[str] = []
    for tok in join_operators(code, tokenize(code)):
        if texts and texts[-1] == "`":  # a directive or a macro is one token
            texts[-1] += tok.text
        else:
            texts.append(tok.text)
            kinds.append(tok.kind)
    drop = {i for pair in redundant_parentheses(texts) for i in pair}
    out: list[str] = []
    for i, (kind, token) in enumerate(zip(kinds, texts, strict=True)):
        if i in drop:
            continue
        if kind == "ident":
            out.append(token if token in KEYWORDS else "I")
        elif kind == "number":
            out.append(canonical_literal(re.sub(r"\s", "", token)))
        elif token[0] == "`" and len(token) > 1:
            out += ["`", token[1:] if token[1:] in KEYWORDS else "I"]
        elif kind == "punct":
            out += token
        else:
            out.append(token.lower())
    return out


def shingles(text: str, size: int = 9) -> frozenset[int]:
    """Hashes of all runs of ``size`` tokens; identifiers and notation are ignored.

    Generated designs are printed in one notation and external ones as they were published, so
    both are brought into the same notation before they are compared.
    """
    shape = _shape_in_one_notation(text)
    runs = (" ".join(shape[i : i + size]) for i in range(max(1, len(shape) - size + 1)))
    return frozenset(
        int.from_bytes(hashlib.blake2b(r.encode(), digest_size=8).digest(), "little") for r in runs
    )


class NearDuplicates:
    """Finds designs similar to an earlier one, with 128 min-hashes per design.

    Every min-hash orders the shingles by ``(a * v + b) mod 2**64`` with its own odd ``a``. This
    is a permutation of the 64-bit values, so two sets have the same minimum with a probability
    close to their Jaccard similarity, and the share of equal minima estimates it.

    The published corpus was selected with an earlier version whose product never wrapped. All
    of its 128 orders were the same one, which made the estimate either about 0 or about 1.
    """

    def __init__(self, similarity: float) -> None:
        """Create an empty index with the given similarity threshold."""
        rng = np.random.default_rng(0)
        self._a = rng.integers(0, 1 << 64, 128, dtype=np.uint64) | np.uint64(1)
        self._b = rng.integers(0, 1 << 64, 128, dtype=np.uint64)
        self._similarity = similarity
        self._signatures: list[np.ndarray] = []

    def signature(self, hashes: frozenset[int]) -> np.ndarray:
        """The 128 min-hashes of a set of 64-bit values."""
        values = np.fromiter(hashes, dtype=np.uint64, count=len(hashes))
        minima: np.ndarray = (values[:, None] * self._a + self._b).min(axis=0)  # wraps
        return minima

    def estimate(self, first: frozenset[int], second: frozenset[int]) -> float:
        """Estimated Jaccard similarity of two sets."""
        return float((self.signature(first) == self.signature(second)).mean())

    def seen(self, hashes: frozenset[int]) -> bool:
        """Whether a similar design was added before; adds this one if not."""
        signature = self.signature(hashes)
        if self._signatures:
            same = (np.stack(self._signatures) == signature).mean(axis=1)
            if same.max() >= self._similarity:
                return True
        self._signatures.append(signature)
        return False


def similar_pairs(
    designs: Mapping[str, frozenset[int]], similarity: float
) -> list[tuple[str, str, float]]:
    """All pairs of designs with at least this exact Jaccard similarity, most similar first.

    Args:
        designs: shingles of every design.
        similarity: smallest Jaccard similarity to report, above 0.
    """
    where: dict[int, list[str]] = {}
    shared: Counter[tuple[str, str]] = Counter()
    for name, hashes in sorted(designs.items()):
        for value in hashes:
            earlier = where.setdefault(value, [])
            shared.update((other, name) for other in earlier)
            earlier.append(name)
    pairs = [
        (a, b, count / (len(designs[a]) + len(designs[b]) - count))
        for (a, b), count in shared.items()
    ]
    return sorted((p for p in pairs if p[2] >= similarity), key=lambda p: (-p[2], p[0], p[1]))


class HostIndex:
    """Shingles of the test hosts (Trust-Hub, GHOST), so that they never enter training."""

    def __init__(self, designs: Mapping[str, Iterable[str]]) -> None:
        """Index the texts of each named host."""
        self._hosts = {
            name: frozenset(h for text in texts for h in shingles(text))
            for name, texts in designs.items()
        }

    def __len__(self) -> int:
        return len(self._hosts)

    @classmethod
    def from_folders(cls, trusthub: Path | None, ghost: Path | None) -> HostIndex:
        """Read the hosts from ``data/trusthub`` and a clone of the GHOST repository."""
        designs: dict[str, list[str]] = {}
        if trusthub is not None:
            from argus.trusthub import design_files, load_benchmarks

            for bench in load_benchmarks(trusthub):
                for folder in (bench.clean_dir, bench.infected_dir):
                    if folder is not None and folder.is_dir():
                        designs.setdefault(bench.family, []).extend(design_files(folder).values())
        if ghost is not None:
            for path in sorted(ghost.rglob("*.v")):
                if "_net_" in path.name or "tb" in path.stem.lower() or path.stem.startswith("X"):
                    continue
                host = next((p for p in path.parts if p in ("aes_128", "sram", "uart")), "other")
                designs.setdefault(f"ghost-{host}", []).append(
                    path.read_text(encoding="utf-8", errors="replace")
                )
        return cls({name: list(dict.fromkeys(texts)) for name, texts in designs.items()})

    def closest(self, hashes: frozenset[int]) -> tuple[str | None, float]:
        """The host that contains the largest share of ``hashes``, and that share."""
        best: tuple[str | None, float] = (None, 0.0)
        for name, host in self._hosts.items():
            share = len(hashes & host) / len(hashes)
            if share > best[1]:
                best = (name, share)
        return best


# ----------------------------------------------------------------------- tool level
def _check(job: tuple[str, CorpusConfig, bool]) -> dict[str, Any]:
    """Run the tools on one candidate. ``accepted`` is false with a ``reason`` on failure."""
    text, config, use_yosys = job
    row: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "iverilog": False,
        "parsed": None,
        "graph": None,
    }
    try:
        if (error := compile_verilog({DESIGN_FILE: text})) is not None:
            return {**row, "reason": "iverilog", "detail": error}
        row["iverilog"] = True
        try:
            with time_limit(config.analysis_seconds):
                parse_design({DESIGN_FILE: text})
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - decision D2 counts every front-end failure
            detail = f"{type(exc).__name__}: {exc}"
            return {**row, "parsed": False, "reason": "frontend", "detail": detail[:200]}
        row["parsed"] = True
        try:
            # The corpus keeps the author's notation: the prompts show these texts.
            layout = format_verilog(text, notation=False)
            canonical = layout.text
            before = [t.text for t in source_tokens(text)]
            if [t.text for t in source_tokens(canonical)] != before:
                return {**row, "reason": "format", "detail": "token stream changed"}
        except FormatError as exc:
            return {**row, "reason": "format", "detail": str(exc)}
        if not config.min_lines <= len(layout.lines) <= config.max_lines:
            return {**row, "reason": "canonical_size"}
        if max(map(len, layout.lines)) > 400:
            return {**row, "reason": "long_line"}
        files = {DESIGN_FILE: canonical}
        artifact = parse_design(files)
        info = analyze(artifact)
        if sum(p.width for p in info.data_inputs) < config.min_input_bits:
            return {**row, "reason": "few_inputs"}
        if max(p.width for p in info.ports) > 512:
            return {**row, "reason": "port_width"}
        if use_yosys and (reason := yosys_check(files, info.top)) is not None:
            return {**row, "reason": reason}
        try:
            with time_limit(config.analysis_seconds):
                graph = digraph_from_artifact(artifact)
        except ToolError:
            return {**row, "graph": False, "reason": "graph_too_large"}
        except Exception as exc:  # noqa: BLE001 - part of decision D2 as well
            detail = f"{type(exc).__name__}: {exc}"
            return {**row, "graph": False, "reason": "graph", "detail": detail[:200]}
        row["graph"] = True
        changes = clean_activity(files, info, TestbenchConfig(cycles=_ACTIVITY_CYCLES))
        active = [name for name, count in changes.items() if count >= _ACTIVITY_CYCLES // 100]
        moving = sum(changes[p.name] > 0 for p in info.outputs)
        if moving == 0:
            return {**row, "reason": "inactive_outputs"}
    except DesignError as exc:
        return {**row, "reason": exc.reason, "detail": str(exc)}
    except TopModuleError as exc:
        return {**row, "reason": "top_module", "detail": str(exc)}
    except ToolError as exc:
        return {**row, "reason": "tool", "detail": str(exc)}
    row.update(accepted=True, top=info.top, text=canonical)
    row["meta"] = {
        "code_lines": len(layout.lines),
        "graph_nodes": len(graph.nodes),
        "clock": [info.clock, info.clock_edge],
        "resets": [[r.name, r.active_high] for r in info.resets],
        "input_bits": sum(p.width for p in info.data_inputs),
        "output_bits": sum(p.width for p in info.outputs),
        "registers": len(info.registers),
        "toggling_outputs": moving,
        "active": active,
    }
    return row


def build_corpus(
    source: str | Path,
    output: str | Path,
    report: str | Path,
    hosts: HostIndex,
    config: CorpusConfig | None = None,
    jobs: int = 3,
) -> dict[str, Any]:
    """Select clean designs and write them as samples.

    Args:
        source: the corpus CSV file.
        output: JSON Lines file for the accepted designs.
        report: JSON file for the counts.
        hosts: designs that must not enter the set.
        config: filters and target.
        jobs: worker processes; 1 runs everything in this process.

    Returns:
        The report: rows, rejection counts per stage, and the front end's parse rate among
        files that Icarus Verilog accepts (decision D2).
    """
    config = config or CorpusConfig()
    quick: Counter[str] = Counter()
    kept: dict[str, str] = {}
    rows = 0
    for text in iter_corpus(source):
        rows += 1
        reason = quick_reject(text)
        if reason is None:
            digest = hashlib.sha256(" ".join(_shape([text])).encode()).hexdigest()
            if digest in kept:
                reason = "exact_duplicate"
            else:
                kept[digest] = text
        if reason is not None:
            quick[reason] += 1

    use_yosys = find_tool("yosys") is not None
    duplicates = NearDuplicates(config.duplicate_similarity)
    tool: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    host_hits: Counter[str] = Counter()
    accepted: list[Sample] = []
    compiled = parsed = visited = graphs = graphs_failed = 0
    order = sorted(kept)
    batch = 32 * jobs
    executor = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else InlineExecutor()
    with executor as pool:
        for start in range(0, len(order), batch):
            if len(accepted) >= config.target:
                break
            texts = [kept[d] for d in order[start : start + batch]]
            for row in pool.map(_check, [(t, config, use_yosys) for t in texts], chunksize=4):
                visited += 1
                compiled += row["iverilog"]
                parsed += row["parsed"] is True
                graphs += row["graph"] is True
                graphs_failed += row["graph"] is False
                if row["parsed"] is False or row["reason"] == "graph":
                    failures[_failure_kind(row["detail"])] += 1
                if not row["accepted"]:
                    tool[row["reason"]] += 1
                    continue
                hashes = shingles(row["text"])
                host, share = hosts.closest(hashes)
                if share >= config.host_containment:
                    tool["resembles_test_host"] += 1
                    host_hits[str(host)] += 1
                    continue
                if duplicates.seen(hashes):
                    tool["near_duplicate"] += 1
                    continue
                if len(accepted) >= config.target:
                    continue
                digest = hashlib.sha256(row["text"].encode()).hexdigest()[:12]
                accepted.append(
                    Sample(
                        id=f"g{digest}",
                        dataset="generated",
                        base=f"g{digest}",
                        family=f"g{digest}",
                        files={DESIGN_FILE: row["text"]},
                        top=row["top"],
                        meta={**row["meta"], "host_containment": round(share, 3)},
                    )
                )
    write_samples(output, accepted)
    frequent = dict(failures.most_common(12))
    if rest := failures.total() - sum(frequent.values()):
        frequent["other"] = rest
    result = {
        "source": Path(source).name,
        "source_bytes": Path(source).stat().st_size,
        "config": asdict(config),
        "yosys_checked": use_yosys,
        "test_hosts_indexed": len(hosts),
        "rows": rows,
        "quick_rejected": dict(quick.most_common()),
        "candidates": len(kept),
        "visited": visited,
        "iverilog_ok": compiled,
        "frontend_ok": parsed,
        "frontend_rate": parsed / compiled if compiled else None,
        "graph_ok": graphs,
        "graph_rate": graphs / (graphs + graphs_failed) if graphs + graphs_failed else None,
        "frontend_failures": frequent,
        "tool_rejected": dict(tool.most_common()),
        "test_host_hits": dict(host_hits.most_common()),
        "accepted": len(accepted),
    }
    atomic_write_text(Path(report), json.dumps(result, indent=1) + "\n")
    return result


def _failure_kind(detail: str) -> str:
    """Group error messages: numbers, names and positions removed."""
    detail = detail.split("\n")[0]
    if (before := re.search(r"before: (\S+)", detail)) is not None:
        token = before[1].strip("'\"")
        kind = token if token in KEYWORDS or not token[0].isalpha() else "<name>"
        return f"ParseError before {kind}"
    detail = re.sub(r"['\"][^'\"]*['\"]", "<name>", detail)
    return re.sub(r"\d+", "N", detail)[:80]
