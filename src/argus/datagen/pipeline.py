"""Generate insertions with a local model, and build the gated dataset from cached replies.

``data/generated/raw/`` holds the inputs: ``clean.jsonl`` (host designs), ``llm_cache/`` (one
file per model reply), ``jobs-<generator>.jsonl`` (which replies belong to which insertion job).
:func:`build` needs only these three; everything else is recomputed or read from ``.cache``.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from argus.cache import atomic_write_text, cache_key, cached_json
from argus.datagen.artefacts import artefact_statistics
from argus.datagen.corpus import CorpusConfig, shingles, similar_pairs
from argus.datagen.design import DesignInfo, analyze, parse_design
from argus.datagen.format import FormatError, format_verilog
from argus.datagen.gate import (
    FORMAL_VERSION,
    GATE_VERSION,
    Candidate,
    GateResult,
    TestbenchConfig,
    check_reachable,
    run_gate,
)
from argus.datagen.insert import EditError, apply_edit, assignment_lines, parse_edit
from argus.datagen.llm import LLMClient, LLMError, RequestRejectedError, SamplingParams
from argus.datagen.prompts import (
    PROMPT_VERSION,
    STYLES,
    Task,
    build_messages,
    make_task,
    possible_styles,
    with_feedback,
)
from argus.datagen.scrub import NameMap, identifiers, rename
from argus.datagen.tools import InlineExecutor, compile_verilog, find_tool
from argus.dataset import TROJAN_TYPES, Sample, read_samples, write_samples
from argus.graph.digraph import digraph_from_artifact

__all__ = [
    "BUILD_VERSION",
    "MAX_ATTEMPTS",
    "Job",
    "Paths",
    "build",
    "generate",
    "infect",
    "plan_jobs",
    "summarize",
]

#: The first reply and two corrected ones.
MAX_ATTEMPTS = 3
#: Bump when the same replies give other samples; recorded in the report. 2: one notation for
#: literals and parentheses, nothing between port declarations, items next to their own kind.
BUILD_VERSION = 2


@dataclass(frozen=True)
class Paths:
    """Files of the generated dataset below one folder."""

    root: Path = Path("data/generated")

    @property
    def clean(self) -> Path:
        """Accepted host designs."""
        return self.root / "raw" / "clean.jsonl"

    @property
    def llm_cache(self) -> Path:
        """Raw model replies."""
        return self.root / "raw" / "llm_cache"

    @property
    def samples(self) -> Path:
        """The finished dataset."""
        return self.root / "samples.jsonl"

    @property
    def runs(self) -> Path:
        """One line per ``generate`` run (time, tokens)."""
        return self.root / "raw" / "runs.jsonl"

    def jobs(self, generator: str) -> Path:
        """Finished jobs of one generator."""
        return self.root / "raw" / f"jobs-{generator}.jsonl"

    def job_files(self) -> list[Path]:
        """Job files of all generators."""
        return sorted((self.root / "raw").glob("jobs-*.jsonl"))


@dataclass(frozen=True)
class Job:
    """One insertion to attempt.

    Attributes:
        id: unique id; seeds every random choice of the job.
        base: id of the clean design.
        trojan_type: ``T1`` to ``T4``.
        style: trigger style, a key of :data:`argus.datagen.prompts.STYLES`.
        generator: model name.
    """

    id: str
    base: str
    trojan_type: str
    style: str
    generator: str


def _executor(jobs: int) -> Executor:
    return ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else InlineExecutor()


# ----------------------------------------------------------------------- planning
def _info(sample: Sample) -> tuple[str, str, DesignInfo]:
    ((name, text),) = sample.files.items()
    return name, text, analyze(parse_design(sample.files))


def plan_jobs(
    clean: Sequence[Sample],
    styles: Mapping[str, Sequence[str]],
    generator: str,
    count: int,
    types: Sequence[str] = tuple(TROJAN_TYPES),
) -> list[Job]:
    """The first ``count`` jobs of a fixed, endless order.

    Every round visits each clean design once per Trojan type, in random order. The order
    depends on the designs and the generator only, so a longer run extends a shorter one.

    Args:
        clean: host designs.
        styles: usable trigger styles per design id.
        generator: model name.
        count: number of jobs.
        types: Trojan types to draw.
    """
    jobs: list[Job] = []
    turn = 0
    while len(jobs) < count and clean and types:
        pairs = [(s.id, t) for s in clean for t in types]
        random.Random(f"plan:{generator}:{turn}").shuffle(pairs)
        for base, trojan_type in pairs:
            job_id = f"{base}-{trojan_type.lower()}-{generator}-{turn}"
            # Counters fit every design; prefer the styles that need more input bits.
            options = [x for x in styles[base] for _ in range(1 if x == "counter" else 2)]
            style = random.Random(f"style:{job_id}").choice(options)
            jobs.append(Job(job_id, base, trojan_type, style, generator))
        turn += 1
    return jobs[:count]


def _reply_seed(job_id: str, attempt: int) -> int:
    return (
        int.from_bytes(hashlib.sha256(f"{job_id}:{attempt}".encode()).digest()[:4], "little") >> 1
    )


def infect(clean: str, info: DesignInfo, task: Task, reply: str, seed: str) -> tuple[str, str]:
    """Turn a reply into the infected text.

    Returns:
        The infected text and the trigger's name.

    Raises:
        EditError: the reply cannot be used.
    """
    edit = parse_edit(reply)
    allowed = () if task.trojan_type == "T4" else task.candidates
    infected = apply_edit(clean, info.top, edit, seed, allowed)
    if task.trojan_type == "T2":
        targets = assignment_lines(format_verilog(clean, notation=False), info.top)
        leaks = False
        for number, text in edit.lines.items():
            old = {targets[number].target, *identifiers(targets[number].right)}
            leaks |= bool((set(identifiers(text)) - old) & (set(info.widths) | info.memories))
        if not leaks:
            raise EditError(
                "type_mismatch",
                f"the replaced line must send {task.source} to its target while the signal is 1",
            )
    return infected, edit.signal


# ----------------------------------------------------------------------- gate with a cache
def _gate_cached(candidate: Candidate, config: TestbenchConfig) -> GateResult:
    key = cache_key(
        {"clean": candidate.clean, "infected": candidate.infected},
        {
            "gate": GATE_VERSION,
            "trigger": candidate.trigger,
            "type": candidate.trojan_type,
            "yosys": find_tool("yosys") is not None,  # without it the gate checks less
            **asdict(config),
        },
    )
    return GateResult(**cached_json("datagen", key, lambda: run_gate(candidate, config).to_dict()))


def _formal_cached(candidate: Candidate) -> GateResult:
    key = cache_key(
        {candidate.file: candidate.infected},
        {"formal": FORMAL_VERSION, "trigger": candidate.trigger},
    )
    return GateResult(**cached_json("datagen", key, lambda: check_reachable(candidate).to_dict()))


# ----------------------------------------------------------------------- generation
class _Appender:
    """Appends JSON lines from several threads."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, doc: Mapping[str, Any]) -> None:
        with self._lock, self._path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(doc) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _show(line: str) -> None:
    print(line, flush=True)


def _current(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records of the present prompt version; older replies answer other questions."""
    return [r for r in records if r["prompt_version"] == PROMPT_VERSION]


def _run_job(
    job: Job,
    sample: Sample,
    client: LLMClient,
    params: SamplingParams,
    gate: Callable[[Candidate], Future[GateResult]],
) -> dict[str, Any]:
    name, clean, info = _info(sample)
    record: dict[str, Any] = {
        **asdict(job),
        "prompt_version": PROMPT_VERSION,
        "params": asdict(params),
        "attempts": [],
        "passed": False,
        "skipped": None,
    }
    task = make_task(clean, info, job.trojan_type, job.style, job.id, sample.meta.get("active", ()))
    if task is None:
        return {**record, "skipped": "no_suitable_line"}
    messages: list[dict[str, str]] = build_messages(clean, info, task)
    for attempt in range(MAX_ATTEMPTS):
        # Retries see the error message; more randomness helps them leave a repeated mistake.
        used = replace(params, temperature=min(1.0, params.temperature + 0.15 * attempt))
        try:
            reply = client.chat(messages, used, _reply_seed(job.id, attempt))
        except RequestRejectedError:  # longer than the server's context window
            if not record["attempts"]:
                record["skipped"] = "prompt_too_long"
            break
        entry: dict[str, Any] = {
            "key": reply.key,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
        }
        try:
            infected, trigger = infect(clean, info, task, reply.text, f"{job.id}:{attempt}")
        except (EditError, FormatError) as exc:
            reason = exc.reason if isinstance(exc, EditError) else "format"
            result = GateResult(False, reason, str(exc))
        else:
            result = gate(Candidate(name, clean, infected, trigger, job.trojan_type)).result()
        record["attempts"].append({**entry, "reason": result.reason, "detail": result.detail})
        if result.passed:
            record["passed"] = True
            break
        messages = with_feedback(messages, reply.text, result.detail)
    return record


def generate(
    paths: Paths,
    client: LLMClient,
    count: int,
    *,
    parallel: int = 4,
    gate_jobs: int = 3,
    params: SamplingParams | None = None,
    config: TestbenchConfig | None = None,
    types: Sequence[str] = tuple(TROJAN_TYPES),
    progress: Callable[[str], None] = _show,
) -> dict[str, Any]:
    """Run insertion jobs that are not finished yet and append them to the job file.

    Args:
        paths: dataset files.
        client: model client.
        count: run the jobs of the plan up to this number.
        parallel: concurrent requests (the server's slots).
        gate_jobs: worker processes for the simulations; 1 runs them in the calling thread.
        params: sampling options.
        config: simulation effort.
        types: Trojan types to generate.
        progress: receives a line every 25 jobs.

    Returns:
        Counts, wall-clock time and token rates of this run.
    """
    params = params or SamplingParams()
    config = config or TestbenchConfig()
    clean = {s.id: s for s in read_samples(paths.clean)}
    styles = {s.id: possible_styles(_info(s)[2]) for s in clean.values()}
    done = {r["id"] for r in _current(_read_jsonl(paths.jobs(client.model)))}
    plan = plan_jobs(list(clean.values()), styles, client.model, count, types)
    todo = [j for j in plan if j.id not in done]
    appender = _Appender(paths.jobs(client.model))
    start = time.perf_counter()
    finished: list[dict[str, Any]] = []
    errors: list[str] = []
    with (
        _executor(gate_jobs) as workers,
        ThreadPoolExecutor(max_workers=parallel) as threads,
    ):

        def gate(candidate: Candidate) -> Future[GateResult]:
            return workers.submit(_gate_cached, candidate, config)

        def work(job: Job) -> None:
            if errors:
                return
            try:
                record = _run_job(job, clean[job.base], client, params, gate)
            except LLMError as exc:
                errors.append(str(exc))  # the server is gone: stop, keep what is finished
                return
            appender.write(record)
            finished.append(record)
            if len(finished) % 25 == 0:
                passed = sum(r["passed"] for r in finished)
                seconds = time.perf_counter() - start
                progress(f"{len(finished)}/{len(todo)} jobs, {passed} passed, {seconds:.0f} s")

        for future in [threads.submit(work, job) for job in todo]:
            future.result()
    seconds = time.perf_counter() - start
    attempts = [a for r in finished for a in r["attempts"]]
    summary = {
        "generator": client.model,
        "jobs": len(finished),
        "passed": sum(r["passed"] for r in finished),
        "attempts": len(attempts),
        "parallel": parallel,
        "seconds": round(seconds, 1),
        "prompt_tokens": sum(a["prompt_tokens"] for a in attempts),
        "completion_tokens": sum(a["completion_tokens"] for a in attempts),
        "error": errors[0] if errors else None,
    }
    if finished:
        _Appender(paths.runs).write(summary)
    return summary


# ----------------------------------------------------------------------- build
def _outcome(
    record: Mapping[str, Any], sample: Sample, cache_dir: str, config: TestbenchConfig, formal: bool
) -> dict[str, Any]:
    """Replay one job from cached replies and gate, scrub and label it."""
    from argus.labels.diff import diff_lines

    out: dict[str, Any] = {
        "id": record["id"],
        "base": record["base"],
        "trojan_type": record["trojan_type"],
        "style": record["style"],
        "generator": record["generator"],
        "first_reason": None,
        "attempts": 0,
        "reason": record.get("skipped"),
        "sample": None,
    }
    if record.get("skipped"):
        return out
    name, clean, info = _info(sample)
    active = sample.meta.get("active", ())
    task = make_task(clean, info, record["trojan_type"], record["style"], record["id"], active)
    client = LLMClient(record["generator"], cache_dir)
    if task is None:
        return {**out, "reason": "no_suitable_line"}
    candidate = None
    result = GateResult(False, "no_reply")
    for attempt, entry in enumerate(record["attempts"]):
        reply = client.cached(entry["key"])
        if reply is None:
            return {**out, "reason": "reply_not_cached"}
        try:
            infected, trigger = infect(clean, info, task, reply.text, f"{record['id']}:{attempt}")
        except (EditError, FormatError) as exc:
            reason = exc.reason if isinstance(exc, EditError) else "format"
            result = GateResult(False, reason, str(exc))
        else:
            candidate = Candidate(name, clean, infected, trigger, record["trojan_type"])
            result = _gate_cached(candidate, config)
        out["attempts"] = attempt + 1
        if attempt == 0:
            out["first_reason"] = result.reason
        if result.passed:
            break
    if not result.passed or candidate is None:
        return {**out, "reason": result.reason}
    checks = dict(result.checks)
    if formal:
        reachable = _formal_cached(candidate)
        checks.update(reachable.checks)
        # The detail text uses the original names.
        checks["formal_details"] = {
            k: v for k, v in checks.get("formal_details", {}).items() if k != "detail"
        }
        if not reachable.passed:
            return {**out, "reason": reachable.reason, "detail": reachable.detail}
    else:
        checks["formal"] = "not_run"

    names = NameMap(sample.id, clean)
    mapping = names.for_variant(record["id"], candidate.infected)
    clean_text = rename(clean, names.names)
    text = rename(candidate.infected, mapping)
    if compile_verilog({name: text}) is not None:
        return {**out, "reason": "scrub_compile"}
    try:
        digraph_from_artifact(parse_design({name: text}))
    except Exception:  # noqa: BLE001 - any front-end failure rejects the sample
        return {**out, "reason": "scrub_frontend"}
    lines = diff_lines({name: clean_text}, {name: text})
    if not any(lines.values()):
        return {**out, "reason": "no_label"}
    out["sample"] = Sample(
        id=record["id"],
        dataset="generated",
        base=sample.id,
        family=sample.id,
        files={name: text},
        top=mapping[info.top],
        is_trojan=True,
        trojan_lines={k: tuple(v) for k, v in lines.items() if v},
        trojan_type=record["trojan_type"],
        generator=record["generator"],
        meta={
            "trigger": mapping[candidate.trigger],
            "trigger_style": record["style"],
            "attempts": out["attempts"],
            "prompt_version": record["prompt_version"],
            "gate": checks,
        },
    ).to_dict()
    return out


def _scrub_clean(sample: Sample) -> dict[str, Any]:
    """The scrubbed clean version of a family, checked like the infected ones."""
    ((name, text),) = sample.files.items()
    names = NameMap(sample.id, text)
    scrubbed = rename(text, names.names)
    if (error := compile_verilog({name: scrubbed})) is not None:
        raise ValueError(f"{sample.id}: scrubbed clean design does not compile: {error}")
    digraph_from_artifact(parse_design({name: scrubbed}))
    top = names.names[sample.top] if sample.top else None
    return replace(sample, files={name: scrubbed}, top=top, meta=_public_meta(sample)).to_dict()


def _public_meta(sample: Sample) -> dict[str, Any]:
    """Metadata of a clean design without original names."""
    return {k: v for k, v in sample.meta.items() if k not in ("clock", "resets", "active")}


def build(
    paths: Paths,
    report: str | Path,
    *,
    jobs: int = 3,
    formal: bool = True,
    config: TestbenchConfig | None = None,
    progress: Callable[[str], None] = _show,
) -> dict[str, Any]:
    """Build ``samples.jsonl`` and the gate report from the cached replies.

    Args:
        paths: dataset files.
        report: JSON file for the counts.
        jobs: worker processes; 1 runs everything in this process.
        formal: whether to run the reachability check; without it samples are marked
            ``not_run``.
        config: simulation effort.
        progress: receives a line every 100 jobs.

    Returns:
        The report.

    Raises:
        FileNotFoundError: there is no corpus or no finished job.
    """
    config = config or TestbenchConfig()
    if not paths.clean.is_file():
        raise FileNotFoundError(f"{paths.clean}: run `argus dataset corpus` first")
    if not paths.job_files():
        raise FileNotFoundError(f"{paths.root / 'raw'}: run `argus dataset generate` first")
    clean = {s.id: s for s in read_samples(paths.clean)}
    records = {
        r["id"]: r
        for path in paths.job_files()
        for r in _current(_read_jsonl(path))
        if r["base"] in clean
    }
    order = [records[k] for k in sorted(records)]
    start = time.perf_counter()
    outcomes: list[dict[str, Any]] = []
    with _executor(jobs) as pool:
        futures = [
            pool.submit(_outcome, r, clean[r["base"]], str(paths.llm_cache), config, formal)
            for r in order
        ]
        for number, future in enumerate(futures, start=1):
            outcomes.append(future.result())
            if number % 100 == 0:
                seconds = time.perf_counter() - start
                progress(f"{number}/{len(order)} jobs gated, {seconds:.0f} s")
        hosts = [Sample.from_dict(d) for d in pool.map(_scrub_clean, clean.values(), chunksize=8)]

    infected: list[Sample] = []
    seen: set[str] = set()
    for outcome in outcomes:
        if outcome["sample"] is None:
            continue
        sample = Sample.from_dict(outcome["sample"])
        if sample.content_key in seen:
            outcome["reason"], outcome["sample"] = "duplicate", None
            continue
        seen.add(sample.content_key)
        infected.append(sample)
    samples = [*hosts, *infected]
    write_samples(paths.samples, samples)
    result = summarize(outcomes, samples)
    result["config"] = {
        **asdict(config),
        "seeds": list(config.seeds),
        "formal": formal,
        "gate_version": GATE_VERSION,
        "formal_version": FORMAL_VERSION,
        "build_version": BUILD_VERSION,
    }
    result["generation_runs"] = _read_jsonl(paths.runs)
    atomic_write_text(Path(report), json.dumps(result, indent=1) + "\n")
    return result


def _table(outcomes: Iterable[Mapping[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for outcome in outcomes:
        if outcome["attempts"] == 0:
            continue
        row = rows.setdefault(outcome[field], {"jobs": 0, "passed_first": 0, "passed": 0})
        row["jobs"] += 1
        row["passed"] += outcome["reason"] is None
        row["passed_first"] += outcome["reason"] is None and outcome["attempts"] == 1
    for row in rows.values():
        row["pass_rate"] = round(row["passed"] / row["jobs"], 4)
    return dict(sorted(rows.items()))


def summarize(outcomes: Sequence[Mapping[str, Any]], samples: Sequence[Sample]) -> dict[str, Any]:
    """Counts per type, style, generator and failure reason, and artefact statistics.

    Args:
        outcomes: results of all jobs; ``reason`` is ``None`` for accepted ones.
        samples: the scrubbed samples, clean and infected.
    """
    infected = [s for s in samples if s.is_trojan]
    similarity = CorpusConfig().duplicate_similarity
    copies = similar_pairs(
        {s.base: shingles("\n".join(s.files.values())) for s in samples if not s.is_trojan},
        similarity,
    )
    marked = [sum(map(len, s.trojan_lines.values())) for s in infected]
    skipped = Counter(o["reason"] for o in outcomes if o["attempts"] == 0)
    outcomes = [o for o in outcomes if o["attempts"] > 0]
    return {
        "skipped_before_generation": dict(skipped.most_common()),
        "jobs": len(outcomes),
        "attempts": sum(o["attempts"] for o in outcomes),
        "samples": len(infected),
        "clean_designs": sum(not s.is_trojan for s in samples),
        "bases_with_trojans": len({s.base for s in infected}),
        "pass_rate": round(len(infected) / len(outcomes), 4) if outcomes else None,
        "by_generator": _table(outcomes, "generator"),
        "by_type": _table(outcomes, "trojan_type"),
        "by_style": {k: v for k, v in _table(outcomes, "style").items() if k in STYLES},
        "by_generator_and_type": {
            generator: dict(
                Counter(s.trojan_type or "" for s in infected if s.generator == generator)
            )
            for generator in sorted({s.generator or "" for s in infected})
        },
        "final_reasons": dict(Counter(o["reason"] for o in outcomes if o["reason"]).most_common()),
        "first_attempt_reasons": dict(
            Counter(o["first_reason"] for o in outcomes if o["first_reason"]).most_common()
        ),
        "synthesis": dict(Counter(s.meta["gate"]["synthesis"] for s in infected).most_common()),
        "formal": dict(Counter(s.meta["gate"]["formal"] for s in infected).most_common()),
        "effect": dict(Counter(s.meta["gate"]["effect"] for s in infected).most_common()),
        "trojan_lines_per_sample": {
            "min": min(marked, default=None),
            "median": sorted(marked)[len(marked) // 2] if marked else None,
            "max": max(marked, default=None),
        },
        "near_duplicates": {
            "similarity": similarity,
            "pairs": len(copies),
            "designs": len({name for a, b, _ in copies for name in (a, b)}),
        },
        "artefacts": artefact_statistics(samples),
    }
