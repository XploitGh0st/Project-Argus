"""Baseline: ask an open language model which lines belong to a Trojan (zero-shot).

The model sees the same normalized text as the embeddings (no comments, neutral names), one
module at a time, long modules in windows. It answers with line numbers and a confidence. The
result is a score file for :class:`argus.ml.baselines.PrecomputedScores`. Replies are cached by
their prompt, so unchanged modules of a design family are asked once and a run can be resumed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from argus.cache import atomic_write_text
from argus.datagen.llm import LLMClient, SamplingParams
from argus.dataset import Sample
from argus.text.normalize import localize_names, normalize_design

__all__ = ["parse_answer", "prompt_windows", "score_samples"]

WINDOW_LINES = 160
OVERLAP_LINES = 20

_SYSTEM = (
    "You are a hardware security expert who reviews Verilog RTL for hardware Trojans: small "
    "malicious circuits with a rarely activated trigger (a rare value, a counter, a hidden "
    "sequence) and a payload that corrupts, leaks or disables something."
)
_QUESTION = (
    "Names were replaced and comments removed. Lines are numbered. List the lines that most "
    "likely belong to a hardware Trojan. Answer with one line per suspicious source line in the "
    "form `LINE: CONFIDENCE`, with a confidence from 0 to 100, at most 15 lines, and nothing "
    "else. If the code looks clean, answer `NONE`.\n\n"
)
_ANSWER = re.compile(r"^\W*(?:line\s*)?(\d+)\s*[:=,-]\s*(\d+(?:\.\d+)?)", re.IGNORECASE | re.M)
_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=200)


def prompt_windows(lines: Sequence[str]) -> Iterator[tuple[int, list[dict[str, str]]]]:
    """Prompts for the normalized lines of one module.

    Yields:
        ``(offset, messages)``; line ``n`` of an answer is ``lines[offset + n - 1]``.
    """
    start = 0
    while True:
        window = lines[start : start + WINDOW_LINES]
        code = "\n".join(f"{i}: {line}" for i, line in enumerate(window, start=1))
        yield (
            start,
            [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"{_QUESTION}```verilog\n{code}\n```"},
            ],
        )
        if start + WINDOW_LINES >= len(lines):
            return
        start += WINDOW_LINES - OVERLAP_LINES


def parse_answer(text: str, n_lines: int) -> dict[int, float]:
    """Line number to confidence in ``[0, 1]``; numbers outside the window are ignored."""
    out: dict[int, float] = {}
    for match in _ANSWER.finditer(text):
        number, confidence = int(match.group(1)), min(100.0, float(match.group(2))) / 100
        if 1 <= number <= n_lines:
            out[number] = max(out.get(number, 0.0), confidence)
    return out


def _score_sample(sample: Sample, client: LLMClient) -> dict[str, float]:
    design = normalize_design(sample.files)
    scores: dict[str, float] = {}
    for first, last in design.segments:
        lines = localize_names(design.lines[first:last])
        if len(lines) < 3:  # directives between modules
            continue
        for offset, messages in prompt_windows(lines):
            reply = client.chat(messages, _PARAMS, seed=0)
            size = min(WINDOW_LINES, len(lines) - offset)
            for number, score in parse_answer(reply.text, size).items():
                name, line = design.line_map[first + offset + number - 1]
                key = f"{name}:{line}"
                scores[key] = max(scores.get(key, 0.0), score)
    return scores


def score_samples(
    samples: Iterable[Sample], client: LLMClient, out: str | Path, workers: int = 4
) -> dict[str, dict[str, float]]:
    """Score every sample and write ``{sample id: {"file:line": score}}`` to ``out``.

    Raises:
        argus.datagen.llm.LLMError: a reply is not cached and the server is not usable.
    """
    samples = list(samples)
    done = 0
    result: dict[str, dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sample, scores in zip(
            samples, pool.map(lambda s: _score_sample(s, client), samples), strict=True
        ):
            result[sample.id] = scores
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(samples)} designs", flush=True)
    atomic_write_text(Path(out), json.dumps(result, indent=0) + "\n")
    return result
