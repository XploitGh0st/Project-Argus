"""``argus text``: normalize designs and compute line embeddings.

Examples::

    argus text normalize rtl/top.v rtl/uart.v
    argus text embed --samples a.jsonl b.jsonl --model qwen2.5-coder-1.5b --root data/emb
    argus text embed --trusthub data/trusthub --model hash --root data/emb
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path

__all__ = ["add_cli"]


def _designs(samples: Sequence[str], trusthub: str | None) -> Iterator[Mapping[str, str]]:
    from argus.dataset import read_samples
    from argus.trusthub import VARIANTS, design_files, load_benchmarks

    for path in samples:
        for sample in read_samples(path):
            yield sample.files
    if trusthub is not None:
        for benchmark in load_benchmarks(trusthub):
            for variant in VARIANTS:
                folder = benchmark.folder(variant)
                if folder is not None:
                    yield design_files(folder)


def _cmd_embed(args: argparse.Namespace) -> int:
    from argus.text.embed import create_embedder, embed_designs

    if not args.samples and args.trusthub is None:
        print("error: give --samples and/or --trusthub", file=sys.stderr)
        return 2
    missing = [p for p in args.samples if not Path(p).is_file()]
    if missing:
        print(f"error: no such file: {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        embedder = create_embedder(args.model, device=args.device, batch_tokens=args.batch_tokens)
        run = embed_designs(
            islice(_designs(args.samples, args.trusthub), args.limit),
            embedder,
            args.root,
            progress=lambda seen, written: print(f"{seen} designs, {written} embedded", flush=True),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"model      : {run.model_key} ({run.dtype} on {run.device_name})")
    print(f"designs    : {run.designs} ({run.embedded} embedded, rest already stored)")
    print(f"lines      : {run.lines} ({run.lines_computed} computed, rest reused)")
    print(f"seconds    : {run.seconds}")
    if run.peak_memory_mb is not None:
        print(f"GPU memory : {run.peak_memory_mb} MB")
    print(f"written    : {Path(args.root) / run.model_key}")
    return 0


def _cmd_normalize(args: argparse.Namespace) -> int:
    from argus.text.normalize import normalize_design

    try:
        files = {
            name: Path(name).read_text(encoding="utf-8", errors="replace") for name in args.files
        }
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(normalize_design(files).text, end="")
    return 0


def add_cli(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``text`` command group to the ``argus`` parser."""
    group = subparsers.add_parser("text", help="name-free text and line embeddings")
    commands = group.add_subparsers(dest="text_command", required=True)

    n = commands.add_parser("normalize", help="print a design as the text models see it")
    n.add_argument("files", nargs="+", help="Verilog file(s) of one design")
    n.set_defaults(func=_cmd_normalize)

    e = commands.add_parser("embed", help="compute line embeddings; skips designs already stored")
    e.add_argument("--samples", nargs="+", default=[], help="sample files (JSON Lines)")
    e.add_argument("--trusthub", default=None, help="also embed Trust-Hub, e.g. data/trusthub")
    e.add_argument(
        "--model",
        required=True,
        help="hash, qwen2.5-coder-1.5b, verilog-coder-1.5b or codev-qw-7b; append -4bit to "
        "load a model in 4-bit",
    )
    e.add_argument("--root", default="data/emb", help="output folder (default: data/emb)")
    e.add_argument("--device", default=None, help="PyTorch device (default: GPU if present)")
    e.add_argument(
        "--batch-tokens", type=int, default=8192, help="tokens per batch (default: 8192)"
    )
    e.add_argument("--limit", type=int, default=None, help="stop after this many designs")
    e.set_defaults(func=_cmd_embed)
