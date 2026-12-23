"""Run an experiment: every model on every fold with every seed, resumable.

A YAML config names the datasets, splits, models and seeds. Each (split, fold, model, seed)
writes one gzipped JSON file with its settings and one record per test design to
``<results>/<split>/<fold>/<model>/seed<k>.json.gz``. A run whose fingerprint (data, labels,
model settings, package versions of the inputs) is unchanged is not repeated. The files are
small and committed, so ``argus exp report`` rebuilds all tables without the datasets.

Config keys (paths are relative to the working directory)::

    results: results/v2/runs
    generated: [data/generated/samples.jsonl]
    external: [data/trusthub/samples.jsonl, data/ghost/samples.jsonl]
    external_canonical: [data/ghost/samples_canonical.jsonl]   # optional, see below
    embeddings: {root: data/emb, model: qwen2.5-coder-1.5b}
    splits: [S1, S2]
    seeds: [0, 1, 2, 3, 4]
    models: [hgb-62, fusion-rgcn]
    train: {epochs: 60}          # optional overrides for the networks
    llm_scores: data/llm/scores.json   # only for llm-prompt
    line_scores: runs/scores     # optional: also store all line scores (large)
    checkpoints: runs/models     # optional: also store the trained networks

Generated hosts that also occur in an ``external`` set are left out of every split
(:func:`argus.external.similarity.contaminated_bases`); each run file lists them. Hosts that are
near-copies of each other get one common ``base``, so no split separates them.
``external_canonical`` holds the external designs renamed and reformatted like the generated
ones. They are tested as extra designs of S4 (dataset ``<name>-canonical``).
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from argus.cache import cache_key
from argus.dataset import Sample, read_samples
from argus.exp.metrics import (
    METRIC_VERSION,
    DesignRecord,
    DesignResult,
    Run,
    best_f1_threshold,
    design_score,
    run_metrics,
)
from argus.exp.prepare import PREPARE_VERSION, Prepared, prepare_all
from argus.exp.registry import SHUFFLED, Detector, embedding_model, make_model, needs
from argus.exp.splits import Fold, make_folds

__all__ = ["ExperimentConfig", "load_run", "load_samples", "run_experiment", "shuffled"]

TOP_K = 5


@dataclass(frozen=True)
class ExperimentConfig:
    """Parsed experiment config; see the module docstring for the keys."""

    generated: tuple[str, ...]
    splits: tuple[str, ...]
    models: tuple[str, ...]
    external: tuple[str, ...] = ()
    external_canonical: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    embeddings: Mapping[str, str] = field(default_factory=dict)
    train: Mapping[str, Any] = field(default_factory=dict)
    results: str = "results/v2/runs"
    llm_scores: str | None = None
    line_scores: str | None = None
    checkpoints: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        """Read a YAML file; unknown keys are errors."""
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(doc) - known
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        for key in ("generated", "external", "external_canonical", "splits", "models", "seeds"):
            if key in doc:
                doc[key] = tuple(doc[key])
        config = cls(**doc)
        for model in config.models:
            if needs(model) and not config.embeddings:
                raise ValueError(f"{path}: model {model!r} needs the `embeddings` key")
        return config


def load_samples(config: ExperimentConfig) -> tuple[list[Sample], list[Sample], dict[str, str]]:
    """Read the datasets of a config.

    Returns:
        The generated samples without overlapping hosts, the external samples, and the hosts left
        out with the test design each one resembles. The ``base`` of a generated sample is its
        group of similar hosts (:func:`argus.external.similarity.host_groups`).
    """
    from argus.external.similarity import contaminated_bases, host_groups

    generated = [s for path in config.generated for s in read_samples(path)]
    external = [s for path in config.external for s in read_samples(path)]
    dropped = contaminated_bases(generated, external) if external else {}
    generated = [s for s in generated if s.base not in dropped]
    groups = host_groups(generated)
    generated = [replace(s, base=groups[s.base]) for s in generated]
    for path in config.external_canonical:
        external += [
            replace(s, id=f"{s.id}@canonical", dataset=f"{s.dataset}-canonical")
            for s in read_samples(path)
        ]
    return generated, external, {base: overlap.id for base, overlap in sorted(dropped.items())}


def shuffled(samples: Sequence[Prepared], seed: int) -> list[Prepared]:
    """The samples with line, node and design labels permuted across all of them."""
    rng = np.random.default_rng(seed)
    lines = rng.permutation(np.concatenate([p.y_line for p in samples]))
    nodes = rng.permutation(np.concatenate([p.y_node for p in samples]))
    designs = rng.permutation([p.sample.is_trojan for p in samples])
    out = []
    line = node = 0
    for p, trojan in zip(samples, designs, strict=True):
        out.append(
            replace(
                p,
                sample=replace(
                    p.sample,
                    is_trojan=bool(trojan),
                    trojan_lines={},
                    trojan_type=None,
                ),
                y_line=lines[line : line + len(p.y_line)],
                y_node=nodes[node : node + len(p.y_node)],
            )
        )
        line += len(p.y_line)
        node += len(p.y_node)
    return out


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def _environment() -> dict[str, str]:
    import sklearn

    out = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "scikit-learn": sklearn.__version__,
        "commit": _git_commit(),
    }
    try:
        import torch
    except ImportError:
        return out
    out["torch"] = torch.__version__
    out["device"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    return out


def _write_run(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    # A fixed time stamp keeps the bytes of an identical result identical.
    temporary.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    os.replace(temporary, path)


def load_run(path: str | Path) -> tuple[dict[str, Any], Run]:
    """Read a result file: its settings and the :class:`~argus.exp.metrics.Run`."""
    doc = json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
    columns = doc.pop("records")
    names = columns.pop("line_metrics")
    records = [
        DesignRecord(design, base, bool(trojan), score, dict(zip(names, lines, strict=True)), group)
        if lines
        else DesignRecord(design, base, bool(trojan), score, {}, group)
        for design, base, trojan, score, lines, group in zip(
            *(columns[k] for k in ("design", "base", "is_trojan", "score", "lines", "group")),
            strict=True,
        )
    ]
    return doc, Run(records, doc["threshold"])


def _columns(records: Iterable[DesignRecord]) -> dict[str, Any]:
    records = list(records)
    names = next((list(r.lines) for r in records if r.lines), [])
    return {
        "design": [r.design for r in records],
        "base": [r.base for r in records],
        "group": [r.group for r in records],
        "is_trojan": [int(r.is_trojan) for r in records],
        "score": [float(f"{r.score:.7g}") for r in records],
        "line_metrics": names,
        "lines": [[float(f"{r.lines[n]:.6g}") for n in names] if r.lines else [] for r in records],
    }


class _Data:
    """Prepared samples and embeddings of an experiment, loaded once."""

    def __init__(self, config: ExperimentConfig, jobs: int | None) -> None:
        self.generated, self.external, self.dropped = load_samples(config)
        prepared, self.failed = prepare_all([*self.generated, *self.external], jobs)
        self.prepared = {p.sample.id: p for p in prepared}
        self.generated = [s for s in self.generated if s.id in self.prepared]
        self.external = [s for s in self.external if s.id in self.prepared]
        self.config = config
        self._texts: dict[str, Any] = {}
        self._loaded: str | None = None

    def texts(self, ids: Iterable[str], model: str) -> dict[str, Any]:
        """Line embeddings of samples; missing ones are an error, not a silent zero."""
        from argus.text.embed import load_embeddings

        if model != self._loaded:  # keep one kind in memory, they are large
            self._texts, self._loaded = {}, model
        ids = list(ids)
        for sample_id in ids:
            if sample_id not in self._texts:
                found = load_embeddings(
                    self.prepared[sample_id].sample.files,
                    model,
                    self.config.embeddings["root"],
                )
                if found is None:
                    raise FileNotFoundError(
                        f"no {model} embeddings for {sample_id}; run `argus text embed` first"
                    )
                self._texts[sample_id] = found
        return {i: self._texts[i] for i in ids}


def _cluster(sample: Sample) -> str:
    """Unit of the bootstrap: the host group, or for external designs the host family.

    Trust-Hub has several versions of one host, and one repository gives many clean IP designs;
    they are not independent.
    """
    if sample.dataset == "generated":
        return sample.base
    return f"{sample.dataset.removesuffix('-canonical')}:{sample.family}"


def _data_key(data: _Data, fold: Fold) -> str:
    """Hash of the designs, labels and partition of a fold, independent of the model."""

    def content(ids: Sequence[str]) -> str:
        rows = []
        for i in ids:
            s = data.prepared[i].sample
            rows.append([
                s.id, s.content_key, s.to_dict()["trojan_lines"], s.is_trojan, s.trojan_type,
                s.dataset, _cluster(s),
            ])  # fmt: skip
        return json.dumps(rows)

    return cache_key({part: content(getattr(fold, part)) for part in ("train", "val", "test")}, {})


def _fingerprint(config: ExperimentConfig, data: _Data, fold: Fold, model: str, seed: int) -> str:
    """Hash of everything that decides the result of a run."""
    from argus.exp.registry import MODEL_VERSION, settings
    from argus.text.embed import EMBEDDING_VERSION
    from argus.trusthub import GRAPH_VERSION

    embeddings = embedding_model(model, config.embeddings.get("model"))
    scores = {}
    if model.split("/")[0] == "llm-prompt" and config.llm_scores:
        scores["llm"] = Path(config.llm_scores).read_text(encoding="utf-8")
    return cache_key(
        {"data": _data_key(data, fold), **scores},
        {
            "model": model,
            "seed": seed,
            "embeddings": [embeddings, EMBEDDING_VERSION] if embeddings else None,
            "settings": settings(model, config.train),
            "versions": [MODEL_VERSION, METRIC_VERSION, PREPARE_VERSION, GRAPH_VERSION, TOP_K],
        },
    )


def _run_one(
    config: ExperimentConfig, data: _Data, fold: Fold, name: str, seed: int, fingerprint: str
) -> dict[str, Any]:
    train = [data.prepared[i] for i in fold.train]
    val = [data.prepared[i] for i in fold.val]
    embeddings = embedding_model(name, config.embeddings.get("model"))
    ids = [*fold.train, *fold.val, *fold.test]
    texts = data.texts(ids, embeddings) if embeddings else {}
    model: Detector = make_model(name, config.train, config.llm_scores)
    start = time.perf_counter()
    if SHUFFLED in name.split("/"):
        model.fit(shuffled(train, seed), shuffled(val, seed + 1), texts, seed=seed)
    else:
        model.fit(train, val, texts, seed=seed)
    fit_seconds = time.perf_counter() - start

    def scores(p: Prepared) -> np.ndarray:
        return model.predict(p, texts.get(p.sample.id))

    val_scores = np.array([design_score(scores(p)[p.ranked], TOP_K) for p in val])
    threshold = best_f1_threshold(np.array([p.sample.is_trojan for p in val]), val_scores)
    records: list[DesignRecord] = []
    kept: dict[str, Any] = {}
    start = time.perf_counter()
    for sample_id in fold.test:
        p = data.prepared[sample_id]
        line_scores = scores(p)
        result = DesignResult(
            p.sample.id,
            _cluster(p.sample),
            p.sample.is_trojan,
            line_scores[p.ranked],
            p.y_line[p.ranked],
            p.sample.dataset,
            p.has_node[p.ranked],
        )
        records.append(DesignRecord.of(result, TOP_K))
        kept[sample_id] = line_scores.astype(np.float32)
    predict_seconds = time.perf_counter() - start
    stem = Path(fold.split) / fold.name / name.replace("/", "+") / f"seed{seed}"
    if config.line_scores:
        path = Path(config.line_scores) / stem.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **kept)
    if config.checkpoints and hasattr(model, "save"):
        model.save(
            Path(config.checkpoints) / stem.with_suffix(".pt"),
            {"threshold": threshold, "embeddings": embeddings or ""},
        )
    return {
        "split": fold.split,
        "fold": fold.name,
        "model": name,
        "seed": seed,
        "fingerprint": fingerprint,
        "data_key": _data_key(data, fold),
        "threshold": threshold,
        "top_k": TOP_K,
        "n_train": len(train),
        "n_val": len(val),
        "hosts_left_out": data.dropped,
        "not_prepared": data.failed,
        "embeddings": embeddings,
        "train": dict(config.train),
        "epochs": len(getattr(model, "history", [])),
        "fit_seconds": round(fit_seconds, 2),
        "predict_seconds_per_design": round(predict_seconds / max(1, len(fold.test)), 5),
        "environment": _environment(),
        "records": _columns(records),
    }


def run_experiment(
    config: ExperimentConfig, jobs: int | None = None, force: bool = False
) -> list[Path]:
    """Run what is missing or outdated; returns the result files of the whole experiment."""
    data = _Data(config, jobs)
    for sample_id, error in data.failed.items():
        print(f"not prepared: {sample_id}: {error}", flush=True)
    if data.dropped:
        print(f"{len(data.dropped)} generated hosts left out (also in a test set)", flush=True)
    paths = []
    for split in config.splits:
        for seed in config.seeds:
            for fold in make_folds(split, data.generated, data.external, seed):
                for name in config.models:
                    path = (
                        Path(config.results)
                        / fold.split
                        / fold.name
                        / name.replace("/", "+")
                        / f"seed{seed}.json.gz"
                    )
                    paths.append(path)
                    fingerprint = _fingerprint(config, data, fold, name, seed)
                    if path.is_file() and not force:
                        found, _ = load_run(path)
                        if found["fingerprint"] == fingerprint:
                            continue
                    doc = _run_one(config, data, fold, name, seed, fingerprint)
                    _write_run(path, doc)
                    _, run = load_run(path)
                    m = run_metrics(run)
                    print(
                        f"{split}/{fold.name} {name} seed {seed}: "
                        f"AUROC {m['design_auroc']:.3f}, "
                        f"top-5% lines {m.get('line_top5pct_recall', float('nan')):.3f} "
                        f"({doc['fit_seconds']:.0f} s)",
                        flush=True,
                    )
    return paths
