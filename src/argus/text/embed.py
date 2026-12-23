"""One vector per code line and per module, from a code language model or a hashed bag of n-grams.

Every module of a normalized design (:mod:`argus.text.normalize`) is tokenized once. Long
modules are cut into overlapping windows at line boundaries; the overlap is context only, so
each token is pooled exactly once. A line vector is the mean of the last hidden states of the
line's tokens and a module vector is the mean over the module's tokens.

Results are stored as ``<root>/<model key>/<sha256 of the normalized text>.npz``. Files are
written atomically and existing ones are skipped, so an interrupted run can be repeated. The
folder also holds ``meta.json`` (the settings that change the vectors; a run with other
settings is refused) and ``runs.jsonl`` (time, tokens and memory of every group of designs).

PyTorch and transformers are imported only when a language model is loaded; the ``hash``
model needs neither.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import zipfile
import zlib
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from argus.cache import atomic_write_text
from argus.text.normalize import NormalizedDesign, localize_names, normalize_design

__all__ = [
    "MODELS",
    "EmbedRun",
    "Embedder",
    "HashingEmbedder",
    "LineEmbeddings",
    "ModelSpec",
    "SegmentEmbedding",
    "TransformerEmbedder",
    "Window",
    "create_embedder",
    "embed_designs",
    "embedding_path",
    "load_embeddings",
    "model_spec",
    "plan_windows",
    "read_runs",
]

#: Bump when the vectors of an unchanged design change (2: one notation of literals).
EMBEDDING_VERSION = 2

_QUANTIZED_SUFFIX = "-4bit"


# ------------------------------------------------------------------------------- models
@dataclass(frozen=True)
class ModelSpec:
    """A pinned Hugging Face model.

    Attributes:
        repo: Hugging Face repository.
        revision: commit of the repository.
        license: license stated by the repository.
        load_in_4bit: load with bitsandbytes NF4 (CUDA only) instead of 16-bit floats.
    """

    repo: str
    revision: str
    license: str
    load_in_4bit: bool = False


#: Language models by key. Any key also exists as ``<key>-4bit``.
MODELS: Mapping[str, ModelSpec] = {
    "qwen2.5-coder-1.5b": ModelSpec(
        "Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b", "apache-2.0"
    ),
    "verilog-coder-1.5b": ModelSpec(
        "henil08/verilog-coder-1.5b", "d989f2896b0670e679bd311e443fd922b213d2bc", "apache-2.0"
    ),
    "codev-qw-7b": ModelSpec(
        "yang-z/CodeV-QW-7B",
        "834d901ba64446980cf6092e4456e90fecfbf288",
        "apache-2.0",
        load_in_4bit=True,
    ),
}


def model_spec(model_key: str) -> ModelSpec:
    """The model of a key of :data:`MODELS`, or of ``<key>-4bit``.

    Raises:
        ValueError: unknown key.
    """
    if model_key in MODELS:
        return MODELS[model_key]
    base = model_key.removesuffix(_QUANTIZED_SUFFIX)
    if base in MODELS:
        spec = MODELS[base]
        return ModelSpec(spec.repo, spec.revision, spec.license, load_in_4bit=True)
    known = ", ".join(["hash", *MODELS])
    raise ValueError(f"unknown model {model_key!r}; known: {known} (or <key>{_QUANTIZED_SUFFIX})")


@dataclass(frozen=True)
class SegmentEmbedding:
    """Vectors of one module.

    Attributes:
        lines: ``[n_lines, d]``, float16.
        mean: ``[d]``, float32, mean over the module's tokens.
        tokens: number of tokens, the weight of the module in the design mean.
    """

    lines: NDArray[np.float16]
    mean: NDArray[np.float32]
    tokens: int


class Embedder(Protocol):
    """Anything that turns modules (lists of normalized lines) into vectors."""

    key: str
    device: str
    dtype: str

    def settings(self) -> dict[str, Any]:
        """Everything that changes the vectors of a given text."""

    def embed(self, segments: Sequence[Sequence[str]]) -> list[SegmentEmbedding]:
        """Vectors of each segment; every segment has at least one line."""

    def peak_memory_mb(self) -> float | None:
        """Largest GPU memory allocated since the model was loaded, ``None`` without a GPU."""


def _half(values: NDArray[Any]) -> NDArray[np.float16]:
    """Convert to float16 and refuse values it cannot hold."""
    with np.errstate(over="ignore"):
        half = values.astype(np.float16)
    if not np.isfinite(half).all():
        raise FloatingPointError(
            "the model produced non-finite hidden states; use bfloat16 or a CPU run"
        )
    return half


# ------------------------------------------------------------------------------- hashing
class HashingEmbedder:
    """Token and character n-gram hashing with a fixed random projection.

    Needs no model, download or GPU: a fallback for machines without them and a cheap baseline
    that shows what a language model adds. Names carry no information after normalization, so
    all of them count as the same token. A line sees nothing outside itself.
    """

    key = "hash"
    device = "cpu"
    dtype = "float32"
    _BUCKETS = 1 << 15
    _TOKEN = re.compile(r"[`$]?\w+|[^\w\s]+")
    _NAME = re.compile(r"\bs\d+\b")

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        # RandomState, unlike Generator, guarantees the same stream in every NumPy version.
        signs = np.random.RandomState(0).randint(0, 2, size=(self._BUCKETS, dim))
        self._projection = ((2 * signs - 1) / np.sqrt(dim)).astype(np.float32)
        self._bucket: dict[str, int] = {}

    def settings(self) -> dict[str, Any]:
        """See :class:`Embedder`."""
        return {"version": EMBEDDING_VERSION, "model": self.key, "dim": self.dim}

    def peak_memory_mb(self) -> float | None:
        """See :class:`Embedder`."""
        return None

    def _features(self, line: str) -> tuple[Counter[int], int]:
        text = self._NAME.sub("s", line)
        tokens = self._TOKEN.findall(text)
        grams = [f"1{t}" for t in tokens]
        grams += [f"2{a} {b}" for a, b in zip(["^", *tokens], [*tokens, "$"], strict=True)]
        grams += [f"3{text[i : i + 3]}" for i in range(len(text) - 2)]
        counts: Counter[int] = Counter()
        for gram in grams:
            bucket = self._bucket.get(gram)
            if bucket is None:
                bucket = zlib.crc32(gram.encode("utf-8")) % self._BUCKETS
                self._bucket[gram] = bucket
            counts[bucket] += 1
        return counts, len(tokens)

    def embed(self, segments: Sequence[Sequence[str]]) -> list[SegmentEmbedding]:
        """See :class:`Embedder`."""
        index: dict[str, int] = {}
        for segment in segments:
            for line in segment:
                index.setdefault(line, len(index))
        columns: list[int] = []
        values: list[float] = []
        offsets = [0]
        weights = np.zeros(len(index), dtype=np.int64)
        for row, line in enumerate(index):
            counts, weights[row] = self._features(line)
            columns.extend(counts)
            values.extend(np.log1p(list(counts.values())))
            offsets.append(len(columns))
        matrix = sparse.csr_matrix(
            (np.asarray(values, dtype=np.float32), columns, offsets),
            shape=(len(index), self._BUCKETS),
        )
        vectors = np.asarray(matrix @ self._projection)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        out = []
        for segment in segments:
            rows = [index[line] for line in segment]
            weight = np.maximum(weights[rows], 1)
            lines = vectors[rows]
            mean = (lines * weight[:, None]).sum(axis=0) / weight.sum()
            out.append(SegmentEmbedding(_half(lines), mean.astype(np.float32), int(weight.sum())))
        return out


# ------------------------------------------------------------------------------- transformers
@dataclass(frozen=True)
class Window:
    """Token range ``[start, stop)`` of one forward pass; ``[start, first)`` is only context."""

    start: int
    first: int
    stop: int


def plan_windows(line_of_token: NDArray[np.int64], size: int, overlap: int) -> list[Window]:
    """Cut a token sequence into windows at line boundaries.

    Args:
        line_of_token: non-decreasing line index of every token.
        size: most tokens per window.
        overlap: most tokens repeated from the previous window as context.

    Returns:
        Windows whose ``[first, stop)`` ranges partition the tokens. A line longer than a
        window is cut inside the line.
    """
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in 0..{size - 1}, not {overlap}")
    total = len(line_of_token)
    starts = np.flatnonzero(np.diff(line_of_token, prepend=-1))
    windows = []
    first = 0
    while first < total:
        start = max(0, first - overlap)
        inside = starts[(starts >= start) & (starts <= first)]
        if len(inside):
            start = int(inside[0])
        stop = min(total, start + size)
        if stop < total:
            inside = starts[(starts > first) & (starts <= stop)]
            if len(inside):
                stop = int(inside[-1])
        windows.append(Window(start, first, stop))
        first = stop
    return windows


class TransformerEmbedder:
    """Mean-pooled last hidden states of a Hugging Face model.

    Args:
        key: name of the model folder below the embedding root.
        model: a base model that returns ``last_hidden_state``.
        tokenizer: its fast tokenizer (offset mapping is required).
        identity: the settings that identify the weights, stored in ``meta.json``.
        window: most tokens per forward pass, without the prefix token.
        overlap: context tokens repeated from the previous window.
        batch_tokens: most padded tokens per batch; halved automatically if the GPU is full.
    """

    def __init__(
        self,
        key: str,
        model: Any,
        tokenizer: Any,
        identity: Mapping[str, Any],
        *,
        window: int = 2048,
        overlap: int = 256,
        batch_tokens: int = 8192,
    ) -> None:
        self.key = key
        self._model = model
        self._tokenizer = tokenizer
        self._identity = dict(identity)
        self._window = window
        self._overlap = overlap
        self._batch_tokens = batch_tokens
        parameter = next(model.parameters())
        self.device = str(parameter.device)
        self.dtype = (
            "nf4" if identity.get("load_in_4bit") else str(parameter.dtype).removeprefix("torch.")
        )
        candidates = (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
        prefix = next((t for t in candidates if t is not None), None)
        if prefix is None:
            raise ValueError(f"{key}: the tokenizer has no bos, eos or pad token")
        # The hidden state of the first position is an outlier in decoder models (it can be
        # orders of magnitude larger), so every window starts with a token that is not pooled.
        self._prefix = int(prefix)

    def settings(self) -> dict[str, Any]:
        """See :class:`Embedder`."""
        return {
            "version": EMBEDDING_VERSION,
            **self._identity,
            "window": self._window,
            "overlap": self._overlap,
        }

    def peak_memory_mb(self) -> float | None:
        """See :class:`Embedder`."""
        import torch

        if not self.device.startswith("cuda"):
            return None
        return round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1)

    def _tokenize(self, lines: Sequence[str]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Token ids of a segment and the line index of each token."""
        encoded = self._tokenizer(
            "".join(f"{line}\n" for line in lines),
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        starts = np.cumsum([0, *(len(line) + 1 for line in lines[:-1])])
        first_char = np.asarray([start for start, _ in encoded["offset_mapping"]])
        return ids, np.searchsorted(starts, first_char, side="right") - 1

    def _forward(self, batch: Sequence[tuple[NDArray[np.int64], int]]) -> list[NDArray[Any]]:
        """Hidden states ``[n, d]`` of the last ``n`` tokens of every ``(ids, n)``."""
        import torch

        width = max(len(ids) for ids, _ in batch) + 1
        tokens = np.full((len(batch), width), self._prefix, dtype=np.int64)
        mask = np.zeros_like(tokens)
        for row, (ids, _) in enumerate(batch):
            tokens[row, 1 : len(ids) + 1] = ids
            mask[row, : len(ids) + 1] = 1
        try:
            with torch.inference_mode():
                hidden = self._model(
                    input_ids=torch.from_numpy(tokens).to(self.device),
                    attention_mask=torch.from_numpy(mask).to(self.device),
                    use_cache=False,
                ).last_hidden_state
                return [
                    hidden[row, len(ids) + 1 - n : len(ids) + 1].float().cpu().numpy()
                    for row, (ids, n) in enumerate(batch)
                ]
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        torch.cuda.empty_cache()
        half = len(batch) // 2
        self._batch_tokens = max(self._batch_tokens // 2, 1)
        return self._forward(batch[:half]) + self._forward(batch[half:])

    def _batches(self, sizes: Sequence[int]) -> Iterator[list[int]]:
        """Group windows of similar length; indices into ``sizes``."""
        batch: list[int] = []
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
            if batch and (sizes[batch[0]] + 1) * (len(batch) + 1) > self._batch_tokens:
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch

    def embed(self, segments: Sequence[Sequence[str]]) -> list[SegmentEmbedding]:
        """See :class:`Embedder`."""
        encoded = [self._tokenize(segment) for segment in segments]
        jobs = [
            (s, window)
            for s, (_, line_of) in enumerate(encoded)
            for window in plan_windows(line_of, self._window, self._overlap)
        ]
        sums: list[NDArray[np.float32] | None] = [None] * len(segments)
        for batch in self._batches([w.stop - w.start for _, w in jobs]):
            inputs = []
            for i in batch:
                s, w = jobs[i]
                inputs.append((encoded[s][0][w.start : w.stop], w.stop - w.first))
            for i, hidden in zip(batch, self._forward(inputs), strict=True):
                s, w = jobs[i]
                total = sums[s]
                if total is None:
                    total = np.zeros((len(segments[s]), hidden.shape[1]), dtype=np.float32)
                    sums[s] = total
                line_of = encoded[s][1][w.first : w.stop]
                first_token = np.flatnonzero(np.diff(line_of, prepend=-1))
                total[line_of[first_token]] += np.add.reduceat(hidden, first_token, axis=0)
        return [
            _pool(total, np.bincount(line_of, minlength=len(segment)))
            for total, (_, line_of), segment in zip(sums, encoded, segments, strict=True)
            if total is not None
        ]


def _pool(sums: NDArray[np.float32], counts: NDArray[np.int64]) -> SegmentEmbedding:
    tokens = int(counts.sum())
    mean = (sums.sum(axis=0) / tokens).astype(np.float32)
    # A line whose first character is inside a token of the previous line and that has no
    # token of its own takes the vector of the line that owns that token.
    owner = np.maximum.accumulate(np.where(counts > 0, np.arange(len(counts)), 0))
    lines = sums[owner] / counts[owner][:, None]
    return SegmentEmbedding(_half(lines), mean, tokens)


def _load_transformer(model_key: str, device: str | None, **options: int) -> TransformerEmbedder:
    spec = model_spec(model_key)
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            f"model {model_key!r} needs PyTorch and transformers "
            f"(pip install 'argus-rtl[ml,text]'): {exc}"
        ) from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if native_bf16 else torch.float16
        torch.cuda.reset_peak_memory_stats(device)
    else:
        dtype = torch.bfloat16
    # transformers 5 would replace layers by compiled kernels downloaded from the Hub.
    arguments: dict[str, Any] = {
        "dtype": dtype,
        "device_map": {"": device},
        "use_kernels": False,
    }
    if spec.load_in_4bit:
        if not device.startswith("cuda"):
            raise RuntimeError(f"model {model_key!r} is loaded in 4-bit, which needs a CUDA GPU")
        arguments["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    # Only safetensors weights and no code from the repository are ever loaded.
    model = AutoModel.from_pretrained(
        spec.repo, revision=spec.revision, use_safetensors=True, **arguments
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, use_fast=True)
    identity = {"model": spec.repo, "revision": spec.revision, "load_in_4bit": spec.load_in_4bit}
    return TransformerEmbedder(model_key, model, tokenizer, identity, **options)


def create_embedder(
    model_key: str, *, device: str | None = None, batch_tokens: int = 8192
) -> Embedder:
    """The embedder of ``"hash"`` or of a key accepted by :func:`model_spec`.

    Args:
        model_key: see :data:`MODELS`.
        device: PyTorch device; default is the GPU if there is one.
        batch_tokens: most padded tokens per batch.

    Raises:
        ValueError: unknown key.
        RuntimeError: PyTorch or transformers is missing, or a 4-bit model has no GPU.
    """
    if model_key == HashingEmbedder.key:
        return HashingEmbedder()
    return _load_transformer(model_key, device, batch_tokens=batch_tokens)


# ------------------------------------------------------------------------------- storage
@dataclass(frozen=True)
class LineEmbeddings:
    """Vectors of one design.

    Attributes:
        lines: ``[n_code_lines, d]`` float16; row ``i`` is ``argus.dataset.code_lines(files)[i]``.
        module: ``[d]`` float16, mean over all tokens of the design.
        modules: ``[n_modules, d]`` float16, mean over the tokens of each distinct module.
        module_index: ``[n_code_lines]``, row of ``modules`` of every line.
        segment: ``[n_code_lines]``, number of the module occurrence a line is in. Lines
            between modules form their own segments.

    Without the last three, the design counts as one module.
    """

    lines: NDArray[np.float16]
    module: NDArray[np.float16]
    modules: NDArray[np.float16] = None  # type: ignore[assignment]  # set in __post_init__
    module_index: NDArray[np.int32] = None  # type: ignore[assignment]
    segment: NDArray[np.int32] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.modules is None:
            object.__setattr__(self, "modules", self.module[None, :])
            object.__setattr__(self, "module_index", np.zeros(len(self.lines), dtype=np.int32))
            object.__setattr__(self, "segment", np.zeros(len(self.lines), dtype=np.int32))


@dataclass(frozen=True)
class EmbedRun:
    """Cost of a run, or of one group of designs (one line of ``runs.jsonl``).

    Attributes:
        designs: designs seen.
        embedded: designs written; the others were already stored.
        lines: code lines of the written designs.
        lines_computed: lines that went through the model; repeated modules are reused.
        tokens_computed: tokens of those lines.
        seconds: wall time without loading the model.
        peak_memory_mb: largest GPU memory allocated since the model was loaded, or ``None``.
    """

    model_key: str
    device: str
    device_name: str
    dtype: str
    started: str
    designs: int
    embedded: int
    lines: int
    lines_computed: int
    tokens_computed: int
    seconds: float
    peak_memory_mb: float | None


def embedding_path(sha256: str, model_key: str, root: str | Path) -> Path:
    """File of a normalized design (:attr:`NormalizedDesign.sha256`)."""
    return Path(root) / model_key / f"{sha256}.npz"


def _write_npz(path: Path, embeddings: LineEmbeddings) -> None:
    arrays: dict[str, Any] = vars(embeddings)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix="tmp-", suffix=".partial")
    try:
        with os.fdopen(handle, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _read_npz(path: Path) -> LineEmbeddings | None:
    """The stored vectors, or ``None`` if the file is missing or damaged."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return LineEmbeddings(**{name: data[name] for name in LineEmbeddings.__annotations__})
    except (FileNotFoundError, zipfile.BadZipFile, KeyError, ValueError, EOFError):
        return None


def load_embeddings(
    files: Mapping[str, str], model_key: str, root: str | Path
) -> LineEmbeddings | None:
    """Stored vectors of a design, or ``None`` if it has not been embedded.

    Args:
        files: file name to Verilog text, as passed to :func:`embed_designs`.
        model_key: ``"hash"`` or a key of :data:`MODELS`.
        root: embedding root, normally ``data/emb``.
    """
    design = normalize_design(files)
    stored = _read_npz(embedding_path(design.sha256, model_key, root))
    if stored is not None and len(stored.lines) != len(design.lines):
        raise ValueError(
            f"{design.sha256}.npz has {len(stored.lines)} lines, the design {len(design.lines)}"
        )
    return stored


class _SegmentCache:
    """Vectors of the modules seen last, bounded by their size in memory."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._items: OrderedDict[tuple[str, ...], SegmentEmbedding] = OrderedDict()

    def get(self, segment: tuple[str, ...]) -> SegmentEmbedding | None:
        found = self._items.get(segment)
        if found is not None:
            self._items.move_to_end(segment)
        return found

    def put(self, segment: tuple[str, ...], value: SegmentEmbedding) -> None:
        self._items[segment] = value
        self._bytes += value.lines.nbytes
        while self._bytes > self._max_bytes and len(self._items) > 1:
            _, old = self._items.popitem(last=False)
            self._bytes -= old.lines.nbytes


def _assemble(
    design: NormalizedDesign,
    segments: Sequence[tuple[str, ...]],
    vectors: Mapping[tuple[str, ...], SegmentEmbedding],
) -> LineEmbeddings:
    distinct = {segment: row for row, segment in enumerate(dict.fromkeys(segments))}
    lengths = [stop - start for start, stop in design.segments]
    parts = [vectors[segment] for segment in segments]
    weights = np.asarray([part.tokens for part in parts], dtype=np.float64)
    mean = weights @ np.stack([part.mean for part in parts]) / weights.sum()
    return LineEmbeddings(
        lines=np.concatenate([part.lines for part in parts]),
        module=_half(mean),
        modules=_half(np.stack([vectors[segment].mean for segment in distinct])),
        module_index=np.repeat([distinct[s] for s in segments], lengths).astype(np.int32),
        segment=np.repeat(np.arange(len(segments)), lengths).astype(np.int32),
    )


def _check_settings(folder: Path, settings: Mapping[str, Any]) -> None:
    path = folder / "meta.json"
    if not path.is_file():
        atomic_write_text(path, json.dumps(settings, indent=1) + "\n")
        return
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored != settings:
        raise ValueError(f"{folder} was written with other settings: {stored} != {settings}")


def _device_name(device: str) -> str:
    if not device.startswith("cuda"):
        return "cpu"
    import torch

    return str(torch.cuda.get_device_name(device))


def read_runs(model_key: str, root: str | Path) -> list[EmbedRun]:
    """The recorded groups of all runs of a model, oldest first."""
    path = Path(root) / model_key / "runs.jsonl"
    if not path.is_file():
        return []
    return [EmbedRun(**json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x]


def embed_designs(
    designs: Iterable[Mapping[str, str]],
    embedder: Embedder,
    root: str | Path,
    *,
    group_lines: int = 4096,
    cache_bytes: int = 512 * 2**20,
    progress: Callable[[int, int], None] | None = None,
) -> EmbedRun:
    """Embed every design that is not stored yet.

    Designs are processed in groups so that small modules share a batch. Put the versions of
    one base design next to each other: unchanged modules are then reused from memory.

    Args:
        designs: the ``files`` mapping of every design.
        embedder: see :func:`create_embedder`.
        root: embedding root, normally ``data/emb``.
        group_lines: lines collected before the model runs.
        cache_bytes: memory for reusing modules.
        progress: called with (designs seen, designs written) after every group.

    Returns:
        The cost of the whole run. ``runs.jsonl`` gets one line per group as soon as the group
        is stored, so the cost of an interrupted run is not lost.

    Raises:
        ValueError: the folder was written with other settings.
    """
    folder = Path(root) / embedder.key
    _check_settings(folder, embedder.settings())
    cache = _SegmentCache(cache_bytes)
    counts: Counter[str] = Counter()
    recorded: Counter[str] = Counter()
    pending: dict[str, NormalizedDesign] = {}
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = group_clock = time.perf_counter()

    def summary(counted: Counter[str], since: float) -> EmbedRun:
        return EmbedRun(
            model_key=embedder.key,
            device=embedder.device,
            device_name=_device_name(embedder.device),
            dtype=embedder.dtype,
            started=started,
            designs=counted["designs"],
            embedded=counted["embedded"],
            lines=counted["lines"],
            lines_computed=counted["lines_computed"],
            tokens_computed=counted["tokens_computed"],
            seconds=round(time.perf_counter() - since, 3),
            peak_memory_mb=embedder.peak_memory_mb(),
        )

    def flush() -> None:
        nonlocal recorded, group_clock
        split = {
            sha: [localize_names(design.lines[a:b]) for a, b in design.segments]
            for sha, design in pending.items()
        }
        vectors: dict[tuple[str, ...], SegmentEmbedding] = {}
        missing: list[tuple[str, ...]] = []
        for segment in dict.fromkeys(s for segments in split.values() for s in segments):
            found = cache.get(segment)
            if found is None:
                missing.append(segment)
            else:
                vectors[segment] = found
        computed = embedder.embed(missing) if missing else []
        for segment, value in zip(missing, computed, strict=True):
            vectors[segment] = value
            cache.put(segment, value)
            counts["lines_computed"] += len(segment)
            counts["tokens_computed"] += value.tokens
        for sha, design in pending.items():
            _write_npz(
                embedding_path(sha, embedder.key, root),
                _assemble(design, split[sha], vectors),
            )
            counts["embedded"] += 1
            counts["lines"] += len(design.lines)
        pending.clear()
        group = summary(counts - recorded, group_clock)
        with (folder / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(group)) + "\n")
        recorded, group_clock = counts.copy(), time.perf_counter()
        if progress is not None:
            progress(counts["designs"], counts["embedded"])

    for files in designs:
        counts["designs"] += 1
        design = normalize_design(files)
        if not design.lines or design.sha256 in pending:
            continue
        if _read_npz(embedding_path(design.sha256, embedder.key, root)) is not None:
            continue
        pending[design.sha256] = design
        if sum(len(d.lines) for d in pending.values()) >= group_lines:
            flush()
    if pending:
        flush()
    return summary(counts, clock)
