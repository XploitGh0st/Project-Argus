"""Line embeddings: alignment, windows, storage, resuming and the hashing model."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from argus.dataset import code_lines
from argus.text.embed import (
    MODELS,
    HashingEmbedder,
    LineEmbeddings,
    SegmentEmbedding,
    TransformerEmbedder,
    create_embedder,
    embed_designs,
    embedding_path,
    load_embeddings,
    model_spec,
    plan_windows,
    read_runs,
)
from argus.text.normalize import localize_names, normalize_design

CLEAN = {
    "top.v": "// host\nmodule top(input a, output y);\n\n  sub u(.p(a), .q(y));\nendmodule\n",
    "sub.v": "module sub(input p, output q);\n  assign q = ~p;\nendmodule\n",
}
INFECTED = {
    **CLEAN,
    "sub.v": "module sub(input p, output q);\n  wire t = p;\n  assign q = ~p ^ t;\nendmodule\n",
}


# ------------------------------------------------------------------------------- windows
@pytest.mark.parametrize("seed", range(20))
def test_windows_partition_the_tokens(seed):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 40, size=int(rng.integers(1, 60)))
    line_of = np.repeat(np.arange(len(lengths)), lengths)
    size = int(rng.integers(8, 64))
    overlap = int(rng.integers(0, size))
    windows = plan_windows(line_of, size, overlap)
    assert windows[0].start == windows[0].first == 0
    assert windows[-1].stop == len(line_of)
    line_starts = set(np.flatnonzero(np.diff(line_of, prepend=-1)))
    for before, after in zip(windows, windows[1:], strict=False):
        assert before.stop == after.first
        assert after.first - overlap <= after.start <= after.first
        if after.first not in line_starts:  # only a line that does not fit is cut
            line = line_of[after.first]
            assert min(line_starts, key=lambda s: abs(line_of[s] - line)) <= before.first
    assert all(w.start <= w.first < w.stop <= w.start + size for w in windows)


def test_window_arguments_are_checked():
    with pytest.raises(ValueError, match="overlap"):
        plan_windows(np.zeros(3, dtype=np.int64), 8, 8)
    assert plan_windows(np.zeros(0, dtype=np.int64), 8, 2) == []


# ------------------------------------------------------------------------------- pooling
class FakeTokenizer:
    """One token per word, symbol or line break; the id is derived from the text."""

    bos_token_id = None
    eos_token_id = 0
    pad_token_id = 0
    pattern = re.compile(r"\w+|[^\w\s]\n?|\n")

    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        found = list(self.pattern.finditer(text))
        return {
            "input_ids": [1 + sum(map(ord, m.group())) % 250 for m in found],
            "offset_mapping": [m.span() for m in found],
        }


def fake_embedder(**options):
    torch = pytest.importorskip("torch")

    class FakeModel(torch.nn.Module):
        """The hidden state is a fixed vector per token id, huge at the first position."""

        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(256, 6)
            self.shapes = []
            self.fail_above = None

        def forward(self, input_ids, attention_mask, use_cache):
            self.shapes.append(tuple(input_ids.shape))
            if self.fail_above is not None and len(input_ids) > self.fail_above:
                raise torch.cuda.OutOfMemoryError("full")
            hidden = self.table(input_ids).clone()
            hidden[:, 0] = 1e6
            hidden[attention_mask == 0] = float("nan")
            return SimpleNamespace(last_hidden_state=hidden)

    torch.manual_seed(0)
    model = FakeModel()
    return TransformerEmbedder("fake", model, FakeTokenizer(), {"model": "fake"}, **options), model


def reference(model, segment):
    """Token mean per line, computed without windows, batches or padding."""
    table = model.table.weight.detach().numpy()
    vectors, tokens = [], []
    for line in segment:
        ids = FakeTokenizer()(line + "\n", add_special_tokens=False)["input_ids"]
        vectors.append(table[ids].mean(axis=0))
        tokens.append(table[ids])
    return np.stack(vectors), np.concatenate(tokens)


@pytest.mark.parametrize(
    "options", [{}, {"window": 16, "overlap": 5, "batch_tokens": 40}, {"window": 3, "overlap": 0}]
)
def test_pooling_matches_the_definition(options):
    embedder, model = fake_embedder(**options)
    segments = [localize_names(normalize_design(d).lines) for d in (CLEAN, INFECTED)]
    segments.append((" ".join(["s1"] * 50) + ";", "endmodule"))
    for segment, result in zip(segments, embedder.embed(segments), strict=True):
        lines, tokens = reference(model, segment)
        np.testing.assert_allclose(result.lines, lines, atol=2e-3)
        np.testing.assert_allclose(result.mean, tokens.mean(axis=0), atol=1e-5)
        assert result.tokens == len(tokens)
    if "window" in options:
        assert max(width for _, width in model.shapes) <= options["window"] + 1


def test_full_gpu_halves_the_batch():
    embedder, model = fake_embedder()
    segments = [(f"assign s{i} = s{i + 1};",) for i in range(8)]
    expected = [r.lines for r in embedder.embed(segments)]
    model.fail_above = 2
    np.testing.assert_array_equal([r.lines for r in embedder.embed(segments)], expected)
    model.fail_above = 0
    with pytest.raises(RuntimeError, match="full"):
        embedder.embed(segments[:1])


def test_non_finite_states_are_refused():
    embedder, model = fake_embedder()
    model.table.weight.data.fill_(1e6)
    with pytest.raises(FloatingPointError, match="non-finite"):
        embedder.embed([("endmodule",)])


def test_tiny_transformer_end_to_end(tmp_path):
    """The real transformers classes: window batches equal one unpadded pass per module."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen2Config(
        vocab_size=256, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    )  # fmt: skip
    torch.manual_seed(0)
    model = transformers.Qwen2Model(config).eval()
    embedder = TransformerEmbedder("tiny", model, FakeTokenizer(), {"model": "tiny"})
    segments = [localize_names(normalize_design(d).lines) for d in (CLEAN, INFECTED)]
    together = embedder.embed(segments)
    for segment, result in zip(segments, together, strict=True):
        alone = embedder.embed([segment])[0]
        np.testing.assert_allclose(alone.lines, result.lines, atol=1e-2)


# ------------------------------------------------------------------------------- hashing
def test_hashing_ignores_names_and_separates_operators():
    lines = ("s1 <= s2 + 8'h01;", "s9 <= s4 + 8'h01;", "s1 <= s2 & 8'h01;")
    result = HashingEmbedder(dim=64).embed([lines])[0]
    np.testing.assert_array_equal(result.lines[0], result.lines[1])
    assert np.abs(result.lines[0] - result.lines[2]).max() > 0.05
    np.testing.assert_allclose(np.linalg.norm(result.lines, axis=1), 1, atol=1e-2)
    assert result.lines.dtype == np.float16


def test_hashing_is_reproducible():
    """Frozen values: stored vectors must stay valid across NumPy versions and platforms."""
    vector = HashingEmbedder(dim=8).embed([("assign s0 = s1;",)])[0].lines[0]
    frozen = [0.02151, 0.6436, 0.2288, -0.1858, -0.2288, -0.5396, -0.393, -0.02151]
    np.testing.assert_allclose(vector, frozen, atol=1e-3)


# ------------------------------------------------------------------------------- storage
class CountingEmbedder(HashingEmbedder):
    """Counts the modules that reach the model and can fail on demand."""

    def __init__(self):
        super().__init__(dim=16)
        self.seen = []
        self.fail_after = None

    def embed(self, segments):
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise KeyboardInterrupt
        self.seen.extend(segments)
        return super().embed(segments)


def test_store_and_load(tmp_path):
    embedder = CountingEmbedder()
    run = embed_designs([CLEAN, INFECTED, CLEAN], embedder, tmp_path)
    assert (run.designs, run.embedded) == (3, 2)
    assert (run.lines, run.lines_computed) == (13, 10)  # `top` is computed once
    assert len(embedder.seen) == 3
    loaded = load_embeddings(INFECTED, "hash", tmp_path)
    assert loaded.lines.shape == (len(code_lines(INFECTED)), 16)
    assert loaded.lines.dtype == np.float16
    assert loaded.module.shape == (16,)
    assert loaded.modules.shape == (2, 16)
    assert loaded.module_index.tolist() == loaded.segment.tolist() == [0, 0, 0, 1, 1, 1, 1]
    expected = HashingEmbedder(dim=16).embed([localize_names(normalize_design(INFECTED).lines[3:])])
    np.testing.assert_array_equal(loaded.lines[3:], expected[0].lines)
    group = read_runs("hash", tmp_path)[0]
    assert (group.embedded, group.lines, group.lines_computed) == (2, 13, 10)
    assert not list(tmp_path.rglob("*.partial"))


def test_missing_and_empty_designs(tmp_path):
    assert load_embeddings(CLEAN, "hash", tmp_path) is None
    run = embed_designs([{"a.v": "// nothing\n"}], HashingEmbedder(dim=16), tmp_path)
    assert (run.designs, run.embedded) == (1, 0)
    assert read_runs("hash", tmp_path) == []


def test_renamed_design_has_the_same_file(tmp_path):
    embed_designs([CLEAN], HashingEmbedder(dim=16), tmp_path)
    renamed = {"x.v": CLEAN["top.v"].replace("top", "Trojan"), "y.v": CLEAN["sub.v"]}
    assert load_embeddings(renamed, "hash", tmp_path) is not None


def test_interrupted_run_resumes(tmp_path):
    first = CountingEmbedder()
    first.fail_after = 1
    with pytest.raises(KeyboardInterrupt):
        embed_designs([CLEAN, INFECTED], first, tmp_path, group_lines=1)
    assert load_embeddings(CLEAN, "hash", tmp_path) is not None
    assert load_embeddings(INFECTED, "hash", tmp_path) is None
    assert read_runs("hash", tmp_path)[0].embedded == 1
    second = CountingEmbedder()
    run = embed_designs([CLEAN, INFECTED], second, tmp_path, group_lines=1)
    assert (run.designs, run.embedded) == (2, 1)
    assert len(second.seen) == 2
    groups = read_runs("hash", tmp_path)
    assert [g.embedded for g in groups] == [1, 1]
    assert sum(g.lines_computed for g in groups) == 13


def test_damaged_file_is_recomputed(tmp_path):
    embed_designs([CLEAN], HashingEmbedder(dim=16), tmp_path)
    path = embedding_path(normalize_design(CLEAN).sha256, "hash", tmp_path)
    path.write_bytes(path.read_bytes()[:100])
    assert load_embeddings(CLEAN, "hash", tmp_path) is None
    assert embed_designs([CLEAN], HashingEmbedder(dim=16), tmp_path).embedded == 1
    assert load_embeddings(CLEAN, "hash", tmp_path) is not None


def test_other_settings_are_refused(tmp_path):
    embed_designs([CLEAN], HashingEmbedder(dim=16), tmp_path)
    assert json.loads((tmp_path / "hash" / "meta.json").read_text())["dim"] == 16
    with pytest.raises(ValueError, match="other settings"):
        embed_designs([CLEAN], HashingEmbedder(dim=32), tmp_path)


def test_module_memory_is_bounded(tmp_path):
    embedder = CountingEmbedder()
    designs = [INFECTED, CLEAN, INFECTED | {"z.v": "module z; endmodule"}]
    embed_designs(designs, embedder, tmp_path, group_lines=1, cache_bytes=1)
    assert len(embedder.seen) == 7  # nothing but the last module is remembered


def test_repeated_modules_share_a_row(tmp_path):
    files = {"a.v": "module a(input x);\nendmodule\nmodule b(input y);\nendmodule\n"}
    embed_designs([files], HashingEmbedder(dim=16), tmp_path)
    loaded = load_embeddings(files, "hash", tmp_path)
    assert loaded is not None
    assert loaded.modules.shape == (1, 16)
    assert loaded.module_index.tolist() == [0, 0, 0, 0]
    assert loaded.segment.tolist() == [0, 0, 1, 1]


def test_plain_construction_is_one_module():
    plain = LineEmbeddings(np.zeros((3, 4), np.float16), np.ones(4, np.float16))
    assert plain.modules.shape == (1, 4)
    assert plain.module_index.tolist() == plain.segment.tolist() == [0, 0, 0]


# ------------------------------------------------------------------------------- models
def test_model_keys():
    assert all(re.fullmatch(r"[0-9a-f]{40}", spec.revision) for spec in MODELS.values())
    assert not model_spec("qwen2.5-coder-1.5b").load_in_4bit
    assert model_spec("qwen2.5-coder-1.5b-4bit").load_in_4bit
    with pytest.raises(ValueError, match="unknown model"):
        model_spec("gpt")
    with pytest.raises(ValueError, match="unknown model"):
        create_embedder("gpt")
    assert create_embedder("hash").key == "hash"


def test_segment_embedding_fields():
    value = HashingEmbedder(dim=8).embed([("endmodule",)])[0]
    assert isinstance(value, SegmentEmbedding)
    assert value.tokens == 1
    np.testing.assert_allclose(value.mean, value.lines[0], atol=1e-3)
