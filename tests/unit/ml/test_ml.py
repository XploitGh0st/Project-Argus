"""Tensor conversion, networks, training and baselines on planted signals."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from argus.exp.metrics import DesignResult, summarize  # noqa: E402
from argus.exp.run import shuffled  # noqa: E402
from argus.ml.baselines import (  # noqa: E402
    LineBoosting,
    NodeBoosting,
    RandomRanking,
    RarityRanking,
)
from argus.ml.models import (  # noqa: E402
    FusionNet,
    RelationalAttention,
    RelationalConv,
    line_logits,
)
from argus.ml.tensors import (  # noqa: E402
    RELATIONS,
    FeatureScaler,
    GraphOptions,
    TextTable,
    collate,
)
from argus.ml.text import TextReducer, neighbour_mean  # noqa: E402
from argus.ml.train import FusionModel, TrainConfig, focal_loss, merge  # noqa: E402

SMALL = TrainConfig(dim=24, layers=2, epochs=25, patience=25, batch_designs=8, text_dim=8)


def evaluate(model, designs, texts):
    results = [
        DesignResult(p.sample.id, p.sample.base, p.sample.is_trojan,
                     model.predict(p, texts[p.sample.id])[p.ranked], p.y_line[p.ranked])
        for p in designs
    ]  # fmt: skip
    return summarize(results)


def table(text):
    return TextTable(text.lines.astype(np.float32), text.module.astype(np.float32))


def batch_of(designs, options, texts=None):
    scaler = FeatureScaler([options.matrix(p) for p in designs])
    tables = None
    if options.use_text:
        tables = [table(texts[p.sample.id]) for p in designs]
    return collate(designs, options, scaler, tables)


def test_collate_layout(designs, texts):
    batch = batch_of(designs[:2], GraphOptions(), texts)
    n, lines = designs[0].n_nodes, len(designs[0].lines)
    assert len(batch.y) == 2 * (n + lines)
    assert batch.is_line.sum() == 2 * lines
    assert batch.edge_index.max() < len(batch.y)
    # A line without graph nodes is still scored, by its line node.
    assert set(batch.pair_line.tolist()) == set(range(2 * lines))
    assert (batch.y[batch.is_line] == batch.y_line).all()
    # on_line edges join a node to the line node of its own line.
    on_line = batch.relation == RELATIONS.index("on_line")
    source, target = batch.edge_index[:, on_line]
    assert (batch.line_of[source] == batch.line_of[target]).all()
    assert batch.is_line[target].all() and not batch.is_line[source].any()


def test_merge_equals_joint_collate(designs, texts):
    options = GraphOptions()
    scaler = FeatureScaler([options.matrix(p) for p in designs[:3]])
    tables = [table(texts[p.sample.id]) for p in designs[:3]]
    joint = collate(designs[:3], options, scaler, tables)
    merged = merge(
        [collate([p], options, scaler, [t]) for p, t in zip(designs, tables, strict=False)]
    )
    for name, value in vars(joint).items():
        assert torch.equal(value, getattr(merged, name)), name


def test_options_select_columns_and_edges(designs):
    p = designs[0]
    assert GraphOptions(rarity_v2=False).matrix(p).shape[1] == 5
    assert GraphOptions(structural=False).matrix(p).shape[1] == 5
    assert GraphOptions(control_dep="none").matrix(p).shape[1] == 5
    assert GraphOptions(control_dep="v1").matrix(p).shape[1] == 5
    assert GraphOptions(legacy_features=True).matrix(p).shape[1] == 3
    # Kinds 3 and 4 are control_dep v2 and v1; a model sees at most one of them.
    v2, v1, none = (GraphOptions(control_dep=c).edges(p) for c in ("v2", "v1", "none"))
    cdep = RELATIONS.index("control_dep")
    assert (v2[1] == cdep).sum() == (p.edge_kind == 3).sum()
    assert (v1[1] == cdep).sum() == (p.edge_kind == 4).sum()
    assert (none[1] == cdep).sum() == 0
    assert set(GraphOptions(typed_edges=False).edges(p)[1].tolist()) == {0}
    with pytest.raises(ValueError):
        GraphOptions(control_dep="v3")
    with pytest.raises(ValueError):
        GraphOptions(use_text=False, use_graph=False)


def test_relational_conv_matches_the_definition():
    torch.manual_seed(0)
    conv = RelationalConv(4, n_relations=2, n_bases=3)
    h = torch.randn(3, 4)
    edges = torch.tensor([[0, 1, 2, 0], [2, 2, 2, 1]])
    relation = torch.tensor([0, 0, 1, 1])
    bases = conv.bases.weight.view(3, 4, 4)
    weights = torch.einsum("rb,bij->rij", conv.coefficients, bases)
    expected = conv.own(h)
    expected[2] = expected[2] + (h[0] + h[1]) @ weights[0].T / 2 + h[2] @ weights[1].T
    expected[1] = expected[1] + h[0] @ weights[1].T
    assert torch.allclose(conv(h, edges, relation), expected, atol=1e-6)


def test_attention_weights_sum_to_one():
    layer = RelationalAttention(8, n_relations=2, heads=2)
    torch.nn.init.zeros_(layer.value.weight)
    torch.nn.init.zeros_(layer.value.bias)
    torch.nn.init.ones_(layer.value_offset.weight)
    torch.nn.init.zeros_(layer.own.weight)
    torch.nn.init.zeros_(layer.own.bias)
    h = torch.randn(3, 8)
    out = layer(h, torch.tensor([[0, 1, 2], [2, 2, 1]]), torch.tensor([0, 1, 0]))
    ones = layer.out(torch.ones(8))
    assert torch.allclose(out[2], ones, atol=1e-5) and torch.allclose(out[1], ones, atol=1e-5)
    assert torch.allclose(out[0], layer.out(torch.zeros(8)), atol=1e-5)


def test_focal_loss_reduces_to_weighted_bce():
    logits, y = torch.tensor([0.3, -1.0]), torch.tensor([1.0, 0.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="sum")
    assert torch.isclose(focal_loss(logits, y, alpha=0.5, gamma=0.0), bce / 2)
    assert focal_loss(logits, y, 0.5, 2.0) < bce / 2


@pytest.mark.parametrize("arch", ["rgcn", "hgt", "mlp"])
def test_network_shapes(arch, designs, texts):
    batch = batch_of(designs[:3], GraphOptions(), texts)
    net = FusionNet(batch.x.shape[1], 16, arch, dim=16, layers=2)
    logits = net(batch)
    assert logits.shape == batch.y.shape
    assert torch.isfinite(line_logits(batch, logits)).all()
    with pytest.raises(ValueError):
        FusionNet(4, arch="cnn")


def test_training_finds_the_planted_signal_and_checkpoint_round_trips(designs, texts, tmp_path):
    train, val, test = designs[:32], designs[32:40], designs[40:]
    model = FusionModel(SMALL, device="cpu").fit(train, val, texts, seed=0)
    metrics = evaluate(model, test, texts)
    assert metrics["line_auroc"] > 0.95
    assert metrics["design_auroc"] > 0.8
    loaded, extra = FusionModel.load(model.save(tmp_path / "m.pt", {"threshold": 0.5}), "cpu")
    assert extra == {"threshold": 0.5}
    p = test[1]
    assert np.allclose(loaded.predict(p, texts[p.sample.id]), model.predict(p, texts[p.sample.id]))


def test_training_is_deterministic(designs, texts):
    config = replace(SMALL, epochs=2)
    runs = [
        FusionModel(config, device="cpu").fit(designs[:8], designs[8:12], texts, seed=1)
        .predict(designs[13], texts[designs[13].sample.id])
        for _ in range(2)
    ]  # fmt: skip
    assert np.array_equal(*runs)


def test_text_variant_needs_text(designs):
    with pytest.raises(KeyError):
        FusionModel(SMALL, device="cpu").fit(designs[:4], designs[4:6])


@pytest.mark.parametrize(
    "model, least",
    [
        (NodeBoosting("v2"), 0.9),
        (LineBoosting(dim=8), 0.8),
        (LineBoosting(use_graph=True, dim=8), 0.9),
        (RarityRanking(), 0.9),
    ],
)
def test_baselines_find_the_signal(model, least, designs, texts):
    model.fit(designs[:32], designs[32:40], texts, seed=0)
    assert evaluate(model, designs[40:], texts)["line_auroc"] > least


@pytest.mark.parametrize("model", [NodeBoosting("v2"), RandomRanking()])
def test_controls_are_at_chance(model, designs, texts):
    # Only a few Trojan designs are tested, so one seed is noisy: average over several.
    values = []
    for seed in range(6):
        model.fit(shuffled(designs[:32], seed), [], texts, seed=seed)
        values.append(evaluate(model, designs[32:], texts)["line_auroc"])
    assert 0.4 < np.mean(values) < 0.6, values


def test_text_reducer_uses_training_lines_only(texts):
    arrays = [t.lines for t in texts.values()]
    reducer = TextReducer(arrays[:10], dim=4)
    assert reducer.dim == 4
    again = TextReducer.from_state(reducer.state())
    assert np.allclose(again(arrays[11]), reducer(arrays[11]))
    whitened = np.concatenate([reducer(a) for a in arrays[:10]])
    assert np.allclose(whitened.std(axis=0), 1, atol=0.1)


def test_neighbour_mean():
    x = np.arange(6, dtype=np.float32)[:, None]
    assert neighbour_mean(x, 1)[:, 0].tolist() == [1, 1, 2, 3, 4, 4]
    assert neighbour_mean(x[:1], 3)[0, 0] == 0


def test_output_layer_keeps_full_precision(designs, texts):
    # Under bfloat16 autocast most lines of a design would share a score, and ties are misses.
    options = GraphOptions(use_text=False)
    batch = batch_of(designs[:4], options)
    net = FusionNet(batch.x.shape[1], 0, "rgcn", 16, 2, 0.0).eval()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        logits = net(batch)
    assert logits.dtype == torch.float32
    assert len(logits.unique()) > 0.5 * len(logits)
