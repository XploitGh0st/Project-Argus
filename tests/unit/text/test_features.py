"""Text-only features: neighbours, layout of a row and the PCA."""

import numpy as np
import pytest

from argus.text.embed import LineEmbeddings
from argus.text.features import TextFeaturizer, line_features, neighbour_means


def embeddings(seed, n=30, d=8):
    rng = np.random.default_rng(seed)
    segment = np.sort(rng.integers(0, 3, size=n)).astype(np.int32)
    return LineEmbeddings(
        lines=rng.normal(size=(n, d)).astype(np.float16),
        module=np.zeros(d, np.float16),
        modules=rng.normal(size=(3, d)).astype(np.float16),
        module_index=segment,
        segment=segment,
    )


@pytest.mark.parametrize("radius", [1, 3, 50])
def test_neighbour_means_match_the_definition(radius):
    e = embeddings(0)
    result = neighbour_means(e.lines, e.segment, radius)
    for i in range(len(e.lines)):
        near = [
            j
            for j in range(max(0, i - radius), min(len(e.lines), i + radius + 1))
            if j != i and e.segment[j] == e.segment[i]
        ]
        expected = e.lines[near].astype(np.float64).mean(axis=0) if near else np.zeros(8)
        np.testing.assert_allclose(result[i], expected, atol=1e-5)


def test_neighbour_means_edge_cases():
    one = np.ones((1, 4), np.float16)
    np.testing.assert_array_equal(neighbour_means(one, np.zeros(1, np.int32)), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="radius"):
        neighbour_means(one, np.zeros(1, np.int32), 0)


def test_row_layout():
    e = embeddings(1)
    features = line_features(e)
    assert features.shape == (30, 24)
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features[:, :8], e.lines)
    np.testing.assert_array_equal(features[:, 8:16], e.modules[e.module_index])


def test_pca_is_fitted_on_the_training_designs_only():
    train = [embeddings(s) for s in range(6)]
    test = embeddings(99)
    featurizer = TextFeaturizer(5).fit(iter(train))
    result = featurizer.transform(test)
    assert result.shape == (30, 5)
    stacked = np.concatenate([line_features(e) for e in train])
    from sklearn.decomposition import PCA

    exact = PCA(5, svd_solver="full").fit(stacked).explained_variance_
    train_out = np.concatenate([featurizer.transform(e) for e in train])
    np.testing.assert_allclose(train_out.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(train_out.var(axis=0, ddof=1), exact, rtol=0.05)


def test_fit_sample_is_bounded_uniform_and_reproducible():
    designs = [embeddings(s) for s in range(40)]
    a = TextFeaturizer(4, max_fit_lines=100, seed=3).fit(designs)
    b = TextFeaturizer(4, max_fit_lines=100, seed=3).fit(iter(designs))
    np.testing.assert_array_equal(a.transform(designs[0]), b.transform(designs[0]))
    assert a._pca.n_samples_ == 100


def test_errors():
    with pytest.raises(RuntimeError, match="fit"):
        TextFeaturizer(4).transform(embeddings(0))
    with pytest.raises(ValueError, match="cannot fit"):
        TextFeaturizer(4).fit([])
    with pytest.raises(ValueError, match="cannot fit"):
        TextFeaturizer(25).fit([embeddings(0)])
    raw = TextFeaturizer(None).fit([])
    assert raw.transform(embeddings(0)).shape == (30, 24)
