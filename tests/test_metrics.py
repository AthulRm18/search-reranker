import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from reranker.metrics import ndcg_per_query, paired_bootstrap_ci


def test_known_value():
    # Gains in ranked order are 0, 1: DCG = 1/log2(3), ideal DCG = 1.
    assert ndcg_per_query([1, 1], [1, 0], [0.1, 0.9]) == pytest.approx([1 / np.log2(3)])


def test_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    for k in (None, 5, 10):
        gains = rng.choice([0, 0.01, 0.1, 1], size=(40, 16))
        gains[:, 0] = 1
        scores = rng.integers(0, 5, size=(40, 16)).astype(float)
        ours = ndcg_per_query(np.repeat(np.arange(40), 16), gains.ravel(), scores.ravel(), k)
        theirs = [ndcg_score(g[None], s[None], k=k) for g, s in zip(gains, scores, strict=True)]
        assert ours == pytest.approx(theirs)


def test_row_order_does_not_matter_for_constant_scores():
    best_first = ndcg_per_query([1, 1, 1], [1, 0, 0], [0, 0, 0])
    best_last = ndcg_per_query([1, 1, 1], [0, 0, 1], [0, 0, 0])
    assert best_first == pytest.approx(best_last)
    assert best_first[0] < 1


def test_query_without_relevant_products_scores_zero():
    assert ndcg_per_query([1, 1, 2], [0, 0, 1], [1, 2, 3]).tolist() == [0, 1]


def test_rejects_nan_scores():
    with pytest.raises(ValueError):
        ndcg_per_query([1], [1], [np.nan])


def test_bootstrap_interval_contains_mean():
    mean, low, high = paired_bootstrap_ci(np.linspace(0.5, 1, 200), np.linspace(0.4, 0.8, 200))
    assert low < mean < high
