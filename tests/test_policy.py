import numpy as np
import pytest

from reranker.policy import MODES, NEUTRAL_REVIEW_SCORE, final_scores, review_score, scale


def test_well_reviewed_product_beats_mediocre_one():
    # The previous heuristic scored these the other way round.
    assert review_score(4.8, 50_000) > review_score(3.9, 300)


def test_few_reviews_pull_the_score_towards_average():
    assert NEUTRAL_REVIEW_SCORE < review_score(5.0, 3) < review_score(4.7, 5_000)


@pytest.mark.parametrize(("rating", "count"), [(0, 0), (0, 10), (4.5, 0), (None, None), (float("nan"), 5)])
def test_missing_reviews_are_neutral(rating, count):
    assert review_score(rating, count) == NEUTRAL_REVIEW_SCORE


def test_scale():
    assert scale([2, 4, 3]).tolist() == [0, 1, 0.5]
    assert scale([7, 7]).tolist() == [0.5, 0.5]


def test_relevance_mode_ignores_reviews_and_ads():
    relevance = np.array([0.2, 0.9])
    assert final_scores(relevance, [1, 0], [False, True], "relevance").tolist() == relevance.tolist()


@pytest.mark.parametrize("mode", ["balanced", "fair"])
def test_ads_lose_ties(mode):
    ad, organic = final_scores([0.5, 0.5], [0.7, 0.7], [True, False], mode)
    assert organic - ad == pytest.approx(MODES[mode][2])
