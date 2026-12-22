"""Combine relevance with review confidence and a sponsored penalty.

These weights are a product decision, not something learned or validated: ESCI
has no review or ad data. Ranking quality is only claimed for relevance.
"""

import math

import numpy as np

# (relevance weight, review weight, sponsored penalty)
MODES = {
    "relevance": (1.0, 0.0, 0.0),
    "balanced": (0.8, 0.2, 0.1),
    "fair": (0.6, 0.4, 0.3),
}
PRIOR_RATING, PRIOR_REVIEWS = 3.8, 50
NEUTRAL_REVIEW_SCORE = (PRIOR_RATING - 1) / 4


def review_score(rating, review_count):
    """Star rating shrunk towards an average product when there are few reviews, scaled to 0-1.

    This measures how good the ratings are and how much evidence backs them. It
    does not detect fake reviews.
    """
    if not rating or not review_count or not math.isfinite(rating):
        return NEUTRAL_REVIEW_SCORE
    rating = min(max(rating, 1.0), 5.0)
    shrunk = (rating * review_count + PRIOR_RATING * PRIOR_REVIEWS) / (review_count + PRIOR_REVIEWS)
    return (shrunk - 1) / 4


def scale(scores):
    """Min-max scale to 0-1. Equal scores all become 0.5."""
    scores = np.asarray(scores, dtype=float)
    spread = np.ptp(scores)
    return (scores - scores.min()) / spread if spread > 0 else np.full(len(scores), 0.5)


def final_scores(relevance, reviews, sponsored, mode):
    relevance_weight, review_weight, penalty = MODES[mode]
    return (
        relevance_weight * np.asarray(relevance)
        + review_weight * np.asarray(reviews)
        - penalty * np.asarray(sponsored, dtype=float)
    )
