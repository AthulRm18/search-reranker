"""Ranking metrics.

Gains follow the official Amazon ESCI ranking task (Exact 1, Substitute 0.1,
Complement 0.01, Irrelevant 0), so results are comparable with published ones.
"""

import numpy as np

ESCI_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def ndcg_per_query(query_ids, gains, scores, k=None):
    """NDCG@k for each query, in ascending query_id order.

    Tied scores get the average gain of the tied group, so a constant scorer
    cannot benefit from the order of the input rows. Queries without any
    relevant product score 0.
    """
    query_ids = np.asarray(query_ids)
    gains = np.asarray(gains, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if len(query_ids) == 0:
        return np.array([])
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")

    order = np.lexsort((-scores, query_ids))
    q, g, s = query_ids[order], gains[order], scores[order]

    new_query = np.r_[True, q[1:] != q[:-1]]
    new_tie = new_query | np.r_[True, s[1:] != s[:-1]]
    tie_id = np.cumsum(new_tie) - 1
    tied_gain = (np.bincount(tie_id, weights=g) / np.bincount(tie_id))[tie_id]

    starts = np.flatnonzero(new_query)
    sizes = np.diff(np.r_[starts, len(q)])
    position = np.arange(len(q)) - np.repeat(starts, sizes)
    discount = 1.0 / np.log2(position + 2)
    if k is not None:
        discount = np.where(position < k, discount, 0.0)

    ideal = gains[np.lexsort((-gains, query_ids))]
    dcg = np.add.reduceat(tied_gain * discount, starts)
    idcg = np.add.reduceat(ideal * discount, starts)
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def paired_bootstrap_ci(a, b, samples=2000, seed=0):
    """Mean of a - b over queries, with a 95% bootstrap confidence interval."""
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
