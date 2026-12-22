"""Train the LambdaMART rankers and compare every method on the held-out ESCI test split.

Feature choices and early stopping use a validation set cut from the training
queries. The test split is only used for the final table.

    python -m scripts.train_eval
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from reranker.features import LEXICAL_FEATURES
from reranker.metrics import ndcg_per_query, paired_bootstrap_ci
from scripts.score_pairs import DATA

MODELS = Path("models")
LABEL_GRADE = {"E": 3, "S": 2, "C": 1, "I": 0}
NEURAL = ["bi_encoder", "cross_encoder"]
VARIANTS = {
    "LambdaMART, lexical": LEXICAL_FEATURES,
    "LambdaMART, lexical + bi-encoder": [*LEXICAL_FEATURES, "bi_encoder"],
    "LambdaMART, lexical + bi-encoder + cross-encoder": [*LEXICAL_FEATURES, *NEURAL],
}
FINAL = "LambdaMART, lexical + bi-encoder + cross-encoder"
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    # Same gains as the evaluation metric, scaled to integers.
    "label_gain": [0, 1, 10, 100],
    "lambdarank_truncation_level": 40,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_threads": 8,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def dataset(frame, features, reference=None):
    sizes = frame.groupby("query_id", sort=False).size().to_numpy()
    grades = frame["esci_label"].map(LABEL_GRADE)
    return lgb.Dataset(frame[features], grades, group=sizes, reference=reference, free_raw_data=False)


def split_queries(pairs, share=0.15, seed=42):
    train = pairs[pairs["split"] == "train"]
    ids = train["query_id"].unique()
    held_out = np.random.default_rng(seed).choice(ids, int(len(ids) * share), replace=False)
    mask = train["query_id"].isin(held_out)
    return train[~mask], train[mask], pairs[pairs["split"] == "test"]


def train(fit, val, features):
    data = dataset(fit, features)
    return lgb.train(
        PARAMS,
        data,
        num_boost_round=1500,
        valid_sets=[dataset(val, features, data)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )


def summarise(frame, scores):
    """Return per-query NDCG@10, plus mean values for the results table."""
    ids, gains = frame["query_id"], frame["gain"]
    at10 = ndcg_per_query(ids, gains, scores, 10)
    return at10, {
        "ndcg@5": float(ndcg_per_query(ids, gains, scores, 5).mean()),
        "ndcg@10": float(at10.mean()),
        "ndcg": float(ndcg_per_query(ids, gains, scores).mean()),
    }


def main():
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    pairs[NEURAL] = np.load(DATA / "neural_scores.npy")
    pairs = pairs[pairs["cross_encoder"].notna()]  # the sampled training queries and the full test split
    fit, val, test = split_queries(pairs)
    print(f"queries: fit {fit.query_id.nunique():,}, val {val.query_id.nunique():,}, test {test.query_id.nunique():,}")

    methods = {
        "Random order": (np.zeros(len(val)), np.zeros(len(test))),
        "Title word overlap": (val["title_coverage"], test["title_coverage"]),
        "BM25 (title)": (val["bm25_title"], test["bm25_title"]),
        "Bi-encoder only": (val["bi_encoder"], test["bi_encoder"]),
        "Cross-encoder only": (val["cross_encoder"], test["cross_encoder"]),
    }
    importance = {}
    for name, features in VARIANTS.items():
        model = train(fit, val, features)
        methods[name] = model.predict(val[features]), model.predict(test[features])
        gain = model.feature_importance("gain")
        importance = dict(
            sorted(zip(features, (gain / gain.sum()).round(4).tolist(), strict=True), key=lambda x: -x[1])
        )
        print(f"trained {name}: {model.best_iteration} trees")
        if name == FINAL:
            model.save_model(MODELS / "ranker_v2.lgb", num_iteration=model.best_iteration)

    results, per_query = {}, {}
    for name, (val_scores, test_scores) in methods.items():
        per_query[name], results[name] = summarise(test, test_scores)
        results[name]["val_ndcg@10"] = summarise(val, val_scores)[1]["ndcg@10"]
    baseline = per_query["BM25 (title)"]
    for name, row in results.items():
        row["vs_bm25"] = paired_bootstrap_ci(per_query[name], baseline)

    change = per_query[FINAL] - baseline
    report = {
        "benchmark": "Amazon ESCI Task 1, US, official test split",
        "test_queries": int(test["query_id"].nunique()),
        "test_pairs": len(test),
        "gains": {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0},
        "final_model": FINAL,
        # Share of test queries where the final model beats, loses to or ties with BM25.
        "final_vs_bm25": {
            "better": float((change > 1e-9).mean()),
            "worse": float((change < -1e-9).mean()),
            "same": float((abs(change) <= 1e-9).mean()),
        },
        "results": results,
        "feature_importance": importance,
    }
    (MODELS / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{'method':50} val@10  test@5  test@10 test@all  gain over BM25 (95% CI)")
    for name, r in results.items():
        mean, low, high = r["vs_bm25"]
        print(
            f"{name:50} {r['val_ndcg@10']:.4f}  {r['ndcg@5']:.4f}  {r['ndcg@10']:.4f}  {r['ndcg']:.4f}"
            f"   {mean:+.4f} [{low:+.4f}, {high:+.4f}]"
        )


if __name__ == "__main__":
    main()
