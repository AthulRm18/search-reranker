"""Export a small random sample of judged test queries for the web demo.

Also saves offline scores for a few of them, which tests compare with the live API.
Run after scripts.train_eval.

python -m scripts.build_demo
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from reranker.ranker import FEATURES
from scripts.score_pairs import DATA

DEMO = Path("data/demo")
# "knee high red boots": chosen by hand as an easy example with a gain close to the average.
START_QUERY = 58804
REFERENCE = Path("tests/data/offline_scores.parquet")


def main(queries=200, seed=0):
    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["query", "query_id", "product_id", "esci_label", "split"])
    pairs = pairs[pairs["split"] == "test"].drop(columns="split")
    # Both orders look identical when every label is the same, so skip those queries.
    usable = pairs.groupby("query_id")["esci_label"].agg(lambda x: len(x) >= 10 and x.nunique() > 1)
    chosen = np.random.default_rng(seed).choice(usable.index[usable], queries, replace=False)
    if START_QUERY not in chosen:
        raise SystemExit("START_QUERY is not in this sample")
    pairs = pairs[pairs["query_id"].isin(chosen)]
    products = pd.read_parquet(DATA / "products.parquet", filters=[("product_id", "in", set(pairs["product_id"]))])
    DEMO.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(DEMO / "judgements.parquet", index=False, compression="zstd")
    products.to_parquet(DEMO / "products.parquet", index=False, compression="zstd")
    print(f"{pairs['query_id'].nunique()} queries, {len(products):,} products")

    full = pd.read_parquet(DATA / "pairs.parquet")
    full[["bi_encoder", "cross_encoder"]] = np.load(DATA / "neural_scores.npy")
    full = full[full["split"] == "test"]
    full["score"] = lgb.Booster(model_file="models/ranker_v2.lgb").predict(full[FEATURES])

    (DEMO / "start.json").write_text(json.dumps({"query_id": START_QUERY}) + "\n", encoding="utf-8")

    sample = full[full["query_id"].isin(chosen[:8])]
    REFERENCE.parent.mkdir(exist_ok=True)
    sample[["query", "product_id", "score"]].to_parquet(REFERENCE, index=False)


if __name__ == "__main__":
    main()
