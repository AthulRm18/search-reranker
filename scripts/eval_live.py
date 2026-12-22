"""Measure the serving path itself on random test queries.

Reports latency per request, and how much quality drops when only the title and
brand are known, which is all the Chrome extension can read from a results page.

    python -m scripts.eval_live
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reranker.catalog import COLUMNS
from reranker.metrics import ndcg_per_query, paired_bootstrap_ci
from reranker.ranker import Ranker
from scripts.score_pairs import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["query", "query_id", "product_id", "gain", "split"])
    pairs = pairs[pairs["split"] == "test"]
    chosen = np.random.default_rng(1).choice(pairs["query_id"].unique(), args.queries, replace=False)
    pairs = pairs[pairs["query_id"].isin(chosen)]
    products = pd.read_parquet(DATA / "products.parquet", filters=[("product_id", "in", set(pairs["product_id"]))])
    products = products.rename(columns=COLUMNS).set_index("product_id")
    products = products.astype(object).where(products.notna(), "").to_dict("index")

    ranker = Ranker(threads=args.threads)
    ranker.score("warm up", [next(iter(products.values()))] * 20)
    full, title_only, latency, sizes = [], [], [], []
    for _, frame in pairs.groupby("query_id"):
        query, items = frame["query"].iloc[0], [products[p] for p in frame["product_id"]]
        start = time.perf_counter()
        full.append(ranker.score(query, items))
        latency.append((time.perf_counter() - start) * 1000)
        sizes.append(len(items))
        short = [{**i, "color": "", "bullets": "", "description": ""} for i in items]
        title_only.append(ranker.score(query, short))

    ordered = pairs.sort_values("query_id", kind="stable")
    ndcg_full, ndcg_title = (
        ndcg_per_query(ordered["query_id"], ordered["gain"], np.concatenate(s), 10) for s in (full, title_only)
    )
    report = {
        "queries": args.queries,
        "threads": args.threads,
        "median_products_per_query": float(np.median(sizes)),
        "latency_ms": {f"p{p}": round(float(np.percentile(latency, p)), 1) for p in (50, 95)},
        "ndcg@10_full_product": round(float(ndcg_full.mean()), 4),
        "ndcg@10_title_and_brand_only": round(float(ndcg_title.mean()), 4),
        "drop_with_95_ci": [round(x, 4) for x in paired_bootstrap_ci(ndcg_title, ndcg_full)],
    }
    Path("models/live_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
