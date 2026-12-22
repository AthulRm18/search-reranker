"""Build the ESCI Task 1 (US) ranking benchmark from the raw dataset.

Reads the 1.1 GB product file in batches, so it runs on a laptop with little free memory.

    python -m scripts.prepare_data
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from reranker.features import LEXICAL_FEATURES, CorpusStats, ProductTokens, lexical_features
from reranker.metrics import ESCI_GAINS
from reranker.text import tokenize

RAW = Path("data/raw/esci_full")
OUT = Path("data/processed/task1")
FIELDS = ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]


def load_pairs():
    pairs = pd.read_parquet(
        RAW / "examples.parquet",
        columns=["query", "query_id", "product_id", "esci_label", "split"],
        filters=[("product_locale", "==", "us"), ("small_version", "==", 1)],
    )
    pairs["gain"] = pairs["esci_label"].map(ESCI_GAINS)
    return pairs.sort_values(["query_id", "product_id"]).reset_index(drop=True)


def extract_products(wanted):
    """Keep only US products that appear in the benchmark."""
    wanted = pa.array(sorted(wanted))
    path = OUT / "products.parquet"
    writer = None
    for batch in pq.ParquetFile(RAW / "products.parquet").iter_batches(
        batch_size=50_000, columns=["product_id", "product_locale", *FIELDS]
    ):
        keep = pc.and_(pc.equal(batch["product_locale"], "us"), pc.is_in(batch["product_id"], value_set=wanted))
        table = pa.Table.from_batches([batch]).filter(keep).drop(["product_locale"])
        writer = writer or pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table, row_group_size=10_000)
    writer.close()
    return path


def _tokens(row):
    return ProductTokens.from_fields(
        row["product_title"],
        row["product_brand"],
        row["product_color"],
        row["product_bullet_point"],
        row["product_description"],
    )


def _count_group(args):
    path, group = args
    doc_freq, n, title_len, body_len = Counter(), 0, 0, 0
    for row in pq.ParquetFile(path).read_row_group(group).to_pylist():
        p = _tokens(row)
        doc_freq.update(set(p.title) | set(p.body))
        n, title_len, body_len = n + 1, title_len + len(p.title), body_len + len(p.body)
    return doc_freq, n, title_len, body_len


_STATS = None


def _init_worker(stats):
    global _STATS
    _STATS = stats


def _feature_group(args):
    path, group, pairs = args
    rows = pq.ParquetFile(path).read_row_group(group).to_pylist()
    products = {r["product_id"]: _tokens(r) for r in rows}
    queries = {q: tokenize(q) for q in pairs["query"].unique()}
    return pairs.index.to_numpy(), np.array(
        [
            lexical_features(queries[q], products[p], _STATS)
            for q, p in zip(pairs["query"], pairs["product_id"], strict=True)
        ],
        dtype=np.float32,
    ).reshape(-1, len(LEXICAL_FEATURES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs()
    path = extract_products(set(pairs["product_id"]))
    groups = pq.ParquetFile(path).num_row_groups
    ids = [
        pq.ParquetFile(path).read_row_group(g, columns=["product_id"])["product_id"].to_pylist() for g in range(groups)
    ]
    group_of = {p: g for g, members in enumerate(ids) for p in members}
    missing = ~pairs["product_id"].isin(group_of.keys())
    if missing.any():
        raise SystemExit(f"{missing.sum()} pairs have no product record")
    print(f"{len(pairs):,} pairs, {pairs['query_id'].nunique():,} queries, {len(group_of):,} products")

    with ProcessPoolExecutor(args.workers) as pool:
        doc_freq, n, title_len, body_len = Counter(), 0, 0, 0
        for df, a, b, c in pool.map(_count_group, [(path, g) for g in range(groups)]):
            doc_freq.update(df)
            n, title_len, body_len = n + a, title_len + b, body_len + c
    # Terms in fewer than 3 products are dropped to keep the serving file small.
    doc_freq = {t: c for t, c in doc_freq.items() if c >= 3}
    stats = CorpusStats(n, title_len / n, body_len / n, doc_freq)
    stats.save(Path("models/corpus_stats.parquet"))

    features = np.empty((len(pairs), len(LEXICAL_FEATURES)), dtype=np.float32)
    by_group = pairs.groupby(pairs["product_id"].map(group_of))[["query", "product_id"]]
    jobs = ((path, g, frame) for g, frame in by_group)
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(stats,)) as pool:
        for index, values in pool.map(_feature_group, jobs):
            features[index] = values
    pairs[LEXICAL_FEATURES] = features
    pairs.to_parquet(OUT / "pairs.parquet", index=False)
    print(f"vocabulary {len(doc_freq):,}; wrote {OUT / 'pairs.parquet'}")


if __name__ == "__main__":
    main()
