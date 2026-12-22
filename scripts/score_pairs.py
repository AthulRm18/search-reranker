"""Add bi-encoder and cross-encoder scores to the benchmark.

Scores a fixed random sample of training queries, then every test query. Work is
saved in chunks, so an interrupted run resumes where it stopped.

    python -m scripts.score_pairs
"""

import argparse
import ctypes
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from reranker.neural import BiEncoder, CrossEncoder
from reranker.text import product_text

DATA = Path("data/processed/task1")
CHUNKS = DATA / "neural"
CHUNK_QUERIES = 100
_MODELS = None


def _leave_efficiency_mode():
    """Windows throttles background processes to about a third of full speed; opt this one out."""
    if sys.platform != "win32":
        return

    class ThrottlingState(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control_mask", ctypes.c_ulong), ("state_mask", ctypes.c_ulong)]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    state = ThrottlingState(1, 1, 0)
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))


def _init_worker(threads):
    global _MODELS
    _leave_efficiency_mode()
    _MODELS = BiEncoder(threads), CrossEncoder(threads)


def _score_chunk(path, queries, query_index, texts):
    bi, cross = _MODELS
    query_vectors, text_vectors = bi.encode(queries, 32), bi.encode(texts, 32)
    cosine = (query_vectors[query_index] * text_vectors).sum(1)
    logits = cross.score([(queries[q], t) for q, t in zip(query_index, texts, strict=True)], 32)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as f:
        np.save(f, np.stack([cosine, logits], axis=1))
    partial.replace(path)
    return len(texts)


def main():
    # Imported here so worker processes stay small.
    import pandas as pd
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-queries", type=int, default=6000)
    args = parser.parse_args()
    CHUNKS.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["query_id", "query", "product_id", "split"])
    train_ids = pairs.loc[pairs["split"] == "train", "query_id"].unique()
    sample = np.sort(np.random.default_rng(7).choice(train_ids, args.train_queries, replace=False))
    test_ids = pairs.loc[pairs["split"] == "test", "query_id"].unique()
    plan = [(f"train{args.train_queries}", sample), ("test", test_ids)]

    needed = set(pairs.loc[pairs["query_id"].isin(np.concatenate([sample, test_ids])), "product_id"])
    texts = {}
    columns = ["product_id", "product_title", "product_brand", "product_color", "product_bullet_point"]
    for batch in pq.ParquetFile(DATA / "products.parquet").iter_batches(20_000, columns=columns):
        for product_id, *fields in zip(*(batch[c].to_pylist() for c in columns), strict=True):
            if product_id in needed:
                # The models read 64 tokens, so longer text is never seen.
                texts[product_id] = product_text(*fields)[:500]

    chunks, jobs = [], []
    for split, ids in plan:
        for n, start in enumerate(range(0, len(ids), CHUNK_QUERIES)):
            rows = np.flatnonzero(pairs["query_id"].isin(ids[start : start + CHUNK_QUERIES]))
            path = CHUNKS / f"{split}-{n:04d}.npy"
            chunks.append((path, rows))
            if not path.exists():
                jobs.append((path, rows))

    start, done, total = time.perf_counter(), 0, sum(len(rows) for _, rows in jobs)
    print(f"{len(jobs)} of {len(chunks)} chunks to score, {total:,} pairs", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.threads,)) as pool:
        futures = []
        for path, rows in jobs:
            index, queries = pd.factorize(pairs["query"].iloc[rows])
            futures.append(
                pool.submit(
                    _score_chunk, path, list(queries), index, [texts[p] for p in pairs["product_id"].iloc[rows]]
                )
            )
        for n, future in enumerate(as_completed(futures), 1):
            done += future.result()
            if n % 5 == 0 or n == len(futures):
                rate = done / (time.perf_counter() - start)
                print(
                    f"{n}/{len(jobs)} chunks, {rate:.0f} pairs/s, {(total - done) / rate / 60:.0f} min left", flush=True
                )

    scores = np.full((len(pairs), 2), np.nan, np.float32)
    for path, rows in chunks:
        scores[rows] = np.load(path)
    np.save(DATA / "neural_scores.npy", scores)
    print(f"wrote {DATA / 'neural_scores.npy'}")


if __name__ == "__main__":
    main()
