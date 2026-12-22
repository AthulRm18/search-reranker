"""HTTP API for the web demo and the Chrome extension.

uvicorn api.main:app --port 8000
"""

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from reranker.catalog import Catalog
from reranker.features import ProductTokens, lexical_features
from reranker.metrics import ESCI_GAINS, ndcg_per_query
from reranker.policy import final_scores, review_score, scale
from reranker.ranker import Ranker
from reranker.text import tokenize

DEMO = Path("data/demo")
CATALOG = [DEMO / "products.parquet", Path("data/raw/esci/products.parquet")]


@asynccontextmanager
async def lifespan(app):
    ranker = Ranker()
    app.state.ranker = ranker
    # The first inference is slow, so run one before accepting requests.
    ranker.score("warm up", [{"title": "Mouse", "brand": "", "color": "", "bullets": "", "description": ""}] * 32)
    app.state.catalog = Catalog([p for p in CATALOG if p.exists()], ranker.stats)
    judgements = pd.read_parquet(DEMO / "judgements.parquet")
    app.state.judged = {int(q): frame for q, frame in judgements.groupby("query_id")}
    app.state.start = json.loads((DEMO / "start.json").read_text(encoding="utf-8"))["query_id"]
    app.state.evaluation = json.loads(Path("models/evaluation.json").read_text(encoding="utf-8"))
    yield


app = FastAPI(title="Search Re-Ranker API", version="3.0.0", lifespan=lifespan)
# Public, read-only and without cookies, so any origin may call it.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Product(BaseModel):
    product_id: str = Field(max_length=64)
    product_title: str = Field(max_length=2000)
    product_description: str = ""
    product_bullet_point: str = ""
    product_brand: str = ""
    product_color: str = ""
    original_rank: int = Field(ge=1)
    sponsored: bool = False
    rating: float = Field(0, ge=0, le=5)
    review_count: int = Field(0, ge=0)

    @field_validator("product_description", "product_bullet_point", "product_brand", "product_color", mode="before")
    @classmethod
    def limit_text(cls, value):
        return value[:5000] if isinstance(value, str) else value or ""

    def fields(self):
        return {
            "title": self.product_title,
            "brand": self.product_brand,
            "color": self.product_color,
            "bullets": self.product_bullet_point,
            "description": self.product_description,
        }


class RankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    products: list[Product] = Field(min_length=1, max_length=100)
    mode: Literal["balanced", "relevance", "fair"] = "balanced"


class RankedProduct(BaseModel):
    product_id: str
    product_title: str
    original_rank: int
    new_rank: int
    rank_change: int
    relevance_score: float
    review_score: float
    final_score: float
    sponsored: bool


class RankResponse(BaseModel):
    query: str
    mode: str
    results: list[RankedProduct]
    sponsored_found: int
    sponsored_in_top5_before: int
    sponsored_in_top5_after: int
    latency_ms: float


@app.post("/rerank", response_model=RankResponse)
def rerank(body: RankRequest, request: Request):
    start = time.perf_counter()
    products = sorted(body.products, key=lambda p: p.original_rank)
    relevance = scale(request.app.state.ranker.score(body.query, [p.fields() for p in products]))
    reviews = np.array([review_score(p.rating, p.review_count) for p in products])
    final = final_scores(relevance, reviews, [p.sponsored for p in products], body.mode)
    order = np.argsort(-final, kind="stable")
    results = [
        RankedProduct(
            product_id=products[i].product_id,
            product_title=products[i].product_title,
            original_rank=products[i].original_rank,
            new_rank=rank,
            # Movement among the submitted products, since callers may skip some ranks.
            rank_change=int(i) + 1 - rank,
            relevance_score=relevance[i],
            review_score=reviews[i],
            final_score=final[i],
            sponsored=products[i].sponsored,
        )
        for rank, i in enumerate(order, 1)
    ]
    return RankResponse(
        query=body.query,
        mode=body.mode,
        results=results,
        sponsored_found=sum(p.sponsored for p in products),
        sponsored_in_top5_before=sum(p.sponsored for p in products[:5]),
        sponsored_in_top5_after=sum(r.sponsored for r in results[:5]),
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )


@app.get("/queries")
def queries(request: Request):
    """Test queries that have human relevance labels. Chosen at random, not by result."""
    state = request.app.state
    return {
        "start": state.start,
        "queries": [{"query_id": q, "query": frame["query"].iloc[0]} for q, frame in state.judged.items()],
    }


@app.get("/compare")
def compare(
    request: Request,
    query_id: int | None = None,
    q: Annotated[str | None, Query(min_length=1, max_length=300)] = None,
):
    """BM25 order next to the re-ranked order.

    With query_id, both are scored against human labels. With q, products come
    from the demo catalogue and have no labels, so no quality score is returned.
    """
    state = request.app.state
    if (query_id is None) == (q is None):
        raise HTTPException(422, "Pass either query_id or q")
    if query_id is not None:
        if query_id not in state.judged:
            raise HTTPException(404, "Unknown query_id")
        frame = state.judged[query_id]
        q, ids, labels = frame["query"].iloc[0], list(frame["product_id"]), list(frame["esci_label"])
    else:
        ids, labels = state.catalog.search(q, 20), None
    if not ids:
        return {"query": q, "judged": False, "before": [], "after": []}

    products = [state.catalog.products[i] for i in ids]
    tokens = tokenize(q)
    bm25 = np.array([lexical_features(tokens, ProductTokens.from_fields(**p), state.ranker.stats)[0] for p in products])
    start = time.perf_counter()
    model = state.ranker.score(q, products)
    latency = (time.perf_counter() - start) * 1000

    before, after = np.argsort(-bm25, kind="stable"), np.argsort(-model, kind="stable")
    position = {int(i): rank for rank, i in enumerate(before, 1)}
    relevance = scale(model)

    def row(i, rank):
        return {
            "product_id": ids[i],
            "title": products[i]["title"],
            "brand": products[i]["brand"],
            "label": labels[i] if labels else None,
            "rank": rank,
            "rank_change": position[int(i)] - rank,
            "relevance": round(float(relevance[i]), 4),
        }

    result = {
        "query": q,
        "judged": labels is not None,
        "before": [row(i, position[int(i)]) for i in before],
        "after": [row(i, rank) for rank, i in enumerate(after, 1)],
        "latency_ms": round(latency, 1),
    }
    if labels:
        gains, same_query = [ESCI_GAINS[x] for x in labels], np.zeros(len(ids))
        result["ndcg_before"] = round(float(ndcg_per_query(same_query, gains, bm25, 10)[0]), 4)
        result["ndcg_after"] = round(float(ndcg_per_query(same_query, gains, model, 10)[0]), 4)
    return result


@app.get("/evaluation")
def evaluation(request: Request):
    """Benchmark results exactly as written by scripts/train_eval.py."""
    return request.app.state.evaluation


@app.get("/health")
def health():
    return {"status": "ok", "model": "ranker_v2.lgb", "version": app.version}
