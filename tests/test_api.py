"""End-to-end tests against the real models. Run scripts.fetch_models first."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from reranker.neural import MODEL_DIR

if not (MODEL_DIR / "cross_encoder" / "model.onnx").exists():
    pytest.skip("neural models not downloaded", allow_module_level=True)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def product(rank, title, **extra):
    return {"product_id": f"P{rank}", "product_title": title, "original_rank": rank, **extra}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_rerank_puts_the_match_first(client):
    products = [
        product(1, "Leather Phone Case", sponsored=True),
        product(2, "Garden Hose 50 ft"),
        product(3, "Sony Wireless Noise Cancelling Headphones"),
    ]
    body = client.post("/rerank", json={"query": "wireless headphones", "products": products}).json()
    assert body["results"][0]["product_id"] == "P3"
    assert body["results"][0]["rank_change"] == 2
    assert sorted(r["new_rank"] for r in body["results"]) == [1, 2, 3]


def test_rerank_does_not_depend_on_input_order(client):
    products = [product(i, t) for i, t in enumerate(["USB C cable", "Laptop stand", "USB hub", "Desk lamp"], 1)]
    orders = []
    for payload in (products, products[::-1]):
        body = client.post("/rerank", json={"query": "usb c cable", "products": payload}).json()
        orders.append([r["product_id"] for r in body["results"]])
    assert orders[0] == orders[1]


@pytest.mark.parametrize(
    "change", [{"query": ""}, {"products": []}, {"mode": "best"}, {"products": [product(1, "x")] * 101}]
)
def test_rerank_rejects_bad_input(client, change):
    assert client.post("/rerank", json={"query": "x", "products": [product(1, "x")], **change}).status_code == 422


def test_rerank_handles_symbols_only(client):
    response = client.post("/rerank", json={"query": "???", "products": [product(1, "!!!"), product(2, "Mouse")]})
    assert response.status_code == 200


def test_judged_comparison_uses_human_labels(client):
    query_id = client.get("/queries").json()["start"]
    body = client.get("/compare", params={"query_id": query_id}).json()
    judgements = pd.read_parquet("data/demo/judgements.parquet").query("query_id == @query_id")
    truth = dict(zip(judgements["product_id"], judgements["esci_label"], strict=True))
    for side in ("before", "after"):
        assert {p["product_id"]: p["label"] for p in body[side]} == truth
        assert [p["rank"] for p in body[side]] == list(range(1, len(truth) + 1))
    assert 0 <= body["ndcg_before"] <= 1 and 0 <= body["ndcg_after"] <= 1


def test_free_text_search_claims_no_quality_score(client):
    body = client.get("/compare", params={"q": "wireless headphones"}).json()
    assert body["after"] and not body["judged"]
    assert "ndcg_after" not in body


def test_search_without_matches(client):
    assert client.get("/compare", params={"q": "zzzzqqq"}).json()["after"] == []


@pytest.mark.parametrize(("params", "status"), [({}, 422), ({"query_id": -1}, 404), ({"q": "x", "query_id": 1}, 422)])
def test_compare_rejects_bad_input(client, params, status):
    assert client.get("/compare", params=params).status_code == status


def test_live_scores_match_the_offline_pipeline(client):
    """Guards against training/serving skew.

    Quantized models round differently depending on what else is in the batch, so
    single scores can move slightly. Systematic differences would fail this test.
    """
    reference = pd.read_parquet("tests/data/offline_scores.parquet")
    catalog, ranker = app.state.catalog, app.state.ranker
    live = pd.Series(0.0, index=reference.index)
    for query, frame in reference.groupby("query"):
        live[frame.index] = ranker.score(query, [catalog.products[p] for p in frame["product_id"]])
    assert (live - reference["score"]).abs().mean() < 0.08
    assert np.corrcoef(live, reference["score"])[0, 1] > 0.99
