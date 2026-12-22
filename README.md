# Search Re-Ranker

A product search re-ranker, trained and tested on Amazon's public ESCI dataset. It takes the results of a keyword search and re-orders them by how well they match what the shopper asked for.

**[Live demo](https://search-reranker.vercel.app)**

![The demo comparing keyword search with the re-ranked order for one query](docs/demo.png)

## Results

Measured on the official ESCI Task 1 test split for the US: 8,956 queries and 181,701 labelled results, none used for training.

| Method | NDCG@10 | Gain over BM25 (95% CI) |
|---|---|---|
| Random order | 0.578 | −0.124 (−0.127 to −0.120) |
| BM25 on titles | 0.701 | baseline |
| Bi-encoder only | 0.713 | +0.012 (+0.008 to +0.016) |
| Cross-encoder only | 0.732 | +0.031 (+0.028 to +0.034) |
| LambdaMART, lexical features | 0.727 | +0.026 (+0.023 to +0.029) |
| LambdaMART, lexical + bi-encoder | 0.739 | +0.038 (+0.035 to +0.041) |
| **LambdaMART, lexical + bi-encoder + cross-encoder** | **0.745** | **+0.044 (+0.041 to +0.048)** |

- The final model beats BM25 on 59% of queries, loses on 37% and ties on 4%.
- Over the full result list, the final model's NDCG is 0.851. The [KDD Cup 2022 winner](https://arxiv.org/abs/2208.02958) reported 0.904 with an ensemble, on a test set covering three languages. This project is not state of the art. It uses two small general-purpose models, not fine-tuned on this data, and runs on a CPU.
- Re-ranking takes 236 ms at the median and 525 ms at the 95th percentile, for a median of 16 products, using 4 threads on a laptop i5-13500H.

NDCG@10 measures how close the top 10 is to the best possible order, where 1 is perfect. Gains follow the official task: Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0.

### What went wrong the first time

Version 1 reported an NDCG@10 of 0.91, which looked excellent and meant very little:

- It used a different gain scale and an easier set of queries, where random order already scored 0.84.
- It was never compared with a baseline. On the official test it scores **0.694, below BM25 at 0.701**.
- The demo scored the model against its own predictions, so it always looked better.

Version 2 started with the evaluation, and the model came second. The version 1 code is in the git history at `baffd12`.

## How it works

```mermaid
flowchart LR
  Q[Query and products] --> L[15 lexical features<br/>BM25, coverage, phrases, numbers]
  Q --> B[Bi-encoder<br/>MiniLM, quantized]
  Q --> C[Cross-encoder<br/>MiniLM, quantized]
  L --> R[LambdaMART]
  B --> R
  C --> R
  R --> O[Re-ranked products]
```

- **One code path.** Training and serving share the same feature code in `reranker/`, and a test compares live scores with offline ones.
- **Honest selection.** Model choices and early stopping use validation queries taken from the training split.
- **Judged demo.** The demo shows 200 randomly chosen test queries with their human labels, including the ones where the model does worse. The opening example was picked by hand, with a gain close to the average.

### Chrome extension

The extension re-orders Amazon search results using the local API. It can also favour well-reviewed products and move ads down. Those two adjustments are hand-set preferences, not learned or validated, because ESCI has no review or ad data.

It only reads titles and brands from the results page. On 300 test queries, using just those fields changed NDCG@10 by −0.004 (95% CI −0.017 to +0.009).

## Run it

Needs Python 3.11+ and Node 20.19+.

```bash
pip install -r requirements.txt
python -m scripts.fetch_models        # two ONNX models, 46 MB in total
uvicorn api.main:app --port 8000
```

In a second terminal:

```bash
cd ui
npm install
npm run dev
```

For the extension, open `chrome://extensions`, turn on Developer mode, choose **Load unpacked** and select `extension/`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
node --test tests/parse.test.js
```

### Reproduce the results

Download `shopping_queries_dataset_examples.parquet` and `shopping_queries_dataset_products.parquet` from [amazon-science/esci-data](https://github.com/amazon-science/esci-data) and save them as `data/raw/esci_full/examples.parquet` and `products.parquet`. Then run:

```bash
python -m scripts.prepare_data   # about 2 minutes
python -m scripts.score_pairs    # about 40 minutes on a laptop CPU, resumable
python -m scripts.train_eval     # writes models/evaluation.json
python -m scripts.build_demo
python -m scripts.eval_live      # writes models/live_evaluation.json
```

### Deploy

The site deploys to Vercel from `main`. The API runs in a Hugging Face Docker Space:

```bash
python -c "from huggingface_hub import login; login()"   # once, with a write token
python -m scripts.deploy_space
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /rerank` | Re-order up to 100 products. Modes: `relevance`, `balanced`, `fair` |
| `GET /compare?query_id=` or `?q=` | BM25 order next to the re-ranked order |
| `GET /queries` | Demo queries that have human labels |
| `GET /evaluation` | The benchmark results above, as JSON |
| `GET /health` | Status and version |

Interactive docs are at `/docs`.

## Limitations

- **"Without" is not understood.** Queries containing "without" or "not" score 0.585, against 0.759 for the rest. In a small template test, both neural models ranked "Headphones with Microphone" above plain "Headphones" for "headphones without microphone" in all 20 cases like it.
- **US English only.** Other languages have not been tested.
- **The extension depends on Amazon's page structure**, so a redesign can break it. It has been tested on a mock results page.
- **The demo catalogue is small**: about 19,000 products, mostly electronics.

## Data and models

[Amazon Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
