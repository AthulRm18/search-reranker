FROM python:3.11-slim

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY reranker reranker
COPY scripts/__init__.py scripts/fetch_models.py scripts/
RUN python -m scripts.fetch_models && rm -rf /root/.cache

COPY api api
COPY models/ranker_v2.lgb models/corpus_stats.parquet models/evaluation.json models/
COPY data/demo data/demo
COPY data/raw/esci/products.parquet data/raw/esci/products.parquet

USER app
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
