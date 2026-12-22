"""The trained ranker: lexical features and neural scores combined by LambdaMART."""

from pathlib import Path

import lightgbm as lgb
import numpy as np

from reranker.features import LEXICAL_FEATURES, CorpusStats, ProductTokens, lexical_features
from reranker.neural import BiEncoder, CrossEncoder
from reranker.text import product_text, tokenize

FEATURES = [*LEXICAL_FEATURES, "bi_encoder", "cross_encoder"]


class Ranker:
    def __init__(self, models=Path("models"), threads=None):
        self.stats = CorpusStats.load(models / "corpus_stats.parquet")
        self.model = lgb.Booster(model_file=str(models / "ranker_v2.lgb"))
        if self.model.feature_name() != FEATURES:
            raise ValueError("ranker_v2.lgb was trained with different features")
        self.bi_encoder = BiEncoder(threads)
        self.cross_encoder = CrossEncoder(threads)

    def score(self, query, products):
        """Relevance of each product (a dict with title, brand, color, bullets, description)."""
        if not products:
            return np.array([])
        query_tokens = tokenize(query)
        lexical = np.array(
            [lexical_features(query_tokens, ProductTokens.from_fields(**p), self.stats) for p in products]
        )
        texts = [product_text(p["title"], p["brand"], p["color"], p["bullets"])[:500] for p in products]
        vectors = self.bi_encoder.encode([query, *texts], 32)
        cosine = vectors[1:] @ vectors[0]
        logits = self.cross_encoder.score([(query, t) for t in texts], 32)
        return self.model.predict(np.column_stack([lexical, cosine, logits]))
