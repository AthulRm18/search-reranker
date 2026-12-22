"""In-memory product catalogue with BM25 retrieval, used by the web demo."""

from collections import Counter, defaultdict

import pandas as pd

from reranker.features import K1, B
from reranker.text import tokenize

COLUMNS = {
    "product_title": "title",
    "product_brand": "brand",
    "product_color": "color",
    "product_bullet_point": "bullets",
    "product_description": "description",
}


class Catalog:
    def __init__(self, paths, stats):
        frame = pd.concat([pd.read_parquet(p, columns=["product_id", *COLUMNS]) for p in paths])
        frame = frame.dropna(subset=["product_title"]).drop_duplicates("product_id").rename(columns=COLUMNS)
        frame = frame.astype(object).where(frame.notna(), "")
        self.products = frame.set_index("product_id").to_dict("index")
        self.ids = list(self.products)
        self.stats = stats
        self.postings = defaultdict(list)
        self.lengths = []
        for position, product in enumerate(self.products.values()):
            tokens = tokenize(product["title"])
            self.lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                self.postings[token].append((position, count))

    def search(self, query, limit):
        """Product ids ordered by BM25 over titles, best first."""
        scores = defaultdict(float)
        for token in dict.fromkeys(tokenize(query)):
            idf = self.stats.idf(token)
            for position, count in self.postings.get(token, ()):
                norm = K1 * (1 - B + B * self.lengths[position] / self.stats.avg_title_len)
                scores[position] += idf * count * (K1 + 1) / (count + norm)
        best = sorted(scores, key=lambda p: (-scores[p], self.ids[p]))[:limit]
        return [self.ids[p] for p in best]
