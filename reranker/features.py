"""Lexical query-product features."""

import math
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import pyarrow as pa
import pyarrow.parquet as pq

from reranker.text import tokenize

K1, B = 1.2, 0.75

LEXICAL_FEATURES = [
    "bm25_title",
    "bm25_body",
    "title_coverage",
    "title_idf_coverage",
    "any_idf_coverage",
    "title_phrase",
    "title_bigram_coverage",
    "first_match_position",
    "brand_in_query",
    "color_in_query",
    "number_coverage",
    "missing_idf_max",
    "query_length",
    "title_length",
    "body_length",
]


@dataclass
class CorpusStats:
    """Document frequencies and field lengths. Built from products only, never labels."""

    n_docs: int
    avg_title_len: float
    avg_body_len: float
    doc_freq: dict

    def idf(self, token):
        df = self.doc_freq.get(token, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def save(self, path):
        table = pa.table({"token": list(self.doc_freq), "df": pa.array(self.doc_freq.values(), pa.int32())})
        meta = {k: str(getattr(self, k)) for k in ("n_docs", "avg_title_len", "avg_body_len")}
        pq.write_table(table.replace_schema_metadata(meta), path, compression="zstd")

    @classmethod
    def load(cls, path):
        table = pq.read_table(path)
        meta = {k.decode(): float(v) for k, v in table.schema.metadata.items() if not k.startswith(b"ARROW")}
        doc_freq = dict(zip(table["token"].to_pylist(), table["df"].to_pylist(), strict=True))
        return cls(int(meta["n_docs"]), meta["avg_title_len"], meta["avg_body_len"], doc_freq)


@dataclass
class ProductTokens:
    title: list
    body: list
    brand: list
    color: list

    @classmethod
    def from_fields(cls, title, brand="", color="", bullets="", description=""):
        return cls(tokenize(title), tokenize(bullets) + tokenize(description), tokenize(brand), tokenize(color))


def _bm25(query, idf, tokens, avg_len):
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    norm = K1 * (1 - B + B * len(tokens) / avg_len)
    return sum(idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm) for t in query if t in counts)


def _phrase_in(needle, haystack):
    n = len(needle)
    return n > 0 and any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def lexical_features(query_tokens, product, stats):
    """Return the values of LEXICAL_FEATURES, in order."""
    query = list(dict.fromkeys(query_tokens))
    idf = {t: stats.idf(t) for t in query}
    total_idf = sum(idf.values()) or 1.0
    title, body = set(product.title), set(product.body)
    anywhere = title | body | set(product.brand) | set(product.color)

    bigrams = set(pairwise(query_tokens))
    title_bigrams = set(pairwise(product.title))
    numbers = [t for t in query if t[0].isdigit()]
    first = next((i for i, t in enumerate(product.title) if t in idf), None)

    return [
        _bm25(query, idf, product.title, stats.avg_title_len),
        _bm25(query, idf, product.body, stats.avg_body_len),
        sum(t in title for t in query) / max(len(query), 1),
        sum(idf[t] for t in query if t in title) / total_idf,
        sum(idf[t] for t in query if t in anywhere) / total_idf,
        float(_phrase_in(query_tokens, product.title)),
        len(bigrams & title_bigrams) / len(bigrams) if bigrams else 0.0,
        1.0 if first is None else first / len(product.title),
        float(_phrase_in(product.brand, query_tokens)),
        float(_phrase_in(product.color, query_tokens)),
        sum(t in anywhere for t in numbers) / len(numbers) if numbers else -1.0,
        max((idf[t] for t in query if t not in anywhere), default=0.0),
        float(len(query_tokens)),
        float(len(product.title)),
        float(len(product.body)),
    ]
