import pytest

from reranker.features import LEXICAL_FEATURES, CorpusStats, ProductTokens, lexical_features
from reranker.text import clean, product_text, tokenize

STATS = CorpusStats(1000, 10.0, 50.0, {"wireless": 300, "headphone": 50, "case": 200, "sony": 10, "black": 400})


def features(query, title, **fields):
    values = lexical_features(tokenize(query), ProductTokens.from_fields(title, **fields), STATS)
    return dict(zip(LEXICAL_FEATURES, values, strict=True))


def test_tokenize_handles_plurals_html_and_missing_text():
    assert tokenize("<b>Wireless</b> Headphones, 5.0") == ["wireless", "headphone", "5.0"]
    assert tokenize("glass bus batteries watches") == ["glass", "bus", "battery", "watch"]
    assert clean(None) == "" and clean(float("nan")) == ""


def test_product_text_skips_missing_fields():
    assert product_text("Mouse", None, float("nan"), "Quiet") == "Mouse Quiet"


def test_better_match_scores_higher():
    good, bad = (
        features("wireless headphones", "Sony Wireless Headphones"),
        features("wireless headphones", "Phone case"),
    )
    for name in ("bm25_title", "title_coverage", "title_phrase", "title_bigram_coverage"):
        assert good[name] > bad[name]
    assert bad["missing_idf_max"] > good["missing_idf_max"] == 0


def test_rare_terms_count_more():
    assert features("sony black", "sony")["title_idf_coverage"] > features("sony black", "black")["title_idf_coverage"]


def test_brand_needs_whole_token_match():
    assert features("sony headphones", "x", brand="Sony")["brand_in_query"] == 1
    assert features("sonya headphones", "x", brand="Sony")["brand_in_query"] == 0


def test_numbers():
    assert features("64 gb card", "128 gb card")["number_coverage"] == 0
    assert features("gb card", "128 gb card")["number_coverage"] == -1


@pytest.mark.parametrize(("query", "title"), [("", "Mouse"), ("mouse", ""), ("!!!", "???")])
def test_empty_input_is_finite(query, title):
    assert all(abs(v) < 1e6 for v in features(query, title).values())


def test_stats_round_trip(tmp_path):
    STATS.save(tmp_path / "stats.parquet")
    assert CorpusStats.load(tmp_path / "stats.parquet") == STATS
