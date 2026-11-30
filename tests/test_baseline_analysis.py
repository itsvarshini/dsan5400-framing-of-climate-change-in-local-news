import pandas as pd
import pytest

from baseline.analysis import analyze_articles, run_analysis, summarize_frequencies, load_keyword_groups, save_results


@pytest.fixture
def articles():
    return pd.DataFrame({
        "id": ["a", "b", "c"],
        "text": ["Climate change urgent urgent", "Other news today", "Climate change crisis"],
        "year": [2000, 2001, 2023],
        "era": ["early", "early", "recent"],
    })


GROUPS = {"terminology": ["climate change"], "intensity": ["urgent", "crisis"]}


def test_article_counts(articles):
    counts = analyze_articles(articles, GROUPS)
    assert len(counts) == 9
    row = counts.loc[(counts.id == "a") & (counts.keyword == "urgent")].iloc[0]
    assert row["count"] == 2
    assert row["mentions_per_1000_words"] == 500
    assert counts.loc[counts.id == "b", "count"].sum() == 0


def test_keyword_era_summary(articles):
    summary = summarize_frequencies(analyze_articles(articles, GROUPS))
    row = summary.loc[(summary.era == "early") & (summary.keyword == "urgent")].iloc[0]
    assert row.n_articles == 2
    assert row.total_words == 7
    assert row.total_mentions == 2
    assert row.mentions_per_1000_words == pytest.approx(2000 / 7)
    assert row.article_prevalence_pct == 50


def test_category_denominator(articles):
    summary = summarize_frequencies(analyze_articles(articles, GROUPS), level="category")
    row = summary.loc[(summary.era == "early") & (summary.category == "intensity")].iloc[0]
    assert row.total_words == 7
    assert row.n_articles == 2
    assert row.articles_with_keyword == 1


def test_category_presence_not_double_counted(articles):
    articles.loc[0, "text"] = "urgent crisis"
    summary = summarize_frequencies(analyze_articles(articles, GROUPS), level="category")
    row = summary.loc[(summary.era == "early") & (summary.category == "intensity")].iloc[0]
    assert row.total_mentions == 2
    assert row.articles_with_keyword == 1


def test_year_and_exports(articles, tmp_path):
    results = run_analysis(articles, GROUPS)
    assert set(results) == {"article_keyword_counts", "keyword_by_era", "keyword_by_year", "category_by_era", "category_by_year"}
    assert set(results["keyword_by_year"].year) == {2000, 2001, 2023}
    save_results(results, tmp_path)
    assert len(list(tmp_path.glob("*.csv"))) == 5


def test_missing_columns(articles):
    with pytest.raises(ValueError, match="Missing article columns"):
        analyze_articles(articles.drop(columns="text"), GROUPS)


def test_duplicate_ids(articles):
    articles.loc[1, "id"] = "a"
    with pytest.raises(ValueError, match="Duplicate article IDs"):
        analyze_articles(articles, GROUPS)


def test_config():
    groups = load_keyword_groups()
    assert "climate change" in groups["terminology"]
