"""Tests for the actor mention analysis."""

import pandas as pd
import pytest
import yaml

from actors.analysis import (
    ActorLexicon,
    analyze_articles,
    load_config,
    politicization,
    run_analysis,
    summarize,
)
from actors.cli import main

CATEGORIES = {
    "scientists": ["scientist", "scientists", "climate scientists"],
    "partisan": ["Republicans", "Democrats"],
    "government": ["mayor", "city council"],
    "international": ["U.N."],
}


@pytest.fixture
def lexicon():
    """Build a small lexicon covering every matching rule."""
    return ActorLexicon(CATEGORIES)


def make_articles(texts, eras):
    """Create a small article table from texts and their eras."""
    years = {"early": 2005, "recent": 2023}
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(len(texts))],
            "text": texts,
            "year": [years[era] for era in eras],
            "era": eras,
        }
    )


def test_matches_whole_words_only(lexicon):
    """A term does not match inside a longer word."""
    assert lexicon.count("The mayoral race")["government"] == 0
    assert lexicon.count("The mayor spoke")["government"] == 1


def test_matching_ignores_case_and_spacing(lexicon):
    """Capitalization and extra spaces inside phrases do not matter."""
    assert lexicon.count("MAYOR and the City   Council")["government"] == 2


def test_terms_ending_in_punctuation(lexicon):
    """Terms ending in a period are still matched as whole terms."""
    assert lexicon.count("Officials at the U.N. met U.N. staff")["international"] == 2


def test_longer_terms_counted_once(lexicon):
    """A phrase is not also counted as the shorter term inside it."""
    assert lexicon.count("climate scientists and scientists")["scientists"] == 2


def test_analyze_decodes_scrambled_text(lexicon):
    """Mentions hidden in ROT47-scrambled paragraphs are counted."""
    articles = make_articles(["Teaser.\nkAm>2J@Ck^Am"], ["recent"])
    counts = analyze_articles(articles, lexicon)
    assert counts.loc[0, "government"] == 1


def test_analyze_requires_columns(lexicon):
    """Missing required columns stop the analysis with a clear error."""
    articles = make_articles(["the mayor"], ["recent"]).drop(columns="text")
    with pytest.raises(ValueError, match="Missing"):
        analyze_articles(articles, lexicon)


def test_summarize_shares_and_rates(lexicon):
    """Shares count articles and rates count mentions per 1,000 words."""
    articles = make_articles(
        ["the mayor spoke", "nothing here at all", "mayor mayor"],
        ["early", "early", "recent"],
    )
    counts = analyze_articles(articles, lexicon)
    summary = summarize(counts, lexicon.categories, "era", ["early", "recent"])
    rows = summary[summary["category"] == "government"].set_index("era")
    assert rows.loc["early", "pct_articles"] == pytest.approx(50)
    assert rows.loc["early", "mentions_per_1000_words"] == pytest.approx(1 / 7 * 1000)
    assert rows.loc["recent", "pct_articles"] == pytest.approx(100)


def test_politicization_ratio(lexicon):
    """The ratio divides the partisan share by the scientist share."""
    articles = make_articles(
        ["scientists agree", "Republicans and scientists"], ["early", "early"]
    )
    counts = analyze_articles(articles, lexicon)
    summary = summarize(counts, lexicon.categories, "era", ["early", "recent"])
    result = politicization(summary, "era").set_index("era")
    assert result.loc["early", "pct_scientists"] == pytest.approx(100)
    assert result.loc["early", "pct_partisan"] == pytest.approx(50)
    assert result.loc["early", "partisan_to_scientist_ratio"] == pytest.approx(0.5)


def test_run_analysis_rejects_unknown_era(lexicon):
    """An era outside the configured list stops the analysis."""
    articles = make_articles(["the mayor"], ["recent"])
    articles["era"] = "medieval"
    with pytest.raises(ValueError, match="era"):
        run_analysis(articles, lexicon, ["early", "recent"])


def test_load_config_rejects_empty_category(tmp_path):
    """A category without terms is reported as invalid."""
    path = tmp_path / "actors.yaml"
    path.write_text(
        yaml.safe_dump({"categories": {"scientists": []}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="scientists"):
        load_config(path)


def test_cli_writes_outputs(tmp_path):
    """The actors command runs end to end and saves its tables."""
    articles = make_articles(
        ["scientists and the mayor", "Republicans spoke"], ["early", "recent"]
    )
    data_path = tmp_path / "articles.parquet"
    articles.to_parquet(data_path, index=False)
    config = {
        "input": str(data_path),
        "output": str(tmp_path / "out"),
        "eras": ["early", "recent"],
        "categories": CATEGORIES,
    }
    config_path = tmp_path / "actors.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["--config", str(config_path), "--no-plots"])
    assert (tmp_path / "out" / "actors_by_era.csv").exists()
    assert (tmp_path / "out" / "politicization_by_era.csv").exists()


def test_visualizations_saved(lexicon, tmp_path):
    """Every chart is drawn and saved as an image."""
    import matplotlib

    matplotlib.use("Agg")
    from actors.visualization import generate_visualizations

    articles = make_articles(
        ["scientists and the mayor", "Republicans spoke"], ["early", "recent"]
    )
    results = run_analysis(articles, lexicon, ["early", "recent"])
    paths = generate_visualizations(results, tmp_path, min_articles=1)
    assert len(paths) == 3
    assert all(path.exists() for path in paths)
