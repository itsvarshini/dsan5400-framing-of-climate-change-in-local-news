"""Article-level keyword counts and temporal summaries for the baseline."""
from pathlib import Path

import pandas as pd
import yaml

from .keywords import count_keywords

DEFAULT_INPUT = Path("data/cleaned/climate_articles_full_cleaned.parquet")
ERAS = ["early", "copenhagen", "paris", "emergency", "recent"]
REQUIRED_COLUMNS = ["id", "text", "year", "era"]


def load_keyword_groups(path="config/baseline.yaml"):
    #load the analytical keywords, not the extraction keywords
    with open(path, encoding="utf-8") as file:
        groups = yaml.safe_load(file)["keywords"]
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Expected nonempty keyword groups")
    for name, words in groups.items():
        if not isinstance(words, list) or not words or any(
            not isinstance(word, str) or not word.strip() for word in words
        ):
            raise ValueError(f"Invalid keyword group: {name}")
        if len({word.casefold().strip() for word in words}) != len(words):
            raise ValueError(f"Duplicate keywords in group: {name}")
    return groups


def load_articles(path=DEFAULT_INPUT, relevance_threshold=None):
    #read the shared dataset; only filter again if explicitly requested
    articles = pd.read_parquet(path)
    if relevance_threshold is not None:
        if not 0 <= relevance_threshold <= 1:
            raise ValueError("Relevance threshold must be between 0 and 1")
        articles = articles.loc[
            articles["climate_detector_prob"] >= relevance_threshold
        ].copy()
    return articles


def analyze_articles(articles, keyword_groups):
    """Return one row per article and keyword, including zero counts."""
    missing = set(REQUIRED_COLUMNS) - set(articles.columns)
    if missing:
        raise ValueError(f"Missing article columns: {sorted(missing)}")
    if articles.empty:
        raise ValueError("No articles to analyze")
    if articles[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Required article fields contain missing values")
    if articles["id"].duplicated().any():
        raise ValueError("Duplicate article IDs; check shared dataset")
    if not articles["era"].isin(ERAS).all():
        raise ValueError("Unexpected era in shared dataset")
    #count each unique phrase once per article, even across categories
    unique_keywords = list(dict.fromkeys(
        word for words in keyword_groups.values() for word in words
    ))
    rows = []
    for article in articles[REQUIRED_COLUMNS].itertuples(index=False):
        if not isinstance(article.text, str) or not article.text.strip():
            raise ValueError(f"Invalid article text for ID {article.id}")
        word_count = len(article.text.split())
        counts = count_keywords(article.text, unique_keywords)
        for category, keywords in keyword_groups.items():
            for keyword in keywords:
                count = counts[keyword]
                rows.append((article.id, article.year, article.era, category,
                             keyword, word_count, count, count > 0))
    result = pd.DataFrame(rows, columns=[
        "id", "year", "era", "category", "keyword", "word_count",
        "count", "present",
    ])
    result["mentions_per_1000_words"] = (
        result["count"] / result["word_count"] * 1000
    )
    return result


def summarize_frequencies(article_counts, by="era", level="keyword"):
    """Aggregate counts using corpus word totals and article denominators."""
    if by not in ("era", "year"):
        raise ValueError("by must be 'era' or 'year'")
    if level not in ("keyword", "category"):
        raise ValueError("level must be 'keyword' or 'category'")
    keys = [by, "category"]
    if level == "keyword":
        keys.append("keyword")
    #collapse to one row per article and analysis group before aggregating
    #category counts sum phrase matches; overlapping phrases can count twice
    per_article = article_counts.groupby(
        keys + ["id"], observed=True, sort=False
    ).agg(count=("count", "sum"), word_count=("word_count", "first"),
          present=("present", "any")).reset_index()
    summary = per_article.groupby(keys, observed=True, sort=False).agg(
        n_articles=("id", "size"), total_words=("word_count", "sum"),
        total_mentions=("count", "sum"), articles_with_keyword=("present", "sum")
    ).reset_index()
    summary["mentions_per_1000_words"] = (
        summary["total_mentions"] / summary["total_words"] * 1000
    )
    summary["article_prevalence_pct"] = (
        summary["articles_with_keyword"] / summary["n_articles"] * 100
    )
    if by == "era":
        summary["era"] = pd.Categorical(summary["era"], ERAS, ordered=True)
    return summary.sort_values(keys).reset_index(drop=True)


def run_analysis(articles, keyword_groups):
    #generate all tables without plotting or writing files
    counts = analyze_articles(articles, keyword_groups)
    results = {"article_keyword_counts": counts}
    for by in ("era", "year"):
        for level in ("keyword", "category"):
            results[f"{level}_by_{by}"] = summarize_frequencies(counts, by, level)
    return results


def save_results(results, output_dir="outputs/baseline"):
    #save tables for later visualization and reporting
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
