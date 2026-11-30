"""Measure which types of actors appear in climate-related local news."""

import re
from pathlib import Path

import pandas as pd
import yaml

from topic_modeling.preprocessing import decode_scrambled

REQUIRED_COLUMNS = ["id", "text", "year", "era"]


def load_config(path="config/actors.yaml"):
    """Load the actor configuration and check its categories.

    Args:
        path (str | Path): Location of the YAML configuration.

    Returns:
        dict: The configuration with input, output, eras and categories.

    Raises:
        ValueError: If the categories are missing or any category is empty.
    """
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    categories = config.get("categories")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("Expected nonempty actor categories")
    for name, terms in categories.items():
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"Invalid actor category: {name}")
    return config


def term_pattern(term):
    """Turn one term into a regex that allows any whitespace between its words.

    Args:
        term (str): A word or phrase such as "city council".

    Returns:
        str: The escaped regex for that term.
    """
    words = [re.escape(word) for word in term.split()]
    return r"\s+".join(words)


def compile_category(terms):
    """Compile one case-insensitive regex that matches any term as a whole word.

    Longer terms are tried first, so "climate scientist" counts once
    instead of also counting "scientist".

    Args:
        terms (list[str]): The category's words and phrases.

    Returns:
        re.Pattern: The compiled pattern.
    """
    ordered = sorted(set(terms), key=len, reverse=True)
    alternatives = "|".join(term_pattern(term) for term in ordered)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", flags=re.IGNORECASE)


class ActorLexicon:
    """Count mentions of each actor category in a text.

    Attributes:
        categories (list[str]): Category names in configuration order.
        patterns (dict[str, re.Pattern]): One compiled pattern per category.
    """

    def __init__(self, categories):
        """Compile a pattern for every category.

        Args:
            categories (dict[str, list[str]]): Category names mapped to terms.
        """
        self.categories = list(categories)
        self.patterns = {
            name: compile_category(terms) for name, terms in categories.items()
        }

    def count(self, text):
        """Count mentions of every category in one text.

        Args:
            text (str): The article text.

        Returns:
            dict[str, int]: Mentions per category.
        """
        return {
            name: len(pattern.findall(text)) for name, pattern in self.patterns.items()
        }


def analyze_articles(articles, lexicon):
    """Count actor mentions in every article after decoding scrambled text.

    Args:
        articles (pd.DataFrame): Articles with id, text, year and era.
        lexicon (ActorLexicon): The compiled actor categories.

    Returns:
        pd.DataFrame: One row per article with word counts and category counts.

    Raises:
        ValueError: If required columns are missing or there are no articles.
    """
    missing = set(REQUIRED_COLUMNS) - set(articles.columns)
    if missing:
        raise ValueError(f"Missing article columns: {sorted(missing)}")
    if articles.empty:
        raise ValueError("No articles to analyze")
    texts = articles["text"].fillna("").map(decode_scrambled)
    counts = pd.DataFrame([lexicon.count(text) for text in texts], index=articles.index)
    result = articles[["id", "year", "era"]].copy()
    result["word_count"] = texts.str.split().str.len()
    return pd.concat([result, counts], axis=1).reset_index(drop=True)


def summarize(article_counts, categories, by="era", order=None):
    """Summarize actor presence and mention rates by era or year.

    Args:
        article_counts (pd.DataFrame): Output of analyze_articles.
        categories (list[str]): Category names to summarize.
        by (str): Either "era" or "year".
        order (list | None): Optional order for the grouping values.

    Returns:
        pd.DataFrame: One row per group and category with the share of
            articles mentioning it and mentions per 1,000 words.

    Raises:
        ValueError: If by is not "era" or "year".
    """
    if by not in ("era", "year"):
        raise ValueError("by must be 'era' or 'year'")
    groups = article_counts[by]
    present = article_counts[categories].gt(0).groupby(groups).mean().mul(100)
    words = article_counts.groupby(by)["word_count"].sum()
    rates = (
        article_counts[categories].groupby(groups).sum().div(words, axis=0).mul(1000)
    )
    sizes = article_counts.groupby(by).size()
    summary = pd.DataFrame(
        {"pct_articles": present.stack(), "mentions_per_1000_words": rates.stack()}
    )
    summary = summary.rename_axis([by, "category"]).reset_index()
    summary.insert(1, "n_articles", summary[by].map(sizes))
    if order is not None:
        summary[by] = pd.Categorical(summary[by], categories=order, ordered=True)
    return summary.sort_values([by, "category"]).reset_index(drop=True)


def politicization(summary, by="era"):
    """Compare partisan and scientist mentions, following Chinn et al. (2020).

    Args:
        summary (pd.DataFrame): Output of summarize.
        by (str): The grouping column used in summary.

    Returns:
        pd.DataFrame: Shares of articles mentioning partisan actors and
            scientists, and the ratio of the two.
    """
    pivot = summary.pivot(index=by, columns="category", values="pct_articles")
    result = pd.DataFrame(
        {"pct_partisan": pivot["partisan"], "pct_scientists": pivot["scientists"]}
    )
    result["partisan_to_scientist_ratio"] = (
        result["pct_partisan"] / result["pct_scientists"]
    )
    return result.reset_index()


def run_analysis(articles, lexicon, eras):
    """Produce every actor table without writing files.

    Args:
        articles (pd.DataFrame): Articles with id, text, year and era.
        lexicon (ActorLexicon): The compiled actor categories.
        eras (list[str]): Era names in chronological order.

    Returns:
        dict[str, pd.DataFrame]: Named result tables.

    Raises:
        ValueError: If an article has an era not listed in eras.
    """
    if not articles["era"].isin(eras).all():
        raise ValueError("Unexpected era in dataset")
    counts = analyze_articles(articles, lexicon)
    by_era = summarize(counts, lexicon.categories, "era", eras)
    by_year = summarize(counts, lexicon.categories, "year")
    results = {
        "article_actor_counts": counts,
        "actors_by_era": by_era,
        "actors_by_year": by_year,
    }
    if {"scientists", "partisan"} <= set(lexicon.categories):
        results["politicization_by_era"] = politicization(by_era, "era")
        results["politicization_by_year"] = politicization(by_year, "year")
    return results


def save_results(results, output_dir):
    """Write every result table to a CSV file.

    Args:
        results (dict[str, pd.DataFrame]): Named result tables.
        output_dir (str | Path): Folder to write into.

    Returns:
        list[Path]: Paths of the files written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in results.items():
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths
