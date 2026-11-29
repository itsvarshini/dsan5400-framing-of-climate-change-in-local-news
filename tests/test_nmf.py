"""Tests for NMF topic modeling and the TF-IDF vectorizer option."""

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from topic_modeling.lda import extract_topics
from topic_modeling.nmf import article_topic_weights, normalize_weights, train_nmf
from topic_modeling.nmf_cli import main
from topic_modeling.preprocessing import prepare_articles, vectorize_articles


@pytest.fixture
def sample():
    """Build a tiny two-theme corpus and an NMF configuration."""
    texts = [
        "Climate change solar wind renewable energy",
        "Global warming flood storm damage coastal",
    ]
    rows = [
        {
            "id": str(i),
            "text": texts[i % 2],
            "year": 2000 if i < 10 else 2023,
            "era": "early" if i < 10 else "recent",
        }
        for i in range(20)
    ]
    config = {
        "random_state": 5400,
        "test_size": 0.2,
        "remove_climate_labels": True,
        "vectorizer_type": "tfidf",
        "vectorizer": {
            "min_df": 1,
            "max_df": 1.0,
            "max_features": 100,
            "ngram_range": [1, 2],
        },
        "model": {"n_topics": 2, "top_words": 3, "max_iter": 400, "init": "nndsvda"},
    }
    return pd.DataFrame(rows), config


def test_normalize_weights_rows_sum_to_one():
    """Each nonzero row is rescaled to sum to one."""
    weights = np.array([[2.0, 2.0], [1.0, 3.0]])
    result = normalize_weights(weights)
    assert np.allclose(result.sum(axis=1), 1)
    assert np.allclose(result[1], [0.25, 0.75])


def test_normalize_weights_zero_row_is_nan():
    """An all-zero row becomes missing instead of an even split."""
    result = normalize_weights(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert np.isnan(result[0]).all()
    assert np.allclose(result[1], [0.5, 0.5])


def test_default_vectorizer_is_count(sample):
    """Configs without vectorizer_type keep LDA's count vectorizer."""
    df, config = sample
    config.pop("vectorizer_type")
    _, vectorizer, _, _, _ = vectorize_articles(prepare_articles(df, config), config)
    assert type(vectorizer) is CountVectorizer


def test_tfidf_vectorizer_selected(sample):
    """The tfidf option produces TF-IDF weights between zero and one."""
    df, config = sample
    X, vectorizer, _, _, _ = vectorize_articles(prepare_articles(df, config), config)
    assert type(vectorizer) is TfidfVectorizer
    assert X.max() <= 1


def test_unknown_vectorizer_raises(sample):
    """A misspelled vectorizer type stops with a clear error."""
    df, config = sample
    config["vectorizer_type"] = "tfdif"
    with pytest.raises(ValueError, match="vectorizer_type"):
        vectorize_articles(prepare_articles(df, config), config)


def test_train_and_extract_topics(sample):
    """NMF learns the requested number of topics with top words."""
    df, config = sample
    X, vectorizer, train, _, _ = vectorize_articles(
        prepare_articles(df, config), config
    )
    model = train_nmf(X[train], config)
    summary, indices = extract_topics(model, vectorizer, 3)
    assert summary["topic"].tolist() == ["Topic 1", "Topic 2"]
    assert indices.shape == (2, 3)


def test_article_weights_sum_to_one(sample):
    """Every modeled article gets a topic mixture that sums to one."""
    df, config = sample
    articles = prepare_articles(df, config)
    X, _, train, _, mask = vectorize_articles(articles, config)
    model = train_nmf(X[train], config)
    modeled = article_topic_weights(articles, X, model, mask)
    assert len(modeled) == len(df)
    assert np.allclose(modeled[["Topic 1", "Topic 2"]].sum(axis=1), 1)


def test_cli_writes_outputs(sample, tmp_path):
    """The nmf command runs end to end and saves the analysis tables."""
    df, config = sample
    data_path = tmp_path / "articles.parquet"
    df.to_parquet(data_path, index=False)
    config["input"] = str(data_path)
    config["output"] = str(tmp_path / "out")
    config_path = tmp_path / "nmf.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["--config", str(config_path), "--no-plots"])
    assert (tmp_path / "out" / "topic_summary.csv").exists()
    assert (tmp_path / "out" / "topic_prevalence_by_era.csv").exists()
