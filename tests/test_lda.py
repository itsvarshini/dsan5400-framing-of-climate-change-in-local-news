import numpy as np
import pandas as pd
import pytest

from topic_modeling.preprocessing import prepare_articles, vectorize_articles
from topic_modeling.lda import train_lda, extract_topics, article_topic_weights


@pytest.fixture
def sample():
    texts = ["Climate change solar wind renewable energy", "Global warming flood storm damage coastal"]
    df = pd.DataFrame([{"id": str(i), "text": texts[i % 2], "year": 2000 if i < 10 else 2023,
                        "era": "early" if i < 10 else "recent"} for i in range(20)])
    config = {"random_state": 5400, "test_size": .2, "remove_climate_labels": True,
              "vectorizer": {"min_df": 1, "max_df": 1.0, "max_features": 100, "ngram_range": [1, 2]},
              "model": {"n_topics": 2, "top_words": 3, "max_iter": 3, "learning_method": "batch", "n_jobs": 1}}
    return df, config


def test_preprocessing(sample):
    df, config = sample
    result = prepare_articles(df, config)
    assert "Climate change" not in result.loc[0, "model_text"]
    assert result.loc[0, "text"] == df.loc[0, "text"]
    assert len(result) == len(df)


def test_duplicate_ids(sample):
    df, config = sample
    df.loc[1, "id"] = df.loc[0, "id"]
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_articles(df, config)


def test_relevance_guard(sample):
    df, config = sample
    df["climate_detector_prob"] = .2
    with pytest.raises(ValueError, match="relevance"):
        prepare_articles(df, config)


def test_split_and_vocabulary(sample):
    df, config = sample
    df = prepare_articles(df, config)
    X, vectorizer, train, heldout, mask = vectorize_articles(df, config)
    assert X.shape[0] == len(df)
    assert len(train) == 16 and len(heldout) == 4
    assert not set(train) & set(heldout)
    assert set(df.iloc[heldout].era) == {"early", "recent"}
    assert "solar" in vectorizer.vocabulary_
    assert mask.all()


def test_model_and_topics(sample):
    df, config = sample
    df = prepare_articles(df, config)
    X, vectorizer, train, heldout, mask = vectorize_articles(df, config)
    model = train_lda(X[train], config)
    summary, indices = extract_topics(model, vectorizer, 3)
    assert summary.topic.tolist() == ["Topic 1", "Topic 2"]
    assert indices.shape == (2, 3)
    modeled = article_topic_weights(df, X, model, mask)
    assert np.allclose(modeled[["Topic 1", "Topic 2"]].sum(axis=1), 1)
    assert len(modeled) == len(df)
