import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from topic_modeling.analysis import (
    heldout_npmi, representative_articles, topic_prevalence, run_analysis,
    save_results,
)


@pytest.fixture
def modeled():
    return pd.DataFrame({
        "id": ["a", "b", "c"], "era": ["early", "early", "recent"],
        "year": [2000, 2000, 2023], "text": ["solar", "flood", "wind"],
        "Topic 1": [.8, .2, .7], "Topic 2": [.2, .8, .3],
    })


def test_npmi_perfect_cooccurrence():
    X = csr_matrix([[1, 1], [0, 0], [1, 1], [0, 0]])
    assert heldout_npmi(X, [[0, 1]]) == pytest.approx([1.0])


def test_npmi_no_cooccurrence():
    X = csr_matrix([[1, 0], [0, 1]])
    assert heldout_npmi(X, [[0, 1]]) == [-1.0]


def test_npmi_independence_and_missing():
    X = csr_matrix([[1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    values = heldout_npmi(X, [[0, 1], [0, 2]])
    assert values[0] == pytest.approx(0)
    assert np.isnan(values[1])


def test_representative_articles(modeled):
    result = representative_articles(modeled, ["Topic 1", "Topic 2"])
    assert len(result) == 4
    assert result.iloc[0]["id"] == "a"
    assert result.iloc[2]["id"] == "b"


def test_era_prevalence(modeled):
    result = topic_prevalence(modeled, ["Topic 1", "Topic 2"]).set_index("era")
    assert result.loc["early", "Topic 1"] == pytest.approx(50)
    assert result.loc["early", "n_articles"] == 2
    assert result.loc["paris", "n_articles"] == 0
    assert np.isnan(result.loc["paris", "Topic 1"])


def test_annual_prevalence(modeled):
    result = topic_prevalence(modeled, ["Topic 1", "Topic 2"], "year").set_index("year")
    assert len(result) == 30
    assert result.loc[2023, "Topic 1"] == pytest.approx(70)


def test_analysis_and_exports(modeled, tmp_path):
    summary = pd.DataFrame({"topic": ["Topic 1", "Topic 2"], "top_terms": ["solar, wind", "flood, rain"]})
    X = csr_matrix([[1, 1], [0, 0]])
    articles = pd.concat([modeled, pd.DataFrame({"id": ["d"], "era": ["recent"]})], ignore_index=True)
    results = run_analysis(modeled, summary, [[0, 1], [0, 1]], X,
                           {"Topic 1": "Energy"}, articles)
    assert results["topic_summary"]["label"].tolist() == ["Energy", "Topic 2"]
    assert results["modeling_coverage"].set_index("era").loc["recent", "n_excluded"] == 1
    paths = save_results(results, tmp_path)
    assert len(paths) == 6 and all(p.exists() for p in paths)
    assert len(pd.read_csv(tmp_path / "article_topic_weights.csv")) == 3
