import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from topic_modeling.analysis import run_analysis
from topic_modeling.visualization import (
    generate_visualizations, prevalence_matrix, plot_topic_coherence,
)


@pytest.fixture
def results():
    modeled = pd.DataFrame({
        "id": ["a", "b", "c"], "era": ["early", "early", "recent"],
        "year": [2000, 2000, 2023], "text": ["solar", "flood", "wind"],
        "Topic 1": [.8, .2, .7], "Topic 2": [.2, .8, .3],
    })
    summary = pd.DataFrame({"topic": ["Topic 1", "Topic 2"],
                            "top_terms": ["solar, wind", "flood, rain"]})
    return run_analysis(modeled, summary, [[0, 1], [0, 1]],
                        csr_matrix([[1, 1], [0, 0]]), {"Topic 1": "Energy"})


def test_generate_visualizations(results, tmp_path):
    paths = generate_visualizations(results, tmp_path)
    assert len(paths) == 5
    assert len(set(paths)) == 5
    assert all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in paths)


def test_missing_eras(results):
    table = prevalence_matrix(results["topic_prevalence_by_era"], results["topic_summary"])
    assert table.shape == (2, 5)
    assert table["paris"].isna().all()
    assert table.loc["Topic 1", "early"] == pytest.approx(50)


def test_missing_years(results):
    table = prevalence_matrix(results["topic_prevalence_by_year"], results["topic_summary"], "year")
    assert table.shape == (2, 30)
    assert table[1995].isna().all()
    assert table.loc["Topic 1", 2023] == pytest.approx(70)


def test_invalid_group(results):
    with pytest.raises(ValueError):
        prevalence_matrix(results["topic_prevalence_by_era"], results["topic_summary"], "month")


def test_missing_coherence(results, tmp_path):
    summary = results["topic_summary"].copy()
    summary["heldout_npmi"] = [np.nan, -0.5]
    assert plot_topic_coherence(summary, tmp_path).exists()
