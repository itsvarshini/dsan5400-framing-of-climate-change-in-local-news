import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest
from baseline.analysis import run_analysis
from baseline.visualization import (
    generate_visualizations, plot_keyword_trends, plot_category_heatmap,
    _keyword_table,
)


@pytest.fixture
def results():
    articles = pd.DataFrame({
        "id": [1, 2, 3], "year": [2000, 2016, 2023],
        "era": ["early", "paris", "recent"],
        "text": ["Global warming is urgent", "Climate change is urgent",
                 "Climate change requires action"],
    })
    return run_analysis(articles, {
        "terminology": ["global warming", "climate change"],
        "intensity": ["urgent"],
    })


def test_generate_visualizations(results, tmp_path):
    paths = generate_visualizations(results, tmp_path)
    assert len(paths) == 6
    assert len(set(paths)) == 6
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_missing_eras_remain_missing(results):
    table = _keyword_table(results["keyword_by_era"], "terminology", "era")
    assert table.loc["copenhagen"].isna().all()
    assert table.loc["early", "climate change"] == 0


def test_missing_years_remain_missing(results):
    table = _keyword_table(results["keyword_by_year"], "terminology", "year")
    assert len(table) == 30
    assert table.loc[2001].isna().all()


def test_invalid_category(results, tmp_path):
    with pytest.raises(ValueError, match="No keyword results"):
        plot_keyword_trends(results["keyword_by_era"], tmp_path, "unknown")


def test_invalid_metric(results, tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        plot_category_heatmap(results["category_by_era"], tmp_path, "bad")
