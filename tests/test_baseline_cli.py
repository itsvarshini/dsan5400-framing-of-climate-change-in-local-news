from pathlib import Path

import pandas as pd
import pytest

from baseline import cli


@pytest.fixture
def sample(monkeypatch, tmp_path):
    #mock Parquet loading so the CLI tests do not need the real dataset
    articles = pd.DataFrame({"id": [1, 2], "text": ["Climate change is urgent.", "Global warming is a crisis."],
                             "year": [2000, 2023], "era": ["early", "recent"],
                             "climate_detector_prob": [0.9, 0.8]})
    monkeypatch.setattr(pd, "read_parquet", lambda path: articles.copy())
    config = tmp_path / "baseline.yaml"
    config.write_text("keywords:\n  terminology: [climate change, global warming]\n  intensity: [urgent, crisis]\n", encoding="utf-8")
    return articles, config


def test_cli_defaults():
    args = cli.build_parser().parse_args([])
    assert args.output == Path("outputs/baseline")
    assert args.relevance_threshold is None


def test_cli_exports(sample, tmp_path):
    _, config = sample
    output = tmp_path / "results"
    cli.main(["--config", str(config), "--output", str(output)])
    assert len(list(output.glob("*.csv"))) == 5
    assert len(list((output / "figures").glob("*.png"))) == 6


def test_cli_no_plots(sample, tmp_path):
    _, config = sample
    output = tmp_path / "results"
    cli.main(["--config", str(config), "--output", str(output), "--no-plots"])
    assert len(list(output.glob("*.csv"))) == 5
    assert not (output / "figures").exists()


def test_cli_relevance_guard(sample, tmp_path):
    articles, config = sample
    articles.loc[1, "climate_detector_prob"] = 0.2
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", str(config), "--output", str(tmp_path / "results"), "--no-plots"])
    assert exc.value.code == 1


def test_cli_explicit_threshold(sample, tmp_path):
    articles, config = sample
    articles.loc[1, "climate_detector_prob"] = 0.2
    args = cli.build_parser().parse_args(["--config", str(config), "--output", str(tmp_path / "results"), "--no-plots", "--relevance-threshold", "0.5"])
    results = cli.run_baseline(args)
    assert results["article_keyword_counts"]["id"].unique().tolist() == [1]
