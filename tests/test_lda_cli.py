import numpy as np
import pandas as pd
import pytest
import yaml

from topic_modeling import cli


@pytest.fixture
def sample(tmp_path, monkeypatch):
    texts = ["Climate change solar wind renewable energy", "Global warming flood storm damage coastal"]
    articles = pd.DataFrame([
        {"id": str(i), "text": texts[i % 2], "year": 2000 if i < 10 else 2023,
         "era": "early" if i < 10 else "recent", "climate_detector_prob": .9}
        for i in range(20)
    ])
    config = {"input": str(tmp_path / "articles.parquet"), "output": str(tmp_path / "out"),
              "random_state": 5400, "test_size": .2, "remove_climate_labels": True,
              "topic_labels": {"Topic 1": "Example label"},
              "vectorizer": {"min_df": 1, "max_df": 1.0, "max_features": 100, "ngram_range": [1, 2]},
              "model": {"n_topics": 2, "top_words": 3, "max_iter": 3, "learning_method": "batch", "n_jobs": 1}}
    path = tmp_path / "lda.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    #mock only disk loading; run real vectorization, training and analysis
    monkeypatch.setattr(cli, "load_articles", lambda path: articles.copy())
    return articles, config, path


def test_cli_defaults():
    args = cli.build_parser().parse_args([])
    assert args.config.as_posix() == "config/lda.yaml"
    assert args.input is None and args.output is None and not args.no_plots


def test_cli_exports(sample):
    _, config, path = sample
    args = cli.build_parser().parse_args(["--config", str(path)])
    results = cli.run_lda(args)
    from pathlib import Path
    out = Path(config["output"])
    assert len(list(out.glob("*.csv"))) == 6
    assert len(list((out / "figures").glob("*.png"))) == 6
    assert results["topic_summary"].loc[0, "label"] == "Example label"
    weights = results["article_topic_weights"][["Topic 1", "Topic 2"]]
    assert np.allclose(weights.sum(axis=1), 1)


def test_cli_no_plots(sample, tmp_path):
    _, _, path = sample
    out = tmp_path / "override"
    cli.main(["--config", str(path), "--output", str(out), "--no-plots"])
    assert len(list(out.glob("*.csv"))) == 6
    assert not (out / "figures").exists()


def test_cli_input_override(sample, monkeypatch, tmp_path):
    articles, _, path = sample
    override = tmp_path / "other.parquet"
    def load(input_path):
        assert input_path == override
        return articles.copy()
    monkeypatch.setattr(cli, "load_articles", load)
    cli.main(["--config", str(path), "--input", str(override), "--no-plots"])


def test_cli_relevance_guard(sample):
    articles, _, path = sample
    articles.loc[0, "climate_detector_prob"] = .2
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", str(path), "--no-plots"])
    assert exc.value.code == 1


def test_cli_from_summary(sample, tmp_path, monkeypatch):
    _, _, config_path = sample
    summary = tmp_path / "topic_summary.csv"
    pd.DataFrame({"topic": ["Topic 1"], "top_terms": ["solar, wind"]}).to_csv(summary, index=False)
    def fail(*args):
        pytest.fail("Summary-only mode must not load articles")
    monkeypatch.setattr(cli, "load_articles", fail)
    out = tmp_path / "overview"
    cli.main(["--config", str(config_path), "--from-summary", str(summary), "--output", str(out)])
    assert (out / "figures" / "lda_topics_overview.png").is_file()
