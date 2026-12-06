"""Run LDA topic modeling on the shared climate-news corpus."""
import argparse
import logging
from pathlib import Path

from .analysis import run_analysis, save_results
from .lda import article_topic_weights, extract_topics, train_lda
from .preprocessing import (
    load_articles, load_config, prepare_articles, vectorize_articles,
)

logger = logging.getLogger(__name__)


def build_parser():
    parser = argparse.ArgumentParser(description="LDA climate-news topic modeling")
    parser.add_argument("--config", type=Path, default=Path("config/lda.yaml"))
    parser.add_argument("--input", type=Path, help="Override configured Parquet path")
    parser.add_argument("--output", type=Path, help="Override configured output path")
    parser.add_argument("--no-plots", action="store_true", help="Only export CSV tables")
    parser.add_argument("--from-summary", type=Path, help="Regenerate the topic overview from an existing topic_summary.csv")
    return parser


def run_lda(args):
    #load config and allow paths to be overridden without editing yaml
    config = load_config(args.config)
    input_path = args.input if args.input is not None else Path(config["input"])
    output_dir = args.output if args.output is not None else Path(config["output"])
    logger.info("Loading articles from %s", input_path)
    articles = prepare_articles(load_articles(input_path), config)

    #learn vocabulary from training articles and keep evaluation data separate
    X_all, vectorizer, train_idx, heldout_idx, mask = vectorize_articles(articles, config)
    logger.info("Training: %s; held-out: %s; excluded: %s", len(train_idx),
                len(heldout_idx), len(articles) - int(mask.sum()))
    model = train_lda(X_all[train_idx], config)
    summary, indices = extract_topics(model, vectorizer, config["model"]["top_words"])
    modeled = article_topic_weights(articles, X_all, model, mask)

    #evaluate on held-out articles but summarize topic mixtures across all usable articles
    results = run_analysis(modeled, summary, indices, X_all[heldout_idx],
                           topic_labels=config.get("topic_labels"), articles=articles)
    save_results(results, output_dir)
    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        from .visualization import generate_visualizations
        generate_visualizations(results, output_dir / "figures")
    logger.info("Mean held-out NPMI: %.4f", results["topic_summary"]["heldout_npmi"].mean())
    logger.info("Saved LDA results to %s", output_dir)
    return results


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.from_summary is not None:
            import matplotlib
            matplotlib.use("Agg")
            import pandas as pd
            from .visualization import plot_topic_overview
            config = load_config(args.config)
            summary = pd.read_csv(args.from_summary)
            labels = config.get("topic_labels") or {}
            if "label" not in summary:
                summary["label"] = summary["topic"]
            summary["label"] = [labels.get(topic, label) for topic, label in
                                zip(summary["topic"], summary["label"])]
            output_dir = args.output if args.output is not None else Path(config["output"])
            logger.info("Saved %s", plot_topic_overview(summary, output_dir / "figures"))
        else:
            run_lda(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"LDA error: {exc}\n")


if __name__ == "__main__":
    main()
