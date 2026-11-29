"""Run NMF topic modeling on the shared climate-news corpus."""

import argparse
import logging
from pathlib import Path

from .analysis import run_analysis, save_results
from .lda import extract_topics
from .nmf import article_topic_weights, train_nmf
from .preprocessing import (
    load_articles,
    load_config,
    prepare_articles,
    vectorize_articles,
)

logger = logging.getLogger(__name__)


def build_parser():
    """Create the argument parser for the NMF command.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(description="NMF climate-news topic modeling")
    parser.add_argument("--config", type=Path, default=Path("config/nmf.yaml"))
    parser.add_argument("--input", type=Path, help="Override configured Parquet path")
    parser.add_argument("--output", type=Path, help="Override configured output path")
    parser.add_argument(
        "--no-plots", action="store_true", help="Only export CSV tables"
    )
    return parser


def run_nmf(args):
    """Train NMF, evaluate it on held-out articles, and save tables and figures.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        dict: Result tables produced by the shared analysis.
    """
    config = load_config(args.config)
    input_path = args.input if args.input is not None else Path(config["input"])
    output_dir = args.output if args.output is not None else Path(config["output"])
    logger.info("Loading articles from %s", input_path)
    articles = prepare_articles(load_articles(input_path), config)
    X_all, vectorizer, train_idx, heldout_idx, mask = vectorize_articles(
        articles, config
    )
    excluded = len(articles) - int(mask.sum())
    logger.info(
        "Training: %s; held-out: %s; excluded: %s",
        len(train_idx),
        len(heldout_idx),
        excluded,
    )
    model = train_nmf(X_all[train_idx], config)
    logger.info("NMF reconstruction error: %.4f", model.reconstruction_err_)
    summary, indices = extract_topics(model, vectorizer, config["model"]["top_words"])
    modeled = article_topic_weights(articles, X_all, model, mask)
    results = run_analysis(
        modeled,
        summary,
        indices,
        X_all[heldout_idx],
        topic_labels=config.get("topic_labels"),
        articles=articles,
    )
    save_results(results, output_dir)
    if not args.no_plots:
        import matplotlib

        matplotlib.use("Agg")
        from .visualization import generate_visualizations

        generate_visualizations(results, output_dir / "figures", model_name="NMF")
    mean_npmi = results["topic_summary"]["heldout_npmi"].mean()
    logger.info("Mean held-out NPMI: %.4f", mean_npmi)
    logger.info("Saved NMF results to %s", output_dir)
    return results


def main(argv=None):
    """Parse arguments and run NMF, exiting with an error message on failure.

    Args:
        argv (list[str] | None): Arguments to parse; defaults to sys.argv.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_nmf(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"NMF error: {exc}\n")


if __name__ == "__main__":
    main()
