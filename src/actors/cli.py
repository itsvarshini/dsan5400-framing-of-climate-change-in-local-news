"""Run the actor analysis on the shared climate-news corpus."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from .analysis import ActorLexicon, load_config, run_analysis, save_results

logger = logging.getLogger(__name__)


def build_parser():
    """Create the argument parser for the actors command.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(
        description="Actor mentions in climate-news coverage"
    )
    parser.add_argument("--config", type=Path, default=Path("config/actors.yaml"))
    parser.add_argument("--input", type=Path, help="Override configured Parquet path")
    parser.add_argument("--output", type=Path, help="Override configured output path")
    parser.add_argument(
        "--no-plots", action="store_true", help="Only export CSV tables"
    )
    return parser


def run_actors(args):
    """Count actor mentions, summarize them over time and save tables and figures.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        dict: Result tables produced by the analysis.
    """
    config = load_config(args.config)
    input_path = args.input if args.input is not None else Path(config["input"])
    output_dir = args.output if args.output is not None else Path(config["output"])
    logger.info("Loading articles from %s", input_path)
    articles = pd.read_parquet(input_path)
    lexicon = ActorLexicon(config["categories"])
    logger.info(
        "Counting %s actor categories in %s articles",
        len(lexicon.categories),
        len(articles),
    )
    results = run_analysis(articles, lexicon, config["eras"])
    save_results(results, output_dir)
    if not args.no_plots:
        import matplotlib

        matplotlib.use("Agg")
        from .visualization import generate_visualizations

        min_articles = config.get("min_year_articles", 50)
        generate_visualizations(results, output_dir / "figures", min_articles)
    table = results["actors_by_era"].pivot(
        index="category", columns="era", values="pct_articles"
    )
    logger.info(
        "Share of articles mentioning each actor type by era:\n%s", table.round(1)
    )
    logger.info("Saved actor results to %s", output_dir)
    return results


def main(argv=None):
    """Parse arguments and run the actor analysis, exiting cleanly on failure.

    Args:
        argv (list[str] | None): Arguments to parse; defaults to sys.argv.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_actors(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Actors error: {exc}\n")


if __name__ == "__main__":
    main()
