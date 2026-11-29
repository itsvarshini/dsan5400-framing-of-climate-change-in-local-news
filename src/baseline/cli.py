"""Command-line interface for the keyword frequency baseline."""
import argparse
import logging
from pathlib import Path

from .analysis import DEFAULT_INPUT, load_articles, load_keyword_groups, run_analysis, save_results

logger = logging.getLogger(__name__)


def build_parser():
    parser = argparse.ArgumentParser(description="Analyze climate-news keyword frequencies")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Shared climate-relevant Parquet dataset")
    parser.add_argument("--config", type=Path, default=Path("config/baseline.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--category", default="terminology", help="Category for keyword plots")
    parser.add_argument("--relevance-threshold", type=float, default=None,
                        help="Optional explicit climate probability filter")
    parser.add_argument("--no-plots", action="store_true", help="Only export CSV tables")
    return parser


def run_baseline(args):
    #load settings and check them before processing the articles
    groups = load_keyword_groups(args.config)
    if not args.no_plots and args.category not in groups:
        raise ValueError(f"Unknown plot category: {args.category}")
    if args.relevance_threshold is not None and not 0 <= args.relevance_threshold <= 1:
        raise ValueError("Relevance threshold must be between 0 and 1")
    articles = load_articles(args.input, args.relevance_threshold)
    #avoid silently analyzing an unfiltered ClimateBERT output
    if args.relevance_threshold is None and "climate_detector_prob" in articles:
        scores = articles["climate_detector_prob"]
        if scores.isna().any() or (scores < 0.5).any():
            raise ValueError("Input may contain irrelevant articles. Use the shared filtered dataset "
                             "or explicitly provide the agreed --relevance-threshold.")
    logger.info("Analyzing %s articles from %s", len(articles), args.input)
    results = run_analysis(articles, groups)
    save_results(results, args.output)
    if not args.no_plots:
        #use a noninteractive backend for terminal execution
        import matplotlib
        matplotlib.use("Agg")
        from .visualization import generate_visualizations
        generate_visualizations(results, args.output / "figures", args.category)
    logger.info("Saved baseline results to %s", args.output)
    return results


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_baseline(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Baseline error: {exc}\n")


if __name__ == "__main__":
    main()
