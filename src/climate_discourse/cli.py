"""Command-line interface for the climate discourse project."""

import argparse
import logging
import sys
from pathlib import Path

from climate_discourse.config import ExtractionConfig
from climate_discourse.download import fetch_processed
from climate_discourse.extraction import (
    ClimateArticleExtractor,
    balance_eras,
    save_outputs,
    summarize_eras,
)

logger = logging.getLogger(__name__)


def setup_logging(level: str, log_file: Path) -> None:
    """Send log messages to the console and to a log file.

    Args:
        level (str): Logging level name such as "INFO" or "DEBUG".
        log_file (Path): File that receives a copy of every log message.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with its subcommands.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", default="config/extraction.yaml")
    shared.add_argument("--log-level", default="INFO")
    parser = argparse.ArgumentParser(
        prog="climate-discourse",
        description="Study how climate change language in US local news has changed.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser(
        "extract",
        parents=[shared],
        help="Filter the 3DLNews2 archive down to climate change articles.",
    )
    extract.add_argument("--states", nargs="+", help="Only read these state codes.")
    subparsers.add_parser(
        "fetch",
        parents=[shared],
        help="Download the processed climate dataset from Google Drive.",
    )
    return parser


def run_extract(config: ExtractionConfig) -> None:
    """Run the extraction pipeline and save its outputs.

    Args:
        config (ExtractionConfig): Settings controlling the extraction.
    """
    extractor = ClimateArticleExtractor(config)
    full = extractor.run()
    balanced = balance_eras(full, config.era_cap, config.seed)
    era_names = [era.name for era in config.eras]
    summary = summarize_eras(full, balanced, era_names)
    paths = save_outputs(full, balanced, summary, extractor.counts, config.output_dir)
    logger.info("Articles per era:\n%s", summary.to_string(index=False))
    for label, path in paths.items():
        logger.info("Saved %s to %s", label, path)


def run_fetch(config: ExtractionConfig) -> None:
    """Download the processed dataset instead of rebuilding it.

    Args:
        config (ExtractionConfig): Settings containing the Drive file id.
    """
    path = fetch_processed(config)
    logger.info("Saved processed dataset to %s", path)


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and run the requested command.

    Args:
        argv (list[str] | None): Arguments to parse; defaults to sys.argv.

    Returns:
        int: Exit code, 0 on success and 1 on failure.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = ExtractionConfig.from_yaml(args.config)
    except FileNotFoundError:
        parser.error(f"Config file not found: {args.config}")
    if getattr(args, "states", None):
        config.states = args.states
    setup_logging(args.log_level, config.output_dir / "pipeline.log")
    commands = {"extract": run_extract, "fetch": run_fetch}
    try:
        commands[args.command](config)
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
