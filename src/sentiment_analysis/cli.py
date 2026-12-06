"""Command-line interface for the climate sentiment analysis."""

# ------------------------ Imports ------------------------
import argparse
import logging
from pathlib import Path
import gdown
import re

from sentiment_analysis.analysis import (
    SENTIMENT_LABEL_COL,
    SENTIMENT_SCORE_COL,
    TEXT_COL,
    VADER_KEYS,
    ClimateSentimentBERT,
    ClimateSentimentVADER,
    read_cleaned_text,
    write_results,
)
from sentiment_analysis.cleaning import clean_dataframe, to_dataframe, write_output

# ---------------- Configuration Defaults ------------------
logger = logging.getLogger(__name__)
DEFAULT_INPUT_PATH = Path("data/cleaned/climate_articles_full_cleaned.parquet")
GDRIVE_URL_PATTERN = re.compile(r"^https?://(drive|docs)\.google\.com/\S+$")
GDRIVE_ID_PATTERN = re.compile(r"/d/([A-Za-z0-9_-]+)|[?&]id=([A-Za-z0-9_-]+)")
DEFAULT_GDRIVE_URL = "https://drive.google.com/file/d/1oYIHXJxaV4Mz8g8Rr4H7eQkneavO5lWd/view"
DEFAULT_CLEANED_PATH = Path("data/cleaned/climate_articles_full_cleaned_2.parquet")
DEFAULT_ANALYSIS_OUTPUT_PATH = Path("data/analyzed/climate_articles_sentiment_analysis.parquet")
DEFAULT_FIGURES_DIR = Path("data/results/figures")
REQUIRED_COLS = {"ClimateBERT": [SENTIMENT_LABEL_COL, SENTIMENT_SCORE_COL], "VADER": [f"vader_{key}" for key in VADER_KEYS]}
MODEL_CHOICES = {"bert": ["ClimateBERT"], "vader": ["VADER"], "both": ["ClimateBERT", "VADER"]}


# ----------------- Subcommand Functions ------------------
def fetch_from_gdrive(url: str, output: Path) -> Path:
    if not GDRIVE_URL_PATTERN.match(url):
        raise ValueError(f"Not a valid Google Drive URL: {url}")

    match = GDRIVE_ID_PATTERN.search(url)
    if not match:
        raise ValueError(f"Could not find a file ID in: {url}")
    file_id = match.group(1) or match.group(2)

    output.parent.mkdir(parents = True, exist_ok = True)
    result = gdown.download(f"https://drive.google.com/uc?id={file_id}", str(output), quiet = False)

    if result is None or not output.exists():
        raise RuntimeError("Download failed. Check that the file is shared as 'Anyone with the link'.")

    return output


def ensure_input(path: Path, gdrive_url: str | None, hint: str) -> None:
    """Use the local file if present; otherwise try Google Drive; otherwise exit."""
    if path.exists():
        return

    if gdrive_url:
        logger.info("%s not found locally, downloading from Google Drive...", path)
        try:
            fetch_from_gdrive(gdrive_url, path)
        except (ValueError, RuntimeError) as err:
            raise SystemExit(str(err))
        return

    raise SystemExit(f"Input file not found: {path}\n{hint}")


def download_from_gdrive(args: argparse.Namespace) -> None:
    """Standalone subcommand: download preprocessed data from a public Google Drive file."""
    try:
        path = fetch_from_gdrive(args.url, args.output)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(str(err))

    logger.info("Wrote %s", path)


def run_text_cleaning(args: argparse.Namespace) -> None:
    """Load the climate-detected dataset and clean its article body text column.

    Args:
        args: CLI arguments via ArgumentParser
    """

    ensure_input(args.input, args.gdrive_url, "Run extraction and the preprocessing (climate detection) step first, or pass --gdrive-url.")

    df = to_dataframe(args.input)

    if args.text_col not in df.columns:
        raise SystemExit(f"Column '{args.text_col}' not in {args.input}. Available columns: {list(df.columns)}")

    logger.info("Cleaning %s rows from %s", f"{len(df):,}", args.input)

    df = clean_dataframe(df, args.text_col, aggr = args.aggr)

    write_output(df, args.output)

    logger.info("Wrote %s rows to %s", f"{len(df):,}", args.output)


def run_sentiment_analysis(args: argparse.Namespace) -> None:
    """Score the cleaned articles with ClimateBERT and/or VADER and write the results.

    Args:
        args: CLI arguments via ArgumentParser
    """

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}\nRun the clean step first.")

    table = read_cleaned_text(args.input)

    if args.text_col not in table.column_names:
        raise SystemExit(f"Column '{args.text_col}' not in {args.input}. Available columns: {table.column_names}")

    logger.info("Conducting sentiment analysis on %s rows...", f"{table.num_rows:,}")

    if args.model in ("bert", "both"):
        bert = ClimateSentimentBERT(device = args.device, batch_size = args.batch_size)
        table = bert.climate_sentiment_bert(table, args.text_col)

    if args.model in ("vader", "both"):
        vader = ClimateSentimentVADER()
        table = vader.climate_sentiment_vader(table, args.text_col)

    write_results(table, args.output)

    logger.info("Wrote %s rows to %s", f"{table.num_rows:,}", args.output)


def run_visualization(args: argparse.Namespace) -> None:
    """Make plots from the analyzed dataset.

    Args:
        args: CLI arguments via ArgumentParser
    """

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}\nRun the analysis step first.")

    # Importing matplotlib here as it's a heavy import. "Agg" draws to files without needing a display.
    import matplotlib
    matplotlib.use("Agg")

    from sentiment_analysis.viz import (
        PUB_DATE_COL, plot_score_distribution, plot_sentiment_map, plot_trended_viz, save_figure, save_plotly,
    )

    df = to_dataframe(args.input)
    made = 0

    for model_name in MODEL_CHOICES[args.model]:
        missing = [c for c in REQUIRED_COLS[model_name] if c not in df.columns]
        if missing:
            logger.warning("Skipping %s: columns %s not found in %s", model_name, missing, args.input)
            continue

        stem = model_name.lower()
        fig = plot_score_distribution(df, model_name)
        logger.info("Wrote %s", save_figure(fig, args.output_dir, f"{stem}_score_distribution.png"))
        made += 1

        if PUB_DATE_COL in df.columns:
            fig = plot_trended_viz(df, model_name, args.date_freq)
            logger.info("Wrote %s", save_figure(fig, args.output_dir, f"{stem}_trend_by_{args.date_freq.lower()}.png"))
        else:
            logger.warning("Skipping %s trend over time: '%s' column not found", model_name, PUB_DATE_COL)

        if args.maps:
            for key, map_fig in plot_sentiment_map(df, model_name).items():
                logger.info("Wrote %s", save_plotly(map_fig, args.output_dir, f"{stem}_map_{key}", args.map_format))

    if made == 0:
        raise SystemExit("No figures made. Run the analysis step with the matching --model first.")


# ----------------- Argument Parser Setup -----------------
def build_parser() -> argparse.ArgumentParser:
    """Build reusable Parser with CLI entrypoints"""

    parser = argparse.ArgumentParser(prog = "sentiment-analysis", description = "Clean extracted data and conduct sentiment analysis.")
    sub = parser.add_subparsers(dest = "command", required = True)

    # Download
    dl = sub.add_parser("download", help = "Download preprocessed data from Google Drive")
    dl.add_argument("--url", default = DEFAULT_GDRIVE_URL, help = "Public Google Drive share link")
    dl.add_argument("--output", type = Path, default = DEFAULT_INPUT_PATH, help = "Where to save the file")
    dl.set_defaults(func = download_from_gdrive)

    # Cleaning
    clean = sub.add_parser("clean", help = "Clean article text for sentiment analysis")
    clean.add_argument("--input", type = Path, default = DEFAULT_INPUT_PATH, help = "Input Parquet file")
    clean.add_argument("--gdrive-url", default = DEFAULT_GDRIVE_URL, help = "(Optional) Google Drive link to download --input from if it isn't found locally")
    clean.add_argument("--output", type = Path, default = DEFAULT_CLEANED_PATH, help = "Output Parquet file")
    clean.add_argument("--text-col", default = "text", help = "Column to clean")
    clean.add_argument("--aggr", action = "store_true", help = "(Optional) Also write aggressively cleaned text for visualization and modeling. Do NOT use it for sentiment analysis")
    clean.set_defaults(func = run_text_cleaning)

    # Sentiment Analysis
    analysis = sub.add_parser("analysis", help = "Analyze sentiment in article text")
    analysis.add_argument("--input", type = Path, default = DEFAULT_CLEANED_PATH, help = "Cleaned Parquet file")
    analysis.add_argument("--output", type = Path, default = DEFAULT_ANALYSIS_OUTPUT_PATH, help = "Output Parquet file")
    analysis.add_argument("--text-col", default = TEXT_COL, help = "Column to use for sentiment analysis")
    analysis.add_argument("--model", choices = ["bert", "vader", "both"], default = "both", help = "Which sentiment model(s) to run. Note: Can choose 'both' for multiple models.")
    analysis.add_argument("--batch-size", type = int, default = 32, help = "Texts per forward pass (ClimateBERT only)")
    analysis.add_argument("--device", default = "auto", help = "Options are: auto, cpu, cuda, mps (ClimateBERT only)")
    analysis.set_defaults(func = run_sentiment_analysis)

    # Visualization
    viz = sub.add_parser("viz", help = "Plot sentiment score distributions, trends over time, and maps")
    viz.add_argument("--input", type = Path, default = DEFAULT_ANALYSIS_OUTPUT_PATH, help = "Analyzed Parquet file")
    viz.add_argument("--output-dir", type = Path, default = DEFAULT_FIGURES_DIR, help = "Folder to write figures to")
    viz.add_argument("--model", choices = list(MODEL_CHOICES), default = "both", help = "Which model's scores to plot")
    viz.add_argument("--maps", action = "store_true", help = "Also write state maps (needs a 'state' column of two-letter codes)")
    viz.add_argument("--map-format", choices = ["html", "png"], default = "html", help = "Map file type: html (interactive, opens in a browser) or png (needs kaleido + Chrome)")
    viz.add_argument("--date-freq", choices = ["M", "Q", "Y"], default = "Y", help = "Choose a time interval for the trend over time plots: month, quarter, or year")
    viz.set_defaults(func = run_visualization)

    return parser


# ---------------- Main Execution Function ----------------
def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level = logging.INFO, format = "%(levelname)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()