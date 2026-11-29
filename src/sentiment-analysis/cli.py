# reads config
# this is the entrypoint


# Imports
import argparse
import logging
from pathlib import Path

from sentiment_analysis.config import 

logger = logging.getLogger(__name__)

# loads processed data (if no data in data/processed/ then produce an error prompting user to run extraction first)

# runs the analysis

# writes to data/results/

def build_parser() -> argparse.ArgumentParser:
    """Build reusable Parser with CLI entrypoints"""

    parser = argparse.ArgumentParser(prog = 'Sentiment Analysis', description = 'Prepare extracted data, via data cleaning and text preprocessing, for topic modeling and sentiment analysis')
    parser.add_argument('--input', type = Path, help = "Input Parquet file")
    parser.add_argument('--output', type = Path, help = "Output Parquet file")
    parser.add_argument('--text-col', default = "text", help = "Column to clean")


def run_text_cleaning(args) -> None:
    """"""
    df = to_dataframe(input_path)
    logger.info("Loaded %d rows from %s", len(df), input_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="Input Parquet file")
    parser.add_argument("output", type=Path, help="Output Parquet file")
    parser.add_argument("--text-col", default="text", help="Column to clean")
    args = parser.parse_args()
 
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_text_cleaning(args.input, args.output, args.text_col)
 
 
if __name__ == "__main__":
    main()