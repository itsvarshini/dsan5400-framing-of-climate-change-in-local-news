"""Command-line interface for the preprocessing project."""

import argparse
import logging
from pathlib import Path
import pyarrow.parquet as pq

from preprocessing.preprocessing import (DEFAULT_INPUT_FILE_PATH, DEFAULT_INPUT_TEXT_COL, DEFAULT_MODEL, ClimateDetector, filter_datasets, quick_metrics, read_extracted_text)
# Light imports only here (heavy imports are within the ClimateDetector class)

logger = logging.getLogger(__name__)

# ----------------- Argument Parser Setup -----------------
def build_parser() -> argparse.ArgumentParser:
    """Build reusable Parser with CLI entrypoints"""

    parser = argparse.ArgumentParser(prog = 'Text Cleaning & Preprocessing', description = 'Prepare extracted data, via data cleaning and text preprocessing, for topic modeling and sentiment analysis')
    parser.add_argument('--input', type = str, default = DEFAULT_INPUT_FILE_PATH, help = 'Input file path for extracted data')
    parser.add_argument('--detection_model_name', type = str, default = DEFAULT_MODEL, help = 'HuggingFace model to use for detecting relevancy of given text to climate change topics')
    parser.add_argument('--detection_input_col', type = str, default = DEFAULT_INPUT_TEXT_COL, help = 'Column from initial dataset with text data to use for climate detection model')
    parser.add_argument("--batch-size", type = int, default = 32)
    parser.add_argument("--device", default = "auto", help = "Options are: auto, cpu, cuda, mps")
    parser.add_argument("--threshold", type = float, default = 0.5, help = "Threshold for climate probability score")
    parser.add_argument("--only-climate", action = "store_true", help = "Write only articles whose climate probability is >= --threshold")
    parser.add_argument('--output', default = 'data/cleaned/climate_articles_full_cleaned.parquet', help = 'Output file path for cleaned and preprocessed data')

    return parser


# ---------------- Main Execution Function ----------------
def run_preprocessor(args) -> None:

    logger.info("Starting text cleaning and preprocessing...")
    #logging.basicConfig(level = logging.INFO)
    
    table = read_extracted_text(args.input)
    detector = ClimateDetector(args.detection_model_name, device = args.device, batch_size = args.batch_size)
    detected_data = detector.climate_detector(table, args.detection_input_col)
    quick_metrics(detected_data)

    if args.only_climate:
        detected_data = filter_datasets(detected_data, args.threshold)
    
    Path(args.output).parent.mkdir(parents = True, exist_ok = True)
    pq.write_table(detected_data, args.output)
    logger.info("Successfully wrote %s to %s", detected_data.num_rows, args.output)


def main():
    logging.basicConfig(level = logging.INFO)
    args = build_parser().parse_args()
    run_preprocessor(args)


if __name__ == "__main__":
    main()
