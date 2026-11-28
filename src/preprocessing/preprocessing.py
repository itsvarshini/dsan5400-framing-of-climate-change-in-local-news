"""Cleaning and preprocessing of extracted data, preparing for topic modeling and sentiment analysis."""

# -------------------- Imports --------------------
import logging
from collections.abc import Sequence
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
# from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
# from transformers.pipelines.pt_utils import KeyDataset
# from datasets import Dataset
from tqdm.auto import tqdm

# import ast
# import string
# import re
# from collections.abc import Sequence
# from bs4 import BeautifulSoup, Comment
# from nltk.corpus import stopwords 
# from collections import Counter
# import pandas as pd


# ----------------- Configuration Defaults -----------------
COLUMNS = ("id", "publication_date", "year", "era", "outlet", "source", "title", "text", "location", "keyword_mentions")
DEFAULT_MODEL = "climatebert/distilroberta-base-climate-detector"
DEFAULT_INPUT_FILE_PATH = "data/processed/climate_articles_full.parquet"
DEFAULT_INPUT_TEXT_COL = "text"
LABEL_COL = "climate_detector_label"
PROB_COL = "climate_detector_prob"

logger = logging.getLogger(__name__)


# ----------- Data Reading and Filtering Functions -----------
def read_extracted_text(file_path: str, columns: Sequence[str] | None = None) -> pa.Table:
    """Read extracted data to PyArrow Parquet table. 

    Args:
        file_path (str): File path of extracted dataset
        columns (Sequence[str] | None): Selected columns to load. Defaults to COLUMNS.

    Returns:
        PyArrow Parquet table with requested columns
    """

    return pq.read_table(source = file_path, columns = list(columns or COLUMNS))


def quick_metrics(dataset: pa.Table) -> dict:
    """Log and return quick metrics from climate-detected dataset

    Args:
        dataset (PyArrow Parquet Table): Table of extracted dataset with climate-detector label and score
    Returns:
        Input PyArrow Parquet Table
    """

    total_row_count = dataset.num_rows
    yes_row_count = dataset.filter(pc.equal(dataset[LABEL_COL], "yes")).num_rows

    if total_row_count:
        percent_yes_row_count = yes_row_count/total_row_count * 100
    else: 
        0.0

    mean_climate_probs = pc.mean(dataset[PROB_COL]).as_py()
    climate_label_counts = {lab["values"]: lab["counts"] for lab in pc.value_counts(dataset[LABEL_COL]).to_pylist()}

    logger.info("Count of total rows in dataset: %s", f"{total_row_count:,}")
    logger.info("Count of rows that have passed the climate detector: %s", f"{yes_row_count:,}")
    logger.info("Percentage of rows that have passed the climate detector: %s", f"{percent_yes_row_count:.2f}%")
    logger.info("Mean score: %s", mean_climate_probs)
    logger.info("Count of articles in each label: %s", climate_label_counts)

    return {"total_row_count": total_row_count,
            "yes_row_count": yes_row_count,
            "percent_yes_row_count": percent_yes_row_count,
            "mean_climate_probs": mean_climate_probs,
            "climate_label_counts": climate_label_counts}

def filter_datasets(dataset: pa.Table, threshold: float = 0.5) -> pa.Table:
    """Filter dataset to only the articles that contain material relevant to climate change topics, based on the climateBERT detector model score.
            
    Args:
        dataset (PyArrow Parquet Table): Table of extracted dataset with climate-detector label and score
        
    Returns:
        Filtered PyArrow Parquet Table
    """
    
    return dataset.filter(pc.greater_equal(dataset[PROB_COL], threshold))


# ----------------- Climate Detection -----------------
def resolve_device(device: str = "auto") -> str:
    """Set "device" argument in HuggingFace Transformers Pipeline
    
    Args:
        device: Device for the pipeline (0 for NVIDIA GPU, "mps" for Apple Silicon, -1 for CPU)
    """

    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClimateDetector:
    """Classify each article in extracted text data as climate-related or not, based on ClimateBERT-Detector model.
    
    Attributes:
        pipe: HuggingFace TextClassification Pipeline
        batch_size: Number of individual texts per forward pass
     """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "auto", batch_size: int = 32):
        """Load the model once and reuse in every climate_detector() call."""
        from transformers import pipeline

        self.batch_size = batch_size
        self.pipe = pipeline(
            "text-classification", 
            model = model_name,
            device = resolve_device(device),
            truncation = True,
            max_length = 512
        )
    
    def climate_detector(self, dataset: pa.Table, detection_input_col: str = DEFAULT_INPUT_TEXT_COL) -> pa.Table:
        """Detect if each extracted article is relevant to climate change topics.

        Args:
            dataset (PyArrow Parquet Table): Table of extracted dataset 
            detection_input_col (str): Column of text from dataset to pass through climate detection model

        Returns:
            Input PyArrow Parquet table with columns for label and probability columns appended
        """

        # Isolating the text column as a Python list
        texts = dataset[detection_input_col].to_pylist()

        # Getting label and confidence score 
        # The score is the model's confidence in predicted label, NOT probability of label == "yes"
        # Setting default values so as to not have empty values that are never sent to the model
        labels = ["no"] * len(texts)
        probs = [0.0] * len(texts)

        todo = [i for i, t in enumerate(texts) if t and t.strip()]
        results = self.pipe((texts[i] for i in todo), batch_size=self.batch_size)
 
        for i, out in zip(todo, tqdm(results, total=len(todo))):
            labels[i] = out["label"]
            probs[i] = out["score"] if out["label"] == "yes" else 1.0 - out["score"]
 
        return dataset.append_column(LABEL_COL, pa.array(labels)).append_column(PROB_COL, pa.array(probs))


# # ----------------- Text Cleaning -----------------
#     # # Unpack "location" column
#     def unpack_location(dataset: , ):
#         """
        
#         Args:
#             dataset: 

#         Returns:

#         """
#         df = to_pandas(dataset)
#         loc = pd.json_normalize(df["location"].map(ast.literal_eval))


#     # # Clean "text" column
#     # def clean_text():
#     #     """
        
#     #     Args:
        
#     #     Returns:

#     #     """




# def write_output():
#     """Write dataset to output path on disk.

#     Args:

#     Returns:
#     """



# # ----------------- Argument Parser Setup -----------------
# def build_parser() -> argparse.ArgumentParser:
#     """Build reusable Parser with CLI entrypoints"""

#     parser = argparse.ArgumentParser(prog = 'Text Cleaning & Preprocessing', description = 'Prepare extracted data, via data cleaning and text preprocessing, for topic modeling and sentiment analysis')
#     parser.add_argument('--input', type = str, default = DEFAULT_INPUT_FILE_PATH, help = 'Input file path for extracted data')
#     parser.add_argument('--detection_model_name', type = str, default = DEFAULT_MODEL, help = 'HuggingFace model to use for detecting relevancy of given text to climate change topics')
#     parser.add_argument('--detection_input_col', type = str, default = DEFAULT_INPUT_TEXT_COL, help = 'Column from initial dataset with text data to use for climate detection model')
#     parser.add_argument("--batch-size", type = int, default = 32)
#     parser.add_argument('--output', default = 'data/cleaned/climate_articles_full_cleaned.parquet', help = 'Output file path for cleaned and preprocessed data')



# # ---------------- Main Execution Function ----------------
# def main() -> None:
#     args = build_parser().parse_args()
#     logging.basicConfig(level = logging.INFO)
#     logging.info("Starting text cleaning and preprocessing...")

#     table = read_extracted_text(args.input())
#     detected = climate_detector(table, args.detection_model_name, args.detection_input_col, args.batch_size)

#     # Write as Parquet file
#     pq.write_table(detected, args.output)

#     logging.info(f"Successfully wrote {detected.num_rows} to {args.output}")


# if __name__ == "__main__":
#     main()