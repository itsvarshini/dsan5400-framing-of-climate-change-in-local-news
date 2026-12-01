"""Sentiment analysis of cleaned article text (ClimateBERT and VADER)."""

# ------------------------ Imports ------------------------
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

# transformers / torch / vaderSentiment are imported inside the classes below,
# so importing this module (and running `--help`) stays fast.

# ----------------- Configuration Defaults -----------------
DEFAULT_SENTIMENT_MODEL_NAME = "climatebert/distilroberta-base-climate-sentiment"
TEXT_COL = "text_clean_light"
DEFAULT_CLEANED_PATH = Path("data/cleaned/climate_articles_full_cleaned_2.parquet")
SENTIMENT_LABEL_COL = "climate_sentiment_label"
SENTIMENT_SCORE_COL = "climate_sentiment_score"
VADER_KEYS = ("neg", "neu", "pos", "compound")

logger = logging.getLogger(__name__)


# ------------------ Reading / Writing ------------------
def read_cleaned_text(file_path: Path = DEFAULT_CLEANED_PATH) -> pa.Table:
    """Read cleaned data into a PyArrow table.

    Args:
        file_path (Path): File path of cleaned dataset

    Returns:
        PyArrow table
    """

    return pq.read_table(source = file_path)


def write_results(dataset: pa.Table, output_path: Path) -> Path:
    """Write the scored dataset to Parquet, creating parent folders if needed."""

    output_path.parent.mkdir(parents = True, exist_ok = True)
    pq.write_table(dataset, output_path)

    return output_path


def resolve_device(device: str = "auto") -> str:
    """Pick the device for the HuggingFace pipeline.

    Args:
        device: "auto", or an explicit device: "cuda", "mps" (Apple Silicon), or "cpu"
    """
    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


### SECTION 1: Climate sentiment via the ClimateBERT sentiment model
class ClimateSentimentBERT:
    """Label every article as climate "risk", "neutral", or "opportunity" with ClimateBERT.

    Attributes:
        pipe: HuggingFace TextClassification Pipeline
        batch_size: Number of individual texts per forward pass
    """

    def __init__(self, model_name: str = DEFAULT_SENTIMENT_MODEL_NAME, device: str = "auto", batch_size: int = 32):
        """Load the model once and reuse it in every climate_sentiment_bert() call."""
        from transformers import pipeline

        self.batch_size = batch_size
        self.pipe = pipeline(
            "text-classification",
            model = model_name,
            device = resolve_device(device),
            truncation = True,
            max_length = 512,
        )

    def climate_sentiment_bert(self, dataset: pa.Table, input_col: str = TEXT_COL) -> pa.Table:
        """Run the ClimateBERT sentiment model on each article.

        Only the first 512 tokens of each article are scored. The score is the model's
        confidence in its predicted label. Null/empty texts get a null label and score.

        Args:
            dataset (pa.Table): Table of cleaned dataset
            input_col (str): Column of cleaned text to pass through the model

        Returns:
            Input table with sentiment label and score columns appended
        """

        texts = dataset[input_col].to_pylist()

        labels = [None] * len(texts)
        scores = [None] * len(texts)

        todo = [i for i, t in enumerate(texts) if t and t.strip()]
        results = self.pipe((texts[i] for i in todo), batch_size = self.batch_size)

        for i, out in zip(todo, tqdm(results, total = len(todo))):
            labels[i] = out["label"]
            scores[i] = out["score"]

        return (dataset
                .append_column(SENTIMENT_LABEL_COL, pa.array(labels, type = pa.string()))
                .append_column(SENTIMENT_SCORE_COL, pa.array(scores, type = pa.float64())))


### SECTION 2: Sentiment via VADER
class ClimateSentimentVADER:
    """Score every article with the VADER lexicon-based sentiment analyzer.

    Attributes:
        analyzer: VADER SentimentIntensityAnalyzer
    """

    def __init__(self):
        """Load the analyzer once and reuse it in every climate_sentiment_vader() call."""

        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.analyzer = SentimentIntensityAnalyzer()

    def climate_sentiment_vader(self, dataset: pa.Table, input_col: str = TEXT_COL) -> pa.Table:
        """Run VADER on each article.

        Args:
            dataset (pa.Table): Table of cleaned dataset
            input_col (str): Column of cleaned text to score

        Returns:
            Input table with vader_neg, vader_neu, vader_pos, and vader_compound columns appended.
            Null/empty texts get null scores.
        """

        texts = dataset[input_col].to_pylist()
        scores = {key: [None] * len(texts) for key in VADER_KEYS}

        for i, text in enumerate(tqdm(texts)):
            if not (text and text.strip()):
                continue

            result = self.analyzer.polarity_scores(text)  # result is a dict wil keys (neg, neu, pos, compound)

            for key in VADER_KEYS:
                scores[key][i] = result[key]

        for key in VADER_KEYS:
            dataset = dataset.append_column(f"vader_{key}", pa.array(scores[key], type = pa.float64()))
            
        return dataset