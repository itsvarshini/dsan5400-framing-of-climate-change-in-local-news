"""Prepare article text and a training-only vocabulary for LDA."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

ERAS = ["early", "copenhagen", "paris", "emergency", "recent"]
VECTORIZERS = {"count": CountVectorizer, "tfidf": TfidfVectorizer}
PRINTABLE = "".join(chr(code) for code in range(33, 127))
ROT47 = str.maketrans(PRINTABLE, PRINTABLE[47:] + PRINTABLE[:47])
HTML_TAG = re.compile(r"<[^>]+>")
SCRAMBLED_MARKER = "kAm"


def unscramble_line(line):
    """Decode one ROT47-scrambled line and strip its HTML tags.

    Args:
        line (str): A line of text scrambled with ROT47.

    Returns:
        str: The readable line without HTML markup.
    """
    return HTML_TAG.sub(" ", line.translate(ROT47)).strip()


def decode_scrambled(text):
    """Recover paywalled paragraphs that a news platform hid with ROT47.

    Args:
        text (str): Article text that may contain scrambled lines.

    Returns:
        str: The text with every scrambled line decoded.
    """
    lines = text.split("\n")
    decoded = [unscramble_line(line) if SCRAMBLED_MARKER in line else line for line in lines]
    return "\n".join(decoded)

CLIMATE_LABELS = re.compile(
    r"\b(?:climate[\s\-‐‑–—]+(?:change|crisis|emergency)"
    r"|global[\s\-‐‑–—]+warming)\b", flags=re.IGNORECASE
)


def load_config(path="config/lda.yaml"):
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_articles(path):
    #use the same shared dataset as the baseline
    return pd.read_parquet(path)


def prepare_articles(articles, config):
    #validate rather than silently drop articles from the shared corpus
    required = ["id", "text", "year", "era"]
    missing = set(required) - set(articles.columns)
    if missing:
        raise ValueError(f"Missing article columns: {sorted(missing)}")
    if articles.empty or articles[required].isna().any().any():
        raise ValueError("Empty dataset or missing required article values")
    if articles["id"].duplicated().any():
        raise ValueError("Duplicate article IDs")
    if not articles["era"].isin(ERAS).all():
        raise ValueError("Unexpected era in shared dataset")
    if not articles["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Invalid article text")
    if "climate_detector_prob" in articles:
        scores = pd.to_numeric(articles["climate_detector_prob"], errors="coerce")
        if not scores.between(0.5, 1).all():
            raise ValueError("Use the shared climate-relevant dataset; invalid or low relevance scores")
    articles = articles.copy().reset_index(drop=True)
    #remove only the four phrases from the original notebook, for LDA only (why did this bug? fixed i think)
    articles["model_text"] = articles["text"].map(decode_scrambled)
    if config.get("remove_climate_labels", True):
        articles["model_text"] = articles["model_text"].str.replace(CLIMATE_LABELS, " ", regex=True)
    return articles


def vectorize_articles(articles, config):
    #stratify by era and learn vocabulary using training articles only
    train_idx, heldout_idx = train_test_split(
        np.arange(len(articles)), test_size=config["test_size"],
        stratify=articles["era"], random_state=config["random_state"]
    )
    if set(articles.iloc[train_idx]["era"]) != set(articles["era"]) or set(articles.iloc[heldout_idx]["era"]) != set(articles["era"]):
        raise ValueError("Each observed era must appear in both splits; adjust test size")
    settings = dict(config["vectorizer"])
    settings["ngram_range"] = tuple(settings["ngram_range"])
    kind = config.get("vectorizer_type", "count")
    if kind not in VECTORIZERS:
        raise ValueError(f"Unknown vectorizer_type: {kind}")
    vectorizer = VECTORIZERS[kind](
        lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        **settings
    )
    vectorizer.fit(articles.iloc[train_idx]["model_text"])
    X_all = vectorizer.transform(articles["model_text"])
    #keep empty-feature exclusions visible for later reporting
    has_features = X_all.getnnz(axis=1) > 0
    train_idx = train_idx[has_features[train_idx]]
    heldout_idx = heldout_idx[has_features[heldout_idx]]
    if not len(train_idx) or not len(heldout_idx):
        raise ValueError("No usable training or held-out articles after vectorization")
    return X_all, vectorizer, train_idx, heldout_idx, has_features
