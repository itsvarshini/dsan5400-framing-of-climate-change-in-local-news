"""Visualization of sentiment score analysis."""

# ------------------------ Imports ------------------------
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from jinja2 import Template

from .analysis import SENTIMENT_LABEL_COL, SENTIMENT_SCORE_COL, VADER_KEYS

# ----------------- Configuration Defaults -----------------
SENTIMENT_MODELS = ("ClimateBERT", "VADER")
BERT_LABELS = ["risk", "neutral", "opportunity"]
BERT_COLORS = {"risk": "#C1432E", "neutral": "#7A7568", "opportunity": "#2E8B57"}
STATE_COL = "state"

logger = logging.getLogger(__name__)


# ---------------- Helpers -----------------
def _check_model(model_name: str) -> None:
    """Check which model is being used."""

    if model_name not in SENTIMENT_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Options: {', '.join(SENTIMENT_MODELS)}")


def save_figure(fig, output_dir: Path, filename: str) -> Path:
    """Save a matplotlib figure as an image and close it."""

    path = Path(output_dir) / filename
    path.parent.mkdir(parents = True, exist_ok = True)

    try:
        fig.tight_layout()
        fig.savefig(path, dpi = 180, bbox_inches = "tight")
    finally:
        plt.close(fig)

    return path


def save_html(fig, output_dir: Path, filename: str) -> Path:
    """Save a plotly figure as an interactive HTML file."""

    path = Path(output_dir) / filename
    path.parent.mkdir(parents = True, exist_ok = True)
    fig.write_html(path)

    return path


# ---------------- Visualization Functions -----------------
def plot_score_distribution(dataset: pd.DataFrame, model_name: str = "ClimateBERT") -> plt.Figure:
    """Plot the distribution of sentiment scores for one model.

    Args:
        dataset (pd.DataFrame): Scored dataset
        model_name (str): "ClimateBERT" (confidence by predicted label) or "VADER" (four score histograms)

    Returns:
        Matplotlib figure.
    """

    # First, check which model is being used
    _check_model(model_name)

    # Plot
    if model_name == "ClimateBERT":
        fig, ax = plt.subplots(figsize = (8, 5))

        sns.histplot(
            data = dataset, x = SENTIMENT_SCORE_COL, hue = SENTIMENT_LABEL_COL,
            hue_order = BERT_LABELS, palette = BERT_COLORS,
            multiple = "dodge", bins = np.linspace(0, 1, 11), ax = ax,
        )

        ax.set(xlabel = "Model confidence in predicted label", ylabel = "Count of articles",
               title = "ClimateBERT: confidence by sentiment label")
    
    else:
        fig, axes = plt.subplots(2, 2, figsize = (10, 8))

        for ax, key in zip(axes.flat, VADER_KEYS):
            sns.histplot(
                data = dataset, x = f"vader_{key}", bins = 30, ax = ax
            )

            ax.set(xlabel = f"VADER {key}", ylabel = "Count of articles")

        fig.suptitle("VADER score distributions")

    return fig


def plot_sentiment_map(dataset: pd.DataFrame, model_name: str = "ClimateBERT") -> dict:
    """Map sentiment by US state.

    Args:
        dataset (pd.DataFrame): Scored dataset with a "state" column of two-letter postal codes
        model_name (str): "ClimateBERT" (one map per label, bubble size = article count) or
            "VADER" (one map, color = mean compound score)

    Returns:
        Dict of plotly figures keyed by label ("risk", ...) or "compound". Save with save_html(). Open the files in a browser to see static views of the maps.
    """

    # Check model being used
    _check_model(model_name)

    # Check for location col
    if STATE_COL not in dataset.columns:
        raise ValueError(f"Column '{STATE_COL}' not found. Did the clean step unpack 'location'?")

    # Plot
    figs = {}

    if model_name == "ClimateBERT":
        counts = dataset.groupby([STATE_COL, SENTIMENT_LABEL_COL]).size().reset_index(name = "count")

        for label in BERT_LABELS:
            subset = counts[counts[SENTIMENT_LABEL_COL] == label]

            fig = px.scatter_geo(
                subset, locations = STATE_COL, locationmode = "USA-states",
                size = "count", color = SENTIMENT_LABEL_COL, scope = "usa",
                color_discrete_sequence = [BERT_COLORS[label]],
                hover_name = STATE_COL, size_max = 30, text = "count",
                title = f"Sentiment by state: {label}",
            )
            fig.update_traces(mode = "markers+text", textfont = dict(color = "white"))

            figs[label] = fig

    else:
        by_state = (dataset.groupby(STATE_COL)
                    .agg(mean_compound = ("vader_compound", "mean"), count = ("vader_compound", "size"))
                    .reset_index())
        
        figs["compound"] = px.scatter_geo(
            by_state, locations = STATE_COL, locationmode = "USA-states",
            size = "count", color = "mean_compound", color_continuous_scale = "RdYlGn",
            range_color = (-1, 1), scope = "usa", hover_name = STATE_COL, size_max = 30,
            title = "Mean VADER compound score by state",
        )

    return figs