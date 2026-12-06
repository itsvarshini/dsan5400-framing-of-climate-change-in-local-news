"""Visualization of sentiment score analysis."""

# ------------------------ Imports ------------------------
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from .analysis import SENTIMENT_LABEL_COL, SENTIMENT_SCORE_COL, VADER_KEYS

# ----------------- Configuration Defaults -----------------
SENTIMENT_MODELS = ("ClimateBERT", "VADER")
BERT_LABELS = ["risk", "neutral", "opportunity"]
BERT_COLORS = {"risk": "#C1432E", "neutral": "#7A7568", "opportunity": "#2E8B57"}
VADER_COLORS = {"neg": "#C1432E", "neu": "#7A7568", "pos": "#2E8B57", "compound": "#1F4E79"}
STATE_COL = "state"
PUB_DATE_COL = "publication_date"

logger = logging.getLogger(__name__)


# ---------------- Helpers -----------------
def _check_model(model_name: str) -> None:
    """Check which model is being used."""

    if model_name not in SENTIMENT_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Options: {', '.join(SENTIMENT_MODELS)}")


def _add_period(dataset: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Add a "period" column (start of each month / quarter / year); drop rows with no valid date."""

    dates = pd.to_datetime(dataset[PUB_DATE_COL], errors = "coerce").dt.tz_localize(None)
    out = dataset.assign(period = dates.dt.to_period(freq).dt.to_timestamp())

    return out.dropna(subset = ["period"])


def _full_range(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Every period start from the first to the last period, so empty periods show up."""

    return pd.period_range(index.min(), index.max(), freq = freq).to_timestamp()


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


def save_plotly(fig, output_dir: Path, stem: str, fmt: str = "html") -> Path:
    """Save a plotly figure as an interactive HTML file (default) or a PNG image.

    PNG export needs the `kaleido` package and a Chrome install (run `plotly_get_chrome`).
    """

    path = Path(output_dir) / f"{stem}.{fmt}"
    path.parent.mkdir(parents = True, exist_ok = True)

    if fmt == "html":
        fig.write_html(path)
    elif fmt == "png":
        try:
            fig.write_image(path, width = 1000, height = 600, scale = 2)
        except (ValueError, RuntimeError, ImportError) as err:
            raise RuntimeError(
                "PNG export of plotly maps needs kaleido and Chrome. "
                "Run: pip install kaleido && plotly_get_chrome  (or use --map-format html)"
            ) from err
    else:
        raise ValueError(f"Unsupported format '{fmt}'. Use 'html' or 'png'.")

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
            data = dataset,
            x = SENTIMENT_SCORE_COL,
            hue = SENTIMENT_LABEL_COL,
            hue_order = BERT_LABELS,
            palette = BERT_COLORS,
            multiple = "dodge",
            bins = np.linspace(0, 1, 11),
            ax = ax,
        )

        ax.set(xlabel = "Model confidence in predicted label", ylabel = "Count of articles", title = "ClimateBERT: confidence by sentiment label")

    else:
        fig, axes = plt.subplots(2, 2, figsize = (10, 8))

        for ax, key in zip(axes.flat, VADER_KEYS):
            sns.histplot(
                data = dataset,
                x = f"vader_{key}",
                bins = 30,
                ax = ax,
                color = VADER_COLORS[key]
            )

            ax.set(xlabel = f"VADER {key}", ylabel = "Count of articles")

        fig.suptitle("VADER score distributions")

    return fig


def plot_sentiment_map(dataset: pd.DataFrame, model_name: str = "ClimateBERT") -> dict:
    """Map sentiment by US state.

    Args:
        dataset (pd.DataFrame): Scored dataset with a "state" column of two-letter postal codes
        model_name (str): "ClimateBERT" (one map per label, bubble size = article count) or "VADER" (one map, color = mean compound score)

    Returns:
        Dict of plotly figures keyed by label ("risk", ...) or "compound". Save with save_plotly().
    """

    # Check model being used
    _check_model(model_name)

    # Check for location col
    if STATE_COL not in dataset.columns:
        raise ValueError(f"Column '{STATE_COL}' not found. Did the clean step unpack 'location'?")

    # Keep only rows whose state is a two-letter abbreviation (e.g. "OH"), which the map requires
    states = dataset[STATE_COL].astype("string").str.strip()
    valid = states.str.fullmatch(r"[A-Z]{2}").fillna(False).astype(bool)

    if not valid.any():
        raise ValueError(
            f"Column '{STATE_COL}' has no two-letter state abbreviations (e.g. 'OH'). "
            f"Found values like: {states.dropna().unique()[:5].tolist()}"
        )
    if not valid.all():
        logger.warning("Dropping %s rows whose '%s' is not a two-letter abbreviation", f"{(~valid).sum():,}", STATE_COL)

    dataset = dataset.assign(**{STATE_COL: states})[valid]

    # Plot
    figs = {}

    if model_name == "ClimateBERT":
        counts = dataset.groupby([STATE_COL, SENTIMENT_LABEL_COL]).size().reset_index(name = "count")

        for label in BERT_LABELS:
            subset = counts[counts[SENTIMENT_LABEL_COL] == label]

            fig = px.scatter_geo(
                subset, locations = STATE_COL,
                locationmode = "USA-states",
                size = "count",
                color = SENTIMENT_LABEL_COL,
                scope = "usa",
                color_discrete_sequence = [BERT_COLORS[label]],
                hover_name = STATE_COL, size_max = 30,
                text = "count",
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


def plot_trended_viz(dataset: pd.DataFrame, model_name : str = "ClimateBERT", interval: str = "Y", normalize: bool = True) -> plt.Figure:
    """Trended line charts of sentiment by publication date.

    ClimateBERT: three stacked line charts (risk, neutral, opportunity), each showing the
    count of articles per period.
    VADER: one line chart with four lines: mean neg, neu, pos, and compound score per period.

    Args:
        dataset (pd.DataFrame): Scored dataset with a "publication_date" column
        model_name (str): "ClimateBERT" or "VADER"
        interval (str): Publication date grouping: "M" (month), "Q" (quarter), or "Y" (year)
        normalize (bool): For ClimateBERT use only. Allows plotting of each label as a percent of that period's articles.

    Returns:
        Matplotlib figure.
    """

    # Check model being used
    _check_model(model_name)

    # Check for publication date col
    if PUB_DATE_COL not in dataset.columns:
        raise ValueError(f"Column '{PUB_DATE_COL}' not found. Cannot produce trended analytical visualization.")

    # Group dataset by chosen time interval
    df = _add_period(dataset, interval)

    # Check if full publication date col is empty
    if df.empty:
        raise ValueError("No articles with a valid publication date.")

    # Plot
    if model_name == "ClimateBERT":
        counts = (pd.crosstab(df["period"], df[SENTIMENT_LABEL_COL]).reindex(columns = BERT_LABELS, fill_value = 0))
        counts = counts.reindex(_full_range(counts.index, interval), fill_value = 0)  # empty periods count as 0
 
        if normalize:
            values = counts.div(counts.sum(axis = 1).replace(0, np.nan), axis = 0) * 100
        else:
            values = counts
 
        fig, axes = plt.subplots(len(BERT_LABELS), 1, figsize = (10, 8), sharex = True, sharey = True)
 
        for ax, label in zip(axes, BERT_LABELS):
            ax.plot(values.index, values[label], marker = "o", color = BERT_COLORS[label])
            ax.set(ylabel = "Percent of articles" if normalize else "Count of articles", title = f"ClimateBERT: {label}")
 
        axes[-1].set_xlabel("Publication date")
 
    else:
        means = df.groupby("period")[[f"vader_{key}" for key in VADER_KEYS]].mean()
        means = means.reindex(_full_range(means.index, interval))  # periods with no articles show as gaps
 
        fig, ax = plt.subplots(figsize = (10, 6))
 
        for key in VADER_KEYS:
            ax.plot(means.index, means[f"vader_{key}"], marker = "o", color = VADER_COLORS[key], label = key)
 
        ax.axhline(0, color = "gray", linewidth = 0.8)
        ax.set(xlabel = "Publication date", ylabel = "Mean VADER score", title = "Mean VADER scores over time")
        ax.legend(title = "VADER score")
 
    return fig
 