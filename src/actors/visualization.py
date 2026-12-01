"""Visualize how often each type of actor appears over time."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ERA_LABELS = {
    "early": "1995–2008",
    "copenhagen": "2009–2014",
    "paris": "2015–2018",
    "emergency": "2019–2021",
    "recent": "2022–2024",
}


def _save(fig, output_dir, filename):
    """Save a figure as a PNG and close it.

    Args:
        fig (matplotlib.figure.Figure): The figure to save.
        output_dir (str | Path): Folder to save into.
        filename (str): Name of the image file.

    Returns:
        Path: Location of the saved image.
    """
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def _yearly_table(by_year, min_articles):
    """Pivot yearly shares and drop years with too few articles.

    Args:
        by_year (pd.DataFrame): Yearly output of summarize.
        min_articles (int): Minimum articles a year needs to be shown.

    Returns:
        pd.DataFrame: Years as rows and categories as columns.
    """
    table = by_year.pivot(index="year", columns="category", values="pct_articles")
    sizes = by_year.drop_duplicates("year").set_index("year")["n_articles"]
    keep = sizes[sizes >= min_articles].index
    return table.loc[table.index.isin(keep)].sort_index()


def plot_actor_heatmap(by_era, output_dir):
    """Draw a heatmap of the share of articles mentioning each actor type per era.

    Args:
        by_era (pd.DataFrame): Era output of summarize.
        output_dir (str | Path): Folder to save into.

    Returns:
        Path: Location of the saved image.
    """
    table = by_era.pivot(index="category", columns="era", values="pct_articles")
    eras = list(table.columns)
    sizes = by_era.drop_duplicates("era").set_index("era")["n_articles"]
    labels = [
        f"{ERA_LABELS.get(era, era)}\n(n={int(sizes.get(era, 0)):,})" for era in eras
    ]
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, max(4, len(table) * 0.55)))
    image = ax.imshow(
        np.ma.masked_invalid(values), cmap="Blues", aspect="auto", vmin=0, vmax=100
    )
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xticks(range(len(eras)), labels)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        text = f"{value:.1f}%" if np.isfinite(value) else "N/A"
        color = "white" if np.isfinite(value) and value > 55 else "black"
        ax.text(col, row, text, ha="center", va="center", color=color)
    ax.set_title("Share of articles mentioning each actor type, by era")
    fig.colorbar(image, ax=ax, label="Articles mentioning actor (%)")
    return _save(fig, output_dir, "actors_by_era_heatmap.png")


def plot_actor_trends(by_year, output_dir, min_articles=50):
    """Draw yearly trend lines for every actor type.

    Args:
        by_year (pd.DataFrame): Yearly output of summarize.
        output_dir (str | Path): Folder to save into.
        min_articles (int): Minimum articles a year needs to be shown.

    Returns:
        Path: Location of the saved image.
    """
    table = _yearly_table(by_year, min_articles)
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", markersize=3, label=name)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Year")
    ax.set_ylabel("Articles mentioning actor (%)")
    ax.set_title(
        f"Actor mentions by year (years with at least {min_articles} articles)"
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, output_dir, "actors_by_year_trends.png")


def plot_politicization(by_year, output_dir, min_articles=50):
    """Compare partisan and scientist mentions by year, following Chinn et al. (2020).

    Args:
        by_year (pd.DataFrame): Yearly output of summarize.
        output_dir (str | Path): Folder to save into.
        min_articles (int): Minimum articles a year needs to be shown.

    Returns:
        Path: Location of the saved image.
    """
    table = _yearly_table(by_year, min_articles)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(table.index, table["scientists"], marker="o", label="Scientists")
    ax.plot(
        table.index, table["partisan"], marker="o", label="Republicans or Democrats"
    )
    ax.set_xlabel("Year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Articles mentioning actor (%)")
    ax.set_title("Partisan vs scientist mentions in climate-related local news")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, output_dir, "politicization_by_year.png")


def generate_visualizations(results, output_dir, min_articles=50):
    """Draw every actor chart from the analysis results.

    Args:
        results (dict[str, pd.DataFrame]): Output of run_analysis.
        output_dir (str | Path): Folder to save into.
        min_articles (int): Minimum articles a year needs to be shown.

    Returns:
        list[Path]: Locations of the saved images.
    """
    paths = [
        plot_actor_heatmap(results["actors_by_era"], output_dir),
        plot_actor_trends(results["actors_by_year"], output_dir, min_articles),
    ]
    if "politicization_by_era" in results:
        paths.append(
            plot_politicization(results["actors_by_year"], output_dir, min_articles)
        )
    return paths
