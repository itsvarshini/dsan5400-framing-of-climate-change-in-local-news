"""Visualizations for the keyword frequency baseline."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .analysis import ERAS

ERA_LABELS = ["1995–2008", "2009–2014", "2015–2018", "2019–2021", "2022–2024"]
FREQUENCY = "mentions_per_1000_words"
PREVALENCE = "article_prevalence_pct"


def _save(fig, output_dir, filename):
    #save and close each figure to avoid accumulating figures in memory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _keyword_table(summary, category, by):
    selected = summary.loc[summary["category"] == category]
    if selected.empty:
        raise ValueError(f"No keyword results for category: {category}")
    table = selected.pivot(index=by, columns="keyword", values=FREQUENCY)
    #missing eras or years stay missing, rather than becoming zero counts
    return table.reindex(ERAS if by == "era" else range(1995, 2025))


def plot_keyword_trends(summary, output_dir, category="terminology", by="era"):
    #compare individual keywords with the same normalization as analysis.py
    if by not in ("era", "year"):
        raise ValueError("by must be 'era' or 'year'")
    table = _keyword_table(summary, category, by)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(table)) if by == "era" else table.index
    for keyword in table.columns:
        ax.plot(x, table[keyword], marker="o", markersize=4, label=keyword)
    if by == "era":
        ax.set_xticks(x, ERA_LABELS, rotation=20)
    ax.set_xlabel("Era" if by == "era" else "Publication year")
    ax.set_ylabel("Mentions per 1,000 words")
    ax.set_title(f"{category.replace('_', ' ').title()} keywords by {by}")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    return _save(fig, output_dir, f"{category}_keywords_by_{by}.png")


def plot_keyword_bars(summary, output_dir, category="terminology"):
    table = _keyword_table(summary, category, "era")
    fig, ax = plt.subplots(figsize=(11, 5))
    table.plot.bar(ax=ax, width=0.8)
    ax.set_xticklabels(ERA_LABELS, rotation=20, ha="right")
    ax.set_xlabel("Era")
    ax.set_ylabel("Mentions per 1,000 words")
    ax.set_title(f"{category.replace('_', ' ').title()} keyword frequency by era")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(axis="y", alpha=0.25)
    #pandas bar plots render NaN as zero-height bars; explicitly mark missing eras
    for i, missing in enumerate(table.isna().all(axis=1)):
        if missing:
            ax.text(i, 0, "N/A", ha="center", va="bottom")
    return _save(fig, output_dir, f"{category}_keyword_bars.png")


def plot_category_heatmap(summary, output_dir, metric=FREQUENCY):
    #each row represents a framing category, each column an era
    if metric not in (FREQUENCY, PREVALENCE):
        raise ValueError("Unsupported heatmap metric")
    table = summary.pivot(index="category", columns="era", values=metric)
    table = table.reindex(columns=ERAS)
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, max(4, len(table) * 0.55)))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, aspect="auto",
                      vmin=0, vmax=100 if metric == PREVALENCE else None)
    ax.set_xticks(range(len(ERAS)), ERA_LABELS, rotation=20, ha="right")
    ax.set_yticks(range(len(table)), [x.replace("_", " ") for x in table.index])
    is_pct = metric == PREVALENCE
    label = "Articles mentioning category (%)" if is_pct else "Mentions per 1,000 words"
    ax.set_title("Framing category prevalence by era" if is_pct else
                 "Framing category frequency by era")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            text = f"{value:.1f}" + ("%" if is_pct else "") if np.isfinite(value) else "N/A"
            color = "white" if np.isfinite(value) and image.norm(value) > 0.6 else "black"
            ax.text(col, row, text, ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, label=label)
    return _save(fig, output_dir, "category_prevalence_heatmap.png" if is_pct else
                 "category_frequency_heatmap.png")


def plot_category_prevalence(summary, output_dir):
    table = summary.pivot(index="era", columns="category", values=PREVALENCE)
    table = table.reindex(ERAS)
    fig, ax = plt.subplots(figsize=(11, 5))
    for category in table.columns:
        ax.plot(range(len(ERAS)), table[category], marker="o",
                label=category.replace("_", " "))
    ax.set_xticks(range(len(ERAS)), ERA_LABELS, rotation=20)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Articles mentioning category (%)")
    ax.set_title("Framing category prevalence across eras")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    return _save(fig, output_dir, "category_prevalence_by_era.png")


def generate_visualizations(results, output_dir="outputs/baseline/figures",
                            category="terminology"):
    #accept the dictionary returned by run_analysis()
    return [
        plot_keyword_trends(results["keyword_by_era"], output_dir, category),
        plot_keyword_trends(results["keyword_by_year"], output_dir, category, "year"),
        plot_keyword_bars(results["keyword_by_era"], output_dir, category),
        plot_category_heatmap(results["category_by_era"], output_dir),
        plot_category_heatmap(results["category_by_era"], output_dir, PREVALENCE),
        plot_category_prevalence(results["category_by_era"], output_dir),
    ]
