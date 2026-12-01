"""Visualize topic prevalence and held-out coherence from LDA analysis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .preprocessing import ERAS

ERA_LABELS = ["1995–2008", "2009–2014", "2015–2018", "2019–2021", "2022–2024"]


def _save(fig, output_dir, filename):
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def _topics(summary):
    #keep topic IDs for indexing and use manual labels for display
    ids = summary["topic"].tolist()
    labels = summary["label"].tolist() if "label" in summary else ids
    return ids, [t if t == label else f"{t}: {label}" for t, label in zip(ids, labels)]


def prevalence_matrix(prevalence, summary, group="era"):
    #missing periods remain NaN rather than becoming zero prevalence
    if group not in ("era", "year"):
        raise ValueError("group must be era or year")
    ids, _ = _topics(summary)
    order = ERAS if group == "era" else range(1995, 2025)
    return prevalence.set_index(group).reindex(order)[ids].T


def plot_topic_heatmap(prevalence, summary, output_dir, group="era", model_name="LDA"):
    table = prevalence_matrix(prevalence, summary, group)
    _, labels = _topics(summary)
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10 if group == "era" else 16,
                                    max(4, len(labels) * 0.55)))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                      aspect="auto", vmin=0, vmax=100)
    ax.set_yticks(range(len(labels)), labels)
    if group == "era":
        counts = prevalence.set_index("era")["n_articles"].reindex(ERAS, fill_value=0)
        ax.set_xticks(range(len(ERAS)), [f"{label}\n(n={n:,})" for label, n in zip(ERA_LABELS, counts)])
        #annotate each era cell; annual cells are too narrow for annotations
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                text = f"{value:.1f}%" if np.isfinite(value) else "N/A"
                color = "white" if np.isfinite(value) and image.norm(value) > .55 else "black"
                ax.text(col, row, text, ha="center", va="center", color=color)
    else:
        ax.set_xticks(range(len(table.columns)), table.columns, rotation=90)
        ax.set_title(f"Average {model_name} topic weights by {group}")
    fig.colorbar(image, ax=ax, label="Average topic weight (%)")
    return _save(fig, output_dir, f"topic_prevalence_by_{group}_heatmap.png")


def plot_topic_trends(prevalence, summary, output_dir, group="year", model_name="LDA"):
    table = prevalence_matrix(prevalence, summary, group)
    _, labels = _topics(summary)
    x = np.arange(len(table.columns)) if group == "era" else np.asarray(table.columns)
    fig, ax = plt.subplots(figsize=(11, 5))
    for (_, row), label in zip(table.iterrows(), labels):
        ax.plot(x, row.to_numpy(dtype=float), marker="o", markersize=3, label=label)
    if group == "era":
        ax.set_xticks(x, ERA_LABELS, rotation=20, ha="right")
    else:
        ax.set_xticks(np.arange(1995, 2025, 3))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Average topic weight (%)")
    ax.set_xlabel(group.capitalize())
    ax.set_title(f"{model_name} topic trends by {group}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(axis="y", alpha=.25)
    return _save(fig, output_dir, f"topic_trends_by_{group}.png")


def plot_topic_coherence(summary, output_dir, model_name="LDA"):
    _, labels = _topics(summary)
    scores = summary["heldout_npmi"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, max(4, len(labels) * .5)))
    y = np.arange(len(labels))
    valid = np.isfinite(scores)
    ax.barh(y[valid], scores[valid])
    for pos in y[~valid]:
        ax.text(0, pos, "N/A", va="center")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linewidth=.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Held-out NPMI")
    ax.set_title(f"{model_name} topic coherence")
    return _save(fig, output_dir, "topic_coherence.png")


def generate_visualizations(results, output_dir, model_name="LDA"):
    #consume the tables produced by topic_modeling.analysis.run_analysis
    summary = results["topic_summary"]
    paths = []
    for group in ("era", "year"):
        table = results[f"topic_prevalence_by_{group}"]
        paths.append(plot_topic_heatmap(table, summary, output_dir, group, model_name))
        paths.append(plot_topic_trends(table, summary, output_dir, group, model_name))
    paths.append(plot_topic_coherence(summary, output_dir, model_name))
    return paths
