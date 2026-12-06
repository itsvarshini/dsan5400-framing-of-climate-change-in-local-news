"""Visualize topic prevalence and held-out coherence from LDA analysis."""
from pathlib import Path
from textwrap import fill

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


def plot_topic_overview(summary, output_dir):
    #display the six highest-ranked terms using the presentation layout
    rows = list(summary.itertuples(index=False))
    if not rows:
        raise ValueError("Topic summary is empty")
    n_rows = (len(rows) + 1) // 2
    fig = plt.figure(figsize=(12.8, max(7.2, 2 + 1.3 * n_rows)), facecolor="white")
    fig.text(.06, .88, "LDA Topics", fontsize=31, weight="bold", color="#18222A")
    fig.text(.06, .82, "Six highest-ranked terms per topic", fontsize=15, color="#4F575B")
    for i, row in enumerate(rows):
        r, c = divmod(i, 2)
        x, y = (.06, .53)[c], .72 - r * (.68 / n_rows)
        label = getattr(row, "label", row.topic)
        heading = row.topic if label == row.topic else f"{row.topic}  {label}"
        terms = [term.strip() for term in row.top_terms.split(",") if term.strip()][:6]
        fig.text(x, y, heading, fontsize=17, weight="bold", color="#38761D")
        fig.text(x, y - .035, fill(", ".join(terms), width=53), fontsize=13,
                 color="#18222A", va="top")
    fig.text(.06, .065, "Topic labels are based on the model’s top terms.",
             fontsize=11, color="#4F575B")
    path = Path(output_dir) / "lda_topics_overview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=220)
    finally:
        plt.close(fig)
    return path


def generate_visualizations(results, output_dir, model_name="LDA"):
    #consume the tables produced by topic_modeling.analysis.run_analysis
    summary = results["topic_summary"]
    paths = []
    for group in ("era", "year"):
        table = results[f"topic_prevalence_by_{group}"]
        paths.append(plot_topic_heatmap(table, summary, output_dir, group, model_name))
        paths.append(plot_topic_trends(table, summary, output_dir, group, model_name))
    paths.append(plot_topic_coherence(summary, output_dir, model_name))
    if model_name == "LDA":
        paths.append(plot_topic_overview(summary, output_dir))
    return paths
