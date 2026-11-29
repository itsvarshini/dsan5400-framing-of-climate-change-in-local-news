"""Evaluate LDA topics and summarize their prevalence over time."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import ERAS


def heldout_npmi(X_heldout, top_term_indices):
    #measure document-level co-occurrence on unseen articles
    n_docs = X_heldout.shape[0]
    if not n_docs:
        raise ValueError("Held-out matrix is empty")
    scores = []
    for indices in top_term_indices:
        presence = (X_heldout[:, indices] > 0).astype(np.int64)
        counts = np.asarray(presence.sum(axis=0)).ravel()
        pairs = (presence.T @ presence).toarray()
        values = []
        for i, j in combinations(range(len(indices)), 2):
            #skip absent terms; penalize terms that never occur together
            if not counts[i] or not counts[j]:
                continue
            if not pairs[i, j]:
                values.append(-1.0)
                continue
            p_i, p_j = counts[i] / n_docs, counts[j] / n_docs
            p_ij = pairs[i, j] / n_docs
            if p_ij < 1:
                values.append(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij))
        scores.append(float(np.mean(values)) if values else np.nan)
    return scores


def representative_articles(modeled, topic_ids, excerpt_length=400):
    #select the highest-weight article per topic in each observed era
    metadata = [c for c in ["id", "era", "year", "title", "url", "outlet"] if c in modeled]
    examples = []
    for topic in topic_ids:
        best = modeled.sort_values(topic, ascending=False, kind="stable")
        best = best.groupby("era", observed=True).head(1).copy()
        best["excerpt"] = best["text"].str.slice(0, excerpt_length)
        best = best[metadata + [topic, "excerpt"]].rename(columns={topic: "topic_weight"})
        best["topic"] = topic
        examples.append(best)
    result = pd.concat(examples, ignore_index=True)
    result["era"] = pd.Categorical(result["era"], categories=ERAS, ordered=True)
    result["topic"] = pd.Categorical(result["topic"], categories=topic_ids, ordered=True)
    return result.sort_values(["topic", "era"]).reset_index(drop=True)


def topic_prevalence(modeled, topic_ids, group="era"):
    #each modeled article contributes equally, using its full topic mixture
    if group not in ("era", "year"):
        raise ValueError("group must be era or year")
    order = ERAS if group == "era" else range(1995, 2025)
    grouped = modeled.groupby(group, observed=True)
    result = grouped[topic_ids].mean().mul(100).reindex(order)
    result.insert(0, "n_articles", grouped.size().reindex(order, fill_value=0))
    result.index.name = group
    return result.reset_index()


def run_analysis(modeled, topic_summary, top_term_indices, X_heldout,
                 topic_labels=None, articles=None):
    #combine model outputs without retraining or modifying the input articles
    summary = topic_summary.copy()
    topic_ids = summary["topic"].tolist()
    summary["heldout_npmi"] = heldout_npmi(X_heldout, top_term_indices)
    labels = topic_labels or {}
    summary["label"] = summary["topic"].map(lambda t: labels.get(t, t))
    metadata = [c for c in ["id", "url", "year", "era", "title", "outlet"] if c in modeled]
    results = {
        "topic_summary": summary,
        "topic_examples": representative_articles(modeled, topic_ids),
        "topic_prevalence_by_era": topic_prevalence(modeled, topic_ids, "era"),
        "topic_prevalence_by_year": topic_prevalence(modeled, topic_ids, "year"),
        "article_topic_weights": modeled[metadata + topic_ids].copy(),
    }
    if articles is not None:
        #report exclusions so comparisons with the baseline remain transparent
        total = articles.groupby("era", observed=True).size().reindex(ERAS, fill_value=0)
        used = modeled.groupby("era", observed=True).size().reindex(ERAS, fill_value=0)
        coverage = pd.DataFrame({"n_input": total, "n_modeled": used, "n_excluded": total - used})
        coverage.index.name = "era"
        results["modeling_coverage"] = coverage.reset_index()
    return results


def save_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in results.items():
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths
