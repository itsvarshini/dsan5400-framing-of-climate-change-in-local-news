"""Train NMF and extract normalized document topic mixtures."""

import numpy as np
from sklearn.decomposition import NMF


def train_nmf(X_train, config):
    """Fit an NMF topic model on the training TF-IDF matrix.

    Args:
        X_train: Sparse TF-IDF matrix of training articles.
        config (dict): Settings with random_state and a model section.

    Returns:
        NMF: The fitted model.
    """
    settings = config["model"]
    nmf = NMF(
        n_components=settings["n_topics"],
        init=settings.get("init", "nndsvda"),
        max_iter=settings.get("max_iter", 400),
        random_state=config["random_state"],
    )
    nmf.fit(X_train)
    return nmf


def normalize_weights(weights):
    """Rescale each row of NMF weights so it sums to one.

    Args:
        weights (np.ndarray): Raw document-topic weights from NMF.

    Returns:
        np.ndarray: Row-normalized weights, with NaN for rows that are all zero.
    """
    totals = weights.sum(axis=1, keepdims=True)
    empty = np.full_like(weights, np.nan, dtype=float)
    return np.divide(weights, totals, out=empty, where=totals > 0)


def article_topic_weights(articles, X_all, nmf, has_features):
    """Attach normalized NMF topic mixtures to every article with features.

    Args:
        articles (pd.DataFrame): Prepared articles.
        X_all: Sparse TF-IDF matrix for all articles.
        nmf (NMF): The fitted model.
        has_features (np.ndarray): Boolean mask of articles with any vocabulary terms.

    Returns:
        pd.DataFrame: Modeled articles with one column per topic.
    """
    modeled = articles.loc[has_features].copy()
    topic_ids = [f"Topic {i + 1}" for i in range(nmf.n_components_)]
    weights = nmf.transform(X_all[has_features])
    modeled[topic_ids] = normalize_weights(weights)
    return modeled
