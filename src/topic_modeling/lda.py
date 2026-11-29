"""Train LDA and extract topic keywords and document mixtures."""
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation


def train_lda(X_train, config):
    settings = config["model"]
    lda = LatentDirichletAllocation(
        n_components=settings["n_topics"],
        learning_method=settings["learning_method"],
        max_iter=settings["max_iter"],
        random_state=config["random_state"], n_jobs=settings["n_jobs"]
    )
    lda.fit(X_train)
    return lda


def extract_topics(lda, vectorizer, top_words=12):
    if top_words < 1:
        raise ValueError("top_words must be positive")
    terms = vectorizer.get_feature_names_out()
    topic_ids = [f"Topic {i + 1}" for i in range(lda.n_components)]
    indices = np.argsort(lda.components_, axis=1)[:, -top_words:][:, ::-1]
    summary = pd.DataFrame({"topic": topic_ids, "top_terms": [", ".join(terms[row]) for row in indices]})
    return summary, indices


def article_topic_weights(articles, X_all, lda, has_features):
    #estimate full topic mixtures only for articles with usable features
    modeled = articles.loc[has_features].copy()
    topic_ids = [f"Topic {i + 1}" for i in range(lda.n_components)]
    modeled[topic_ids] = lda.transform(X_all[has_features])
    return modeled
