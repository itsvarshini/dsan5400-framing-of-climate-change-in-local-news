"""Keyword frequency functions for climate news articles."""
import re


def count_keyword(text, keyword):
    #match whole words or phrases, ignoring capitalization
    if not keyword.strip():
        raise ValueError("keyword cannot be empty")
    pattern = r"\b" + r"\s+".join(re.escape(word) for word in keyword.split()) + r"\b"
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def count_keywords(text, keywords):
    #count each keyword in an article
    return {keyword: count_keyword(text, keyword) for keyword in keywords}


def normalized_frequency(count, word_count):
    #calculate mentions per 1000 words
    if word_count == 0:
        return 0.0
    return count / word_count * 1000
