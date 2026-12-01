"""Tests for decoding ROT47-scrambled paywall text."""

import pandas as pd

from topic_modeling.preprocessing import (
    decode_scrambled,
    prepare_articles,
    unscramble_line,
)


def test_unscramble_line_decodes_and_strips_tags():
    """A scrambled paragraph becomes readable text without HTML tags."""
    assert unscramble_line("kAms2G:5 r@@<k^Am") == "David Cook"


def test_decode_scrambled_leaves_plain_lines_alone():
    """Readable lines are kept and only marked lines are decoded."""
    text = "Readable teaser paragraph.\nkAms2G:5 r@@<k^Am"
    assert decode_scrambled(text) == "Readable teaser paragraph.\nDavid Cook"


def test_decode_scrambled_without_marker_is_unchanged():
    """Text with no scrambled lines passes through untouched."""
    text = "Wildfire season starts early.\nResidents prepare."
    assert decode_scrambled(text) == text


def test_prepare_articles_decodes_model_text_only():
    """The modeling copy is decoded while the original text is preserved."""
    scrambled = "Teaser.\nkAms2G:5 r@@<k^Am"
    df = pd.DataFrame([{"id": "1", "text": scrambled, "year": 2023, "era": "recent"}])
    result = prepare_articles(df, {"remove_climate_labels": True})
    assert "David Cook" in result.loc[0, "model_text"]
    assert result.loc[0, "text"] == scrambled
