import pytest
from baseline.keywords import count_keyword, count_keywords, normalized_frequency


def test_keyword_count():
    text = "Climate change is an issue. CLIMATE CHANGE is urgent."
    assert count_keyword(text, "climate change") == 2


def test_whole_word():
    assert count_keyword("Climate and climates", "climate") == 1


def test_multiple_keywords():
    text = "Climate change is an urgent crisis."
    assert count_keywords(text, ["climate change", "urgent", "crisis"]) == {
        "climate change": 1, "urgent": 1, "crisis": 1
    }


def test_normalized_frequency():
    assert normalized_frequency(5, 500) == 10


def test_empty_document():
    assert normalized_frequency(0, 0) == 0
    assert count_keyword("", "climate change") == 0


def test_variable_whitespace():
    assert count_keyword("Climate\nchange and climate  change", "climate change") == 2


def test_empty_keyword():
    with pytest.raises(ValueError):
        count_keyword("Climate change", "")
