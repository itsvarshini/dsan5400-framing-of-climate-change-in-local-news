"""Tests for the climate article extraction pipeline."""

import gzip
import json
import zipfile

import pandas as pd
import pytest

from climate_discourse.config import Era, ExtractionConfig
from climate_discourse.extraction import (
    ClimateArticleExtractor,
    balance_eras,
    count_keyword_mentions,
    date_status,
    parse_member_name,
)

CLIMATE_TEXT = "climate change is here and climate change matters to the town council"

NEWSPAPER_PREFIX = "3DLNews2/1-Google/1-Newspaper"


@pytest.fixture
def config(tmp_path):
    """Build a small configuration for testing."""
    return ExtractionConfig(
        zip_path=tmp_path / "archive.zip",
        output_dir=tmp_path / "out",
        media_folder="1-Newspaper",
        keywords=["Climate Change", "global warming"],
        min_keyword_mentions=2,
        min_words=5,
        fingerprint_chars=50,
        era_cap=2,
        seed=0,
        eras=[Era("early", 1995, 2002), Era("recent", 2023, 2024)],
    )


def make_record(**overrides):
    """Create a fake article record with sensible defaults."""
    record = {
        "id": "abc",
        "link": "https://paper.com/story-one",
        "publication_date": "2023-05-01",
        "media_name": "Test Gazette",
        "source": "Google",
        "title": "Town council meets",
        "content": CLIMATE_TEXT,
        "response_code": 200,
        "is_news_article": True,
    }
    record.update(overrides)
    return record


def test_parse_member_name_reads_state_and_year():
    """A preprocessed newspaper path yields its state and year."""
    name = f"{NEWSPAPER_PREFIX}/preprocessed_state/VT/preprocessed_VT_2019.jsonl.gz"
    assert parse_member_name(name, "1-Newspaper") == ("VT", 2019)


def test_parse_member_name_skips_other_media():
    """Files from other media types are ignored."""
    name = (
        "3DLNews2/1-Google/2-Radio/preprocessed_state/VT/preprocessed_VT_2019.jsonl.gz"
    )
    assert parse_member_name(name, "1-Newspaper") is None


def test_parse_member_name_skips_raw_state_files():
    """Raw search-log files are ignored."""
    name = f"{NEWSPAPER_PREFIX}/state/VT/newspaper_articles_VT_2019.jsonl.gz"
    assert parse_member_name(name, "1-Newspaper") is None


def test_count_keyword_mentions_ignores_case():
    """Keyword counting is case-insensitive."""
    text = "Climate Change and GLOBAL WARMING and climate change"
    assert count_keyword_mentions(text, ["climate change", "global warming"]) == 3


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2019-05-01", "match"),
        (None, "missing"),
        ("unknown", "missing"),
        ("2017-01-01", "mismatch"),
    ],
)
def test_date_status(date, expected):
    """Dates are classified relative to the file year."""
    assert date_status(date, 2019) == expected


def test_era_for_year(config):
    """Years map to the era that contains them."""
    assert config.era_for_year(1999) == "early"
    assert config.era_for_year(2010) is None


def test_evaluate_keeps_climate_article(config):
    """A relevant article passes every filter."""
    extractor = ClimateArticleExtractor(config)
    article = extractor.evaluate(make_record(), "VT", 2023)
    assert article is not None
    assert article["era"] == "recent"
    assert article["date_imputed"] is False


def test_evaluate_rejects_business_climate(config):
    """An article that only uses climate in another sense is rejected."""
    extractor = ClimateArticleExtractor(config)
    record = make_record(content="the business climate in town is improving for shops")
    assert extractor.evaluate(record, "VT", 2023) is None
    assert extractor.counts["not_climate"] == 1


def test_evaluate_rejects_wrong_year(config):
    """An article dated in a different year from its file is rejected."""
    extractor = ClimateArticleExtractor(config)
    record = make_record(publication_date="2019-01-01")
    assert extractor.evaluate(record, "VT", 2023) is None
    assert extractor.counts["wrong_year"] == 1


def test_evaluate_keeps_missing_date_and_flags_it(config):
    """An article without a date is kept and marked as imputed."""
    extractor = ClimateArticleExtractor(config)
    article = extractor.evaluate(make_record(publication_date=None), "VT", 2023)
    assert article["date_imputed"] is True


def test_evaluate_rejects_short_article(config):
    """An article below the word minimum is rejected."""
    extractor = ClimateArticleExtractor(config)
    record = make_record(content="climate change climate change")
    assert extractor.evaluate(record, "VT", 2023) is None
    assert extractor.counts["too_short"] == 1


def test_evaluate_rejects_duplicate_text(config):
    """A wire copy with a different link but the same text is rejected."""
    extractor = ClimateArticleExtractor(config)
    extractor.evaluate(make_record(), "VT", 2023)
    copy = make_record(link="https://other.com/story-one")
    assert extractor.evaluate(copy, "NH", 2023) is None
    assert extractor.counts["duplicate_text"] == 1


def test_balance_eras_caps_each_era():
    """Each era is sampled down to the cap and small eras are untouched."""
    frame = pd.DataFrame({"era": ["early"] * 5 + ["recent"] * 1, "id": range(6)})
    balanced = balance_eras(frame, cap=2, seed=0)
    counts = balanced["era"].value_counts()
    assert counts["early"] == 2
    assert counts["recent"] == 1


def test_run_reads_archive_end_to_end(config):
    """The extractor reads a real zip archive and keeps only climate articles."""
    other = make_record(
        link="https://paper.com/two", content="school board budget news today"
    )
    lines = "\n".join(json.dumps(record) for record in [make_record(), other])
    member = f"{NEWSPAPER_PREFIX}/preprocessed_state/VT/preprocessed_VT_2023.jsonl.gz"
    with zipfile.ZipFile(config.zip_path, "w") as archive:
        archive.writestr(member, gzip.compress(lines.encode("utf-8")))
    frame = ClimateArticleExtractor(config).run()
    assert len(frame) == 1
    assert frame.loc[0, "state"] == "VT"
