"""Text cleaning for the extracted climate-article dataset."""

# ------------------------ Imports ------------------------
import ast
import logging
import re
import string
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Comment

from .cleaning_constants import (CUSTOM_STOPWORDS, DATE_PATTERNS, JSON_LEAK_PATTERNS, TEXT_METADATA_PATTERNS)

# ---------------- Configuration Defaults ------------------
logger = logging.getLogger(__name__)


# --------------- DataFrame-Level Cleaning -----------------
def to_dataframe(filepath: Path) -> pd.DataFrame:
    """Load a Parquet dataset into a pandas DataFrame."""
    return pd.read_parquet(filepath)


def _parse_location(value: object) -> dict:
    """Parse one "location" value (a stringified dict) into a dict; {} if missing or malformed."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
    return value if isinstance(value, dict) else {}


def unpack_location(df: pd.DataFrame) -> pd.DataFrame:
    """Unpack the stringified "location" column into separate columns."""
    if "location" not in df.columns:
        return df

    loc = pd.json_normalize(df["location"].map(_parse_location).tolist())
    loc.index = df.index  # keep rows aligned even if df's index is not 0..n-1
    return pd.concat([df.drop(columns = ["location"]), loc], axis = 1)


def deduplicate_text(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Drop rows with duplicate article text, keeping only the first occurrence."""
    return df.drop_duplicates(subset = [text_col]).reset_index(drop = True)


# --------------- Text-Level Cleaning Configs ----------------
_JSON_BLOB_RE = re.compile(
    r"(window\.__\w+__|attachmentsReducer|imgSizes.{0,50}mimeType)"
)
_HTML_HINT_RE = re.compile(r"<[a-z]+.*?>", re.IGNORECASE)
_MISCODED_PATTERNS = str.maketrans({
    "\xa0": " ",
    "\x95": "",
    "\x91": "'", "\x92": "'",
    "\x93": '"', "\x94": '"',
    "\x96": "-", "\x97": "--",
})

_PUNCT = str.maketrans("", "", string.punctuation)
_DIGITS_RE = re.compile(r"\d")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")
_SPACES_RE = re.compile(r"[ \t]+")


# ------------- Text-Level Cleaning Functions -------------
def strip_trailing_json_blob(text: str) -> str:
    """Strip given text of trailing JSON code."""
    match = _JSON_BLOB_RE.search(text)
    return text[: match.start()] if match else text


def strip_html_tags(text: str) -> str:
    """Strip given text of HTML tags."""
    if not _HTML_HINT_RE.search(text):
        return text

    soup = BeautifulSoup(text, "html.parser")
    # Remove tags like script, style, etc.
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()
    # Remove HTML comments that have embedded JSON data
    for comment in soup.find_all(string = lambda s: isinstance(s, Comment)):
        comment.extract()

    return soup.get_text(separator = " ", strip = True)


def fix_miscoded_chars(text: str) -> str:
    """Clean up miscoded or control characters."""
    return text.translate(_MISCODED_PATTERNS)


def compile_patterns(*pattern_groups: Sequence[str]) -> re.Pattern:
    """Combine several pattern lists into one compiled regex (do this once)."""
    flat = [f"(?:{p})" for group in pattern_groups for p in group]
    return re.compile("|".join(flat), flags = re.MULTILINE)


def remove_patterns(text: str, pattern: re.Pattern) -> str:
    """Remove JSON leaks, article metadata notes, and publication date/byline notes."""
    return pattern.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces and blank lines."""
    text = _SPACES_RE.sub(" ", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def remove_digits(text: str) -> str:
    """Remove digits from given text."""
    return _DIGITS_RE.sub("", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation from given text."""
    return text.translate(_PUNCT)


def remove_stopwords(text: str, stopwords: frozenset[str]) -> str:
    """Remove custom stopwords from given text."""
    return " ".join(w for w in text.split() if w not in stopwords)


# ------------- Compiled Cleaning Functions -------------
_ALL_PATTERNS = compile_patterns(DATE_PATTERNS, TEXT_METADATA_PATTERNS, JSON_LEAK_PATTERNS)
_STOPWORDS = frozenset(CUSTOM_STOPWORDS)  # immutable set: safe to share, fast lookups


def clean_text_light(text: object) -> str:
    """Remove scraping junk but keep natural wording, case, and punctuation.

    Use this for sentiment analysis and transformer models, which rely on
    capitalization, punctuation ("!"), and words like "not".
    """
    if not isinstance(text, str):
        return ""

    text = strip_trailing_json_blob(text)
    text = strip_html_tags(text)
    text = fix_miscoded_chars(text)
    text = remove_patterns(text, _ALL_PATTERNS)
    return normalize_whitespace(text)


def clean_text_aggressive(light_text: str) -> str:
    """Aggressively clean already-lightly-cleaned text, e.g. for topic modeling.

    Removes digits and punctuation, lowercases, and drops custom stopwords.
    """
    text = remove_digits(light_text)
    text = remove_punctuation(text).lower()
    return remove_stopwords(text, _STOPWORDS)


def clean_dataframe(df: pd.DataFrame, text_col: str = "text", aggr: bool = False) -> pd.DataFrame:
    """Run all cleaning steps and add the cleaned text columns.

    Args:
        df (pd.DataFrame): Dataset with a text column.
        text_col (str): Column holding the raw article text.
        aggr (bool): If True, also add aggressively cleaned text.

    Adds:
        text_clean_light: lightly cleaned text (for sentiment analysis)
        text_clean_aggr: aggressively cleaned text (for topic modeling); only if aggr=True
    """
    df = unpack_location(df)

    before = len(df)
    df = deduplicate_text(df, text_col)
    logger.info("Dropped %s duplicate rows (%s remain)", f"{before - len(df):,}", f"{len(df):,}")

    # Light cleaning
    df["text_clean_light"] = df[text_col].map(clean_text_light)

    # (Optional) Aggressive cleaning, built on the light version
    if aggr:
        df["text_clean_aggr"] = df["text_clean_light"].map(clean_text_aggressive)

    return df


def write_output(df: pd.DataFrame, output_file_path: Path) -> Path:
    """Write the dataset to a Parquet file, creating parent folders if needed.

    Args:
        df (pd.DataFrame): Cleaned dataset.
        output_file_path (Path): Location to write the Parquet file to.

    Returns:
        The path that was written.
    """
    output_file_path.parent.mkdir(parents = True, exist_ok = True)
    df.to_parquet(output_file_path, index = False)
    return output_file_path