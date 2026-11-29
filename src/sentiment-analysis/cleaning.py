# ------------------------ Imports ------------------------
import ast
import string
import re
import logging
from collections.abc import Sequence
import pandas as pd
from bs4 import BeautifulSoup, Comment
# import nltk
# from nltk.corpus import stopwords 
# from collections import Counter


# ---------------- Configuration Defaults ------------------
logger = logging.getLogger(__name__)


# ------------- DataFrame-Level Text Cleaning -------------

# Convert to pandas dataframe for cleaning
def to_dataframe(filepath: str) -> pd.DataFrame:
    """Load preprocessed Parquet dataset to Pandas DataFrame."""

    return pd.read_parquet(filepath)

# # Unpack "location" column
def unpack_location(df: pd.DataFrame) -> pd.DataFrame:
    """Unpack the stringed "location" column into separate columns in the preprocessed dataset."""

    loc = pd.json_normalize(df["location"].map(ast.literal_eval))
    return pd.concat([df, loc], axis = 1).drop(columns = ["location"], inplace = True)


# Dedup
def deduplicate_text(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with duplicate article body text, keeping only the first occurrence."""

    return df.drop_duplicates(subset = ["text"], inplace = True)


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

CUSTOM_STOPWORDS = ["a", "an", "the", "mr", "miss", "ms", "mrs", "th"]

DATE_PATTERNS = [
    # 12/25/2023
    r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',                     
    # 2023-12-25
    r'\b\d{4}-\d{2}-\d{2}\b', 
    # Dec 25, 2023 / December 25 2023
    r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b',
    # 25 Dec 2023
    r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\b', 
    # 3:45 PM (timestamps)
    r'\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?\b',
    # "3 hours ago"
    r'\b\d+\s+(?:minute|hour|day|week|month|year)s?\s+ago\b',
    # Weekday + abbreviated/full month date: "Wednesday, Oct. 23, 2013"
    r'\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,\s*'
    r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b'
]

TEXT_METADATA_PATTERNS = [
    # "By John Smith" on its own line
    r'^\s*By\s+[A-Z][a-zA-Z.\-\' ]+(?:,\s*[A-Z][a-zA-Z.\-\' ]+)*\s*$',
    # "Published on"
    r'\bPublished\s*(?:on|:)?\s*',
    # "Updated on"
    r'\bUpdated\s*(?:on|:)?\s*',
    # "Last (U/u)pdated on"
    r'\bLast\s+[Uu]pdated\s*(?:on|:)?\s*',
    #  "[X] min read"
    r'\b\d+\s+min(?:ute)?\s+read\b',
    # copyright lines
    r'©\s*\d{4}.*?(?:\.|$)',
    r'\bAll [Rr]ights [Rr]eserved\b',
    # Continuation notes: "(Continued from page 20)" / "(Continued on page 5)"
    r'\(Continued\s+(?:from|on)\s+page\s+\d+\)',
    # Wire service datelines: "BISMARCK, N.D. (AP) --" or "NEW YORK (Reuters) —"
    r'\b[A-Z][A-Z\.\s]{2,25},?\s*[A-Z]{1,2}\.?[A-Z]?\.?\s*\((?:AP|Reuters|UPI|AFP)\)\s*[-–—]+\s*',
    # Version of above without the state abbreviated
    r'\b[A-Z][A-Z\.\s]{2,25}\s*\((?:AP|Reuters|UPI|AFP)\)\s*[-–—]+\s*', 
    # Volume/Issue: "Vol. 16--No. 99" / "Vol. 16, No. 99"
    r'\bVol\.?\s*\d+\s*[-–—,]*\s*No\.?\s*\d+\b',
    # Page position: "21 of 35"
    r'\b\d+\s+of\s+\d+\b'
]

JSON_LEAK_PATTERNS = [
    # catches window.__INITIAL_STATE__= ... (if underscores survived)
    r'window\.__[A-Za-z_]+__\s*=.*', 
    # KQED/WP-specific JSON keys
    r'\b(?:attachmentsReducer|imgSizes|mimeType|postThumbnail|fullWidth)\b.*',
]

# ------------- Text-Level Cleaning Functions -------------
def strip_trailing_json_blob(text: str):
    """Strip given text of trailing JSON code."""
    match = _JSON_BLOB_RE.search(text)
    return text[: match.start()] if match else text


def strip_html_tags(text: str):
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

    return soup.get_text(separator = " ", strip=True)


def fix_miscoded_chars(text: str):
    """Clean up miscoded or control characters."""
    return text.translate(_MISCODED_PATTERNS)

def compile_patterns(*pattern_groups: Sequence[str]) -> re.Pattern:
    """Combine several pattern lists into one compiled regex (do this once)."""
    flat = [p for group in pattern_groups for p in group]
    return re.compile("|".join(flat), flags=re.MULTILINE)


def remove_patterns(text: str, pattern: re.Pattern) -> str:
    """Remove patterns of JSON leak, article metadata notes, and publication date/byline notes."""
    return pattern.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Remove whitespace from given text."""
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
_STOPWORDS = frozenset(CUSTOM_STOPWORDS) #Using frozenset() to create an immutable set from an iterable (https://www.geeksforgeeks.org/python/frozenset-in-python/)


def clean_text(text: object) -> str:
    """Clean given text."""
    if not isinstance(text, str): 
        return ""
    
    text = strip_trailing_json_blob(text)
    text = strip_html_tags(text)
    text = fix_miscoded_chars(text)
    text = remove_patterns(text, _ALL_PATTERNS)
    text = normalize_whitespace(text)
    text = remove_digits(text)
    text = remove_punctuation(text).lower()
    return remove_stopwords(text, _STOPWORDS)


def write_output(df: pd.DataFrame, output_file_path: str):
    """Write dataset to output path on disk.

    Args:
        df (Pandas DataFrame): Cleaned dataset
        output_file_path (str): Lcation to write output dataset file to

    Returns:
        Parquet file of dataset located in given output file path

    """

    return df.to_parquet(output_file_path)