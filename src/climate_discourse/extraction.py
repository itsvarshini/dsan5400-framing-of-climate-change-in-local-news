"""Extract climate change articles from the 3DLNews2 archive."""

import gzip
import json
import logging
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from climate_discourse.config import ExtractionConfig

logger = logging.getLogger(__name__)

MEMBER_PATTERN = re.compile(
    r"preprocessed_state/(?P<state>[A-Z]{2})/[^/]*_(?P<year>\d{4})\.jsonl\.gz$"
)

ARTICLE_COLUMNS = [
    "id",
    "link",
    "publication_date",
    "year",
    "era",
    "state",
    "outlet",
    "source",
    "title",
    "text",
    "location",
    "keyword_mentions",
    "date_imputed",
]


def parse_member_name(name: str, media_folder: str) -> tuple[str, int] | None:
    """Extract the state and year from a preprocessed file path in the archive.

    Args:
        name (str): Path of a file inside the zip archive.
        media_folder (str): Media-type folder that must appear in the path.

    Returns:
        tuple[str, int] | None: The state code and year, or None if the path
            is not a preprocessed file for the requested media type.
    """
    if f"/{media_folder}/preprocessed_state/" not in name:
        return None
    match = MEMBER_PATTERN.search(name)
    if match is None:
        return None
    return match.group("state"), int(match.group("year"))


def count_keyword_mentions(text: str, keywords: list[str]) -> int:
    """Count how many times any keyword appears in a text, ignoring case.

    Args:
        text (str): The text to search.
        keywords (list[str]): Lowercase keywords to count.

    Returns:
        int: Total number of keyword occurrences.
    """
    lowered = text.lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def date_status(publication_date: str | None, file_year: int) -> str:
    """Compare an article's publication date with the year of its source file.

    Args:
        publication_date (str | None): Date string such as "2019-05-03", or None.
        file_year (int): Year encoded in the source file name.

    Returns:
        str: "match" if the years agree, "missing" if there is no usable date,
            and "mismatch" if the date falls in a different year.
    """
    if not publication_date:
        return "missing"
    prefix = str(publication_date)[:4]
    if not prefix.isdigit():
        return "missing"
    if int(prefix) != file_year:
        return "mismatch"
    return "match"


def normalize_link(link: str | None) -> str:
    """Normalize a URL so that trivial variations compare as equal.

    Args:
        link (str | None): The article URL.

    Returns:
        str: The lowercased URL without a trailing slash, or "" if missing.
    """
    if not link:
        return ""
    return link.lower().rstrip("/")


def text_fingerprint(text: str, n_chars: int) -> str:
    """Build a short signature of a text for detecting near-duplicates.

    Args:
        text (str): The article text.
        n_chars (int): Number of characters to keep after normalizing.

    Returns:
        str: The first n_chars of the lowercased, whitespace-normalized text.
    """
    return " ".join(text.lower().split())[:n_chars]


class ClimateArticleExtractor:
    """Stream the 3DLNews2 archive and keep climate change articles.

    Attributes:
        config (ExtractionConfig): Settings controlling the extraction.
        counts (Counter): Number of records seen, kept, and rejected per reason.
        seen_links (set[str]): Normalized links already kept.
        seen_fingerprints (set[str]): Text fingerprints already kept.
    """

    def __init__(self, config: ExtractionConfig) -> None:
        """Create an extractor.

        Args:
            config (ExtractionConfig): Settings controlling the extraction.
        """
        self.config = config
        self.counts = Counter()
        self.seen_links = set()
        self.seen_fingerprints = set()

    def select_members(self, archive: zipfile.ZipFile) -> list[tuple[str, str, int]]:
        """Choose the archive files that belong to the configured eras and states.

        Args:
            archive (zipfile.ZipFile): The opened 3DLNews2 archive.

        Returns:
            list[tuple[str, str, int]]: File path, state code, and year for
                each selected file.
        """
        selected = []
        for name in archive.namelist():
            parsed = parse_member_name(name, self.config.media_folder)
            if parsed is None:
                continue
            state, year = parsed
            if year not in self.config.years:
                continue
            if self.config.states and state not in self.config.states:
                continue
            selected.append((name, state, year))
        return selected

    def iter_records(self, archive: zipfile.ZipFile, member_name: str):
        """Yield article records from one compressed JSONL file in the archive.

        Args:
            archive (zipfile.ZipFile): The opened 3DLNews2 archive.
            member_name (str): Path of the file inside the archive.

        Yields:
            dict: One article record per line.
        """
        with (
            archive.open(member_name) as raw,
            gzip.open(raw, "rt", encoding="utf-8") as handle,
        ):
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    self.counts["bad_json"] += 1
                    logger.debug("Skipped a malformed line in %s", member_name)

    def _reject(self, reason: str) -> None:
        """Record why an article was rejected.

        Args:
            reason (str): Short label for the rejection reason.
        """
        self.counts[reason] += 1

    def evaluate(self, record: dict, state: str, file_year: int) -> dict | None:
        """Apply every filter to one record and keep it if it passes.

        Args:
            record (dict): A raw article record from the archive.
            state (str): State code of the source file.
            file_year (int): Year of the source file.

        Returns:
            dict | None: A slim article row if the record passes, else None.
        """
        self.counts["seen"] += 1
        if record.get("response_code") != 200:
            return self._reject("bad_response")
        if record.get("is_news_article") is False:
            return self._reject("not_news")
        if file_year < 2006:
            return self._reject("wrong_year")
        status = date_status(record.get("publication_date"), file_year)
        if status == "mismatch":
            return self._reject("wrong_year")
        title = record.get("title") or ""
        content = record.get("content") or ""
        location = record.get("location") or ""
        body_mentions = count_keyword_mentions(content, self.config.keywords)
        title_mentions = count_keyword_mentions(title, self.config.keywords)
        if title_mentions == 0 and body_mentions < self.config.min_keyword_mentions:
            return self._reject("not_climate")
        if len(content.split()) < self.config.min_words:
            return self._reject("too_short")
        link = normalize_link(record.get("link"))
        if link and link in self.seen_links:
            return self._reject("duplicate_link")
        fingerprint = text_fingerprint(content, self.config.fingerprint_chars)
        if fingerprint in self.seen_fingerprints:
            return self._reject("duplicate_text")
        if link:
            self.seen_links.add(link)
        self.seen_fingerprints.add(fingerprint)
        self.counts["kept"] += 1
        return {
            "id": record.get("id"),
            "link": record.get("link"),
            "publication_date": record.get("publication_date"),
            "year": file_year,
            "era": self.config.era_for_year(file_year),
            "state": state,
            "outlet": record.get("media_name"),
            "source": record.get("source"),
            "title": title,
            "text": content,
            "location": location,
            "keyword_mentions": body_mentions + title_mentions,
            "date_imputed": status == "missing",
        }

    def process_member(
        self, archive: zipfile.ZipFile, name: str, state: str, year: int
    ) -> list[dict]:
        """Read one archive file and return the articles that pass the filters.

        Args:
            archive (zipfile.ZipFile): The opened 3DLNews2 archive.
            name (str): Path of the file inside the archive.
            state (str): State code of the file.
            year (int): Year of the file.

        Returns:
            list[dict]: Articles kept from this file.
        """
        kept = []
        try:
            for record in self.iter_records(archive, name):
                article = self.evaluate(record, state, year)
                if article is not None:
                    kept.append(article)
        except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as error:
            self.counts["bad_file"] += 1
            logger.warning("Could not fully read %s: %s", name, error)
        return kept

    def log_counts(self) -> None:
        """Log how many records were seen, kept, and rejected for each reason."""
        logger.info("Filter counts:")
        for reason, count in sorted(self.counts.items()):
            logger.info("  %-16s %d", reason, count)

    def run(self) -> pd.DataFrame:
        """Extract climate articles from every selected file in the archive.

        Returns:
            pd.DataFrame: One row per kept article, with ARTICLE_COLUMNS.
        """
        logger.info("Opening archive %s", self.config.zip_path)
        articles = []
        with zipfile.ZipFile(self.config.zip_path) as archive:
            members = self.select_members(archive)
            logger.info("Selected %d files to read", len(members))
            for name, state, year in tqdm(members, desc="Reading files", unit="file"):
                articles.extend(self.process_member(archive, name, state, year))
        self.log_counts()
        return pd.DataFrame(articles, columns=ARTICLE_COLUMNS)


def balance_eras(frame: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Randomly sample each era down to at most cap articles.

    Args:
        frame (pd.DataFrame): All extracted articles.
        cap (int): Maximum number of articles to keep per era.
        seed (int): Random seed for reproducible sampling.

    Returns:
        pd.DataFrame: The balanced set of articles.
    """
    if frame.empty:
        return frame.copy()
    groups = []
    for _, group in frame.groupby("era", sort=False):
        if len(group) > cap:
            group = group.sample(n=cap, random_state=seed)
        groups.append(group)
    return pd.concat(groups, ignore_index=True)


def summarize_eras(
    full: pd.DataFrame, balanced: pd.DataFrame, era_names: list[str]
) -> pd.DataFrame:
    """Build a per-era table of articles found, kept, and missing dates.

    Args:
        full (pd.DataFrame): All extracted articles.
        balanced (pd.DataFrame): Articles kept after balancing.
        era_names (list[str]): Era names in the order they should appear.

    Returns:
        pd.DataFrame: One row per era.
    """
    summary = pd.DataFrame(
        {
            "found": full.groupby("era").size(),
            "kept": balanced.groupby("era").size(),
            "share_date_imputed": full.groupby("era")["date_imputed"].mean(),
        }
    )
    summary = summary.reindex(era_names).fillna(0)
    summary["found"] = summary["found"].astype(int)
    summary["kept"] = summary["kept"].astype(int)
    summary["share_date_imputed"] = summary["share_date_imputed"].round(3)
    return summary.rename_axis("era").reset_index()


def save_outputs(
    full: pd.DataFrame,
    balanced: pd.DataFrame,
    summary: pd.DataFrame,
    counts: Counter,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the extracted datasets and summary tables to disk.

    Args:
        full (pd.DataFrame): All extracted articles.
        balanced (pd.DataFrame): Articles kept after balancing.
        summary (pd.DataFrame): Per-era summary table.
        counts (Counter): Filter counts from the extractor.
        output_dir (Path): Folder to write into.

    Returns:
        dict[str, Path]: Label and path of each file written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "full dataset": output_dir / "climate_articles_full.parquet",
        "balanced dataset": output_dir / "climate_articles.parquet",
        "era summary": output_dir / "era_summary.csv",
        "filter counts": output_dir / "filter_counts.csv",
    }
    full.to_parquet(paths["full dataset"], index=False)
    balanced.to_parquet(paths["balanced dataset"], index=False)
    summary.to_csv(paths["era summary"], index=False)
    counts_frame = pd.DataFrame(sorted(counts.items()), columns=["stage", "count"])
    counts_frame.to_csv(paths["filter counts"], index=False)
    return paths
