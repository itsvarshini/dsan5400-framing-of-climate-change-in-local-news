"""Load and represent the settings for the climate discourse pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Era:
    """A named span of consecutive years used to group articles.

    Attributes:
        name (str): Short label for the era.
        start (int): First year of the era, inclusive.
        end (int): Last year of the era, inclusive.
    """

    name: str
    start: int
    end: int

    def contains(self, year: int) -> bool:
        """Check whether a year falls inside this era.

        Args:
            year (int): The year to check.

        Returns:
            bool: True if the year is between start and end, inclusive.
        """
        return self.start <= year <= self.end


@dataclass
class ExtractionConfig:
    """Settings that control how climate articles are extracted.

    Attributes:
        zip_path (Path): Location of the 3DLNews2 zip archive.
        output_dir (Path): Folder where processed files and logs are written.
        media_folder (str): Media-type folder inside the archive to read.
        keywords (list[str]): Climate terms used to identify relevant articles.
        min_keyword_mentions (int): Body mentions needed when the title has none.
        min_words (int): Minimum number of words in an article body.
        fingerprint_chars (int): Characters compared to detect duplicate texts.
        era_cap (int): Maximum number of articles kept per era.
        seed (int): Random seed used when sampling.
        eras (list[Era]): The eras to extract.
        states (list[str] | None): Optional subset of state codes; None means all.
        drive_file_id (str | None): Google Drive id of the processed dataset.
    """

    zip_path: Path
    output_dir: Path
    media_folder: str
    keywords: list[str]
    min_keyword_mentions: int
    min_words: int
    fingerprint_chars: int
    era_cap: int
    seed: int
    eras: list[Era] = field(default_factory=list)
    states: list[str] | None = None
    drive_file_id: str | None = None

    def __post_init__(self) -> None:
        """Normalize paths and keywords after initialization."""
        self.zip_path = Path(self.zip_path)
        self.output_dir = Path(self.output_dir)
        self.keywords = [keyword.lower() for keyword in self.keywords]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExtractionConfig":
        """Build a configuration from a YAML file.

        Args:
            path (str | Path): Path to the YAML configuration file.

        Returns:
            ExtractionConfig: The loaded configuration.
        """
        with open(path, encoding="utf-8") as fp:
            raw = yaml.safe_load(fp)
        raw["eras"] = [Era(**era) for era in raw["eras"]]
        return cls(**raw)

    @property
    def years(self) -> set[int]:
        """Return every year covered by the configured eras.

        Returns:
            set[int]: All years inside any era.
        """
        return {year for era in self.eras for year in range(era.start, era.end + 1)}

    def era_for_year(self, year: int) -> str | None:
        """Find the name of the era containing a year.

        Args:
            year (int): The year to look up.

        Returns:
            str | None: The era name, or None if no era contains the year.
        """
        for era in self.eras:
            if era.contains(year):
                return era.name
        return None
