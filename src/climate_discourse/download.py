"""Download the processed climate dataset from Google Drive."""

import logging
from pathlib import Path

import gdown

from climate_discourse.config import ExtractionConfig

logger = logging.getLogger(__name__)


def fetch_processed(config: ExtractionConfig) -> Path:
    """Download the balanced climate dataset into the output folder.

    Args:
        config (ExtractionConfig): Settings containing the Drive file id.

    Returns:
        Path: Location of the downloaded file.

    Raises:
        ValueError: If no Drive file id is configured or the download fails.
    """
    if not config.drive_file_id:
        raise ValueError("Set drive_file_id in config/extraction.yaml before fetching")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / "climate_articles.parquet"
    url = f"https://drive.google.com/uc?id={config.drive_file_id}"
    logger.info("Downloading processed dataset to %s", output_path)
    result = gdown.download(url=url, output=str(output_path), quiet=False)
    if result is None:
        raise ValueError(
            "Download failed; check that the Drive file is shared publicly"
        )
    return output_path
