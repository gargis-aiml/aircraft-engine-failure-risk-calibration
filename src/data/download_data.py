"""
Acquire and validate the NASA C-MAPSS turbofan degradation data.

The project tree already contains the raw FD001-FD004 text files. This module
therefore checks the local data first and does not download anything unless
the caller explicitly supplies a source URL.

If a URL is supplied, it must point to a ZIP archive containing the standard
C-MAPSS files (train_FD001.txt, test_FD001.txt, RUL_FD001.txt, etc.).
"""
from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen

LOGGER = logging.getLogger(__name__)
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
REQUIRED_SUFFIXES = ("train", "test", "RUL")


def find_project_root(start: Path | None = None) -> Path:
    """Find the project root by locating the data/raw directory."""
    start = (start or Path.cwd()).resolve()
    candidates = (start, *start.parents)
    for candidate in candidates:
        if (candidate / "data" / "raw").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find a project root above {start} containing data/raw."
    )


def locate_data_directory(raw_dir: Path) -> Path:
    """Support both data/raw/*.txt and data/raw/CMAPSSData/*.txt layouts."""
    nested = raw_dir / "CMAPSSData"
    if nested.is_dir():
        return nested
    return raw_dir


def missing_cmapss_files(data_dir: Path,
                         subsets: Iterable[str] = SUBSETS) -> list[Path]:
    """Return expected raw files that are absent."""
    return [
        data_dir / f"{kind}_{subset}.txt"
        for subset in subsets
        for kind in REQUIRED_SUFFIXES
        if not (data_dir / f"{kind}_{subset}.txt").is_file()
    ]


def download_and_extract(url: str, raw_dir: Path) -> Path:
    """
    Download a user-supplied ZIP URL and safely extract it under data/raw.

    No default URL is hard-coded: callers should use a trusted NASA-hosted
    source and verify its provenance before running this function.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "cmapss_download.zip"
    LOGGER.info("Downloading C-MAPSS archive from %s", url)

    with urlopen(url, timeout=60) as response, archive_path.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)

    if not zipfile.is_zipfile(archive_path):
        archive_path.unlink(missing_ok=True)
        raise ValueError("The supplied URL did not return a valid ZIP archive.")

    # Prevent archive path traversal.
    with zipfile.ZipFile(archive_path) as archive:
        base = raw_dir.resolve()
        for member in archive.infolist():
            destination = (raw_dir / member.filename).resolve()
            if destination != base and base not in destination.parents:
                raise ValueError(f"Unsafe archive member path: {member.filename}")
        archive.extractall(raw_dir)

    LOGGER.info("Extracted archive to %s", raw_dir)
    return locate_data_directory(raw_dir)


def ensure_cmapss_data(
    project_root: Path | None = None,
    download_url: str | None = None,
    subsets: Iterable[str] = SUBSETS,
) -> Path:
    """
    Check local C-MAPSS files; optionally download/extract a supplied ZIP URL.

    Returns the directory containing the raw text files.
    """
    project_root = (project_root or find_project_root()).resolve()
    raw_dir = project_root / "data" / "raw"
    data_dir = locate_data_directory(raw_dir)
    missing = missing_cmapss_files(data_dir, subsets)

    if missing and download_url:
        data_dir = download_and_extract(download_url, raw_dir)
        missing = missing_cmapss_files(data_dir, subsets)

    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "C-MAPSS data is incomplete. Missing files:\n"
            f"{missing_text}\n"
            "Place the standard files in data/raw (or data/raw/CMAPSSData), "
            "or pass a trusted ZIP URL to ensure_cmapss_data()."
        )

    LOGGER.info("C-MAPSS raw data is available in %s", data_dir)
    return data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default=None,
        help="Optional trusted URL to a ZIP archive containing C-MAPSS files."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data_dir = ensure_cmapss_data(download_url=args.url)
    print(f"C-MAPSS data ready: {data_dir}")


if __name__ == "__main__":
    main()
