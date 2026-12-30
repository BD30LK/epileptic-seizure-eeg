"""Download and verify the public EEG seizure-recognition dataset.

Usage (from the repository root)::

    python -m src.download_data

The Kaggle endpoint used here serves the public archive without a login at the
time of writing.  If it becomes unavailable, download the CSV manually from
the Kaggle page (or the UCI repository) and place it in ``data/raw`` with the
exact filename shown in ``config.CSV_FILENAME``.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .config import (
    CSV_FILENAME,
    DATA_RAW,
    DATA_URL,
    EXPECTED_CSV_SHA256,
    EXPECTED_ZIP_SHA256,
    KAGGLE_PAGE,
    UCI_PAGE,
    ZIP_FILENAME,
    ensure_directories,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open(
        "wb"
    ) as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def fetch_dataset(force: bool = False) -> Path:
    """Fetch, extract and verify the dataset; return the CSV path."""
    ensure_directories()
    csv_path = DATA_RAW / CSV_FILENAME
    zip_path = DATA_RAW / ZIP_FILENAME

    if csv_path.exists() and not force:
        if _sha256(csv_path) == EXPECTED_CSV_SHA256:
            print(f"Dataset already present and verified: {csv_path}")
            return csv_path

    if force or not zip_path.exists():
        print(f"Downloading {DATA_URL} ...")
        try:
            _download(DATA_URL, zip_path)
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"Download failed with HTTP {error.code}. Please download the CSV "
                f"manually from {KAGGLE_PAGE} or {UCI_PAGE} and place it at {csv_path}."
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Download failed: {error.reason}. Please download the CSV manually "
                f"from {KAGGLE_PAGE} and place it at {csv_path}."
            ) from error

    archive_hash = _sha256(zip_path)
    if archive_hash != EXPECTED_ZIP_SHA256:
        print(
            "Warning: the ZIP checksum differs from the one recorded for this "
            "project. The CSV checksum below is the authoritative check."
        )

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if CSV_FILENAME not in names:
            raise RuntimeError(
                f"Expected {CSV_FILENAME!r} in the archive, found {names}."
            )
        archive.extract(CSV_FILENAME, path=DATA_RAW)

    observed = _sha256(csv_path)
    if observed != EXPECTED_CSV_SHA256:
        raise RuntimeError(
            f"CSV SHA256 mismatch: expected {EXPECTED_CSV_SHA256}, got {observed}. "
            "The download may be incomplete or the Kaggle release may have changed."
        )
    print(f"Dataset ready and verified: {csv_path}")
    return csv_path


def main() -> None:
    fetch_dataset()


if __name__ == "__main__":
    main()
