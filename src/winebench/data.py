"""Dataset acquisition and loading.

The original analysis read a hand-combined ``wine quality combined.xlsx``.
That file is the two public UCI *Wine Quality* CSVs (Cortez et al., 2009)
stacked **white first, then red**, with a ``category`` column added.  We rebuild
it byte-for-byte from the public source so the original train/test split - and
therefore the original Random Forest accuracy - reproduces exactly.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import polars as pl

UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality"

# SHA-256 of the files as published by UCI. A mismatch means the source changed
# and results would no longer be comparable.
RAW_FILES: dict[str, str] = {
    "white": "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836",
    "red": "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
}

PHYSICOCHEMICAL = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TARGET = "quality"
CATEGORY = "category"
QUALITY_LEVELS = list(range(3, 10))  # 3..9, every score present in the data


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_path(data_dir: Path, colour: str) -> Path:
    return Path(data_dir) / f"winequality-{colour}.csv"


def ensure_raw(data_dir: Path | str = "data/raw", download: bool = True) -> dict[str, Path]:
    """Make sure both raw CSVs exist locally and match the published checksums."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for colour, expected in RAW_FILES.items():
        path = raw_path(data_dir, colour)
        if not path.exists():
            if not download:
                raise FileNotFoundError(path)
            url = f"{UCI_BASE}/{path.name}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URL
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"{path} checksum mismatch: {actual} != {expected}")
        paths[colour] = path
    return paths


def _read(path: Path, colour: str) -> pl.DataFrame:
    df = pl.read_csv(path, separator=";", infer_schema_length=None)
    return df.with_columns(
        pl.col(PHYSICOCHEMICAL).cast(pl.Float64),
        pl.col(TARGET).cast(pl.Int64),
        pl.lit(colour).alias(CATEGORY),
    )


def load_combined(data_dir: Path | str = "data/raw") -> pl.DataFrame:
    """Return the 6,497-row combined table in the original notebook's row order."""
    paths = ensure_raw(data_dir)
    return pl.concat([_read(paths["white"], "white"), _read(paths["red"], "red")])
