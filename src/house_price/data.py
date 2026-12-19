"""Finding, loading and cleaning the data.

Everything here is stateless: the same function is applied to train.csv and test.csv and
learns nothing from the data. Values that must be learned (medians, most common values)
are learned inside the model pipeline instead, see ``features.DomainImputer``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

from .config import (
    CATEGORICAL_NUMBER_COLS,
    ID_COLS,
    OUTLIER_GR_LIV_AREA,
    TEXT_COLS,
    ZERO_FILL_COLS,
)
from .features import add_features

DATA_DIR_ENV = "HOUSE_PRICE_DATA_DIR"
DATA_FILES = ("train.csv", "test.csv")


def find_project_dir(start: Path | None = None) -> Path:
    """Return the repository root (the folder with pyproject.toml), or the current folder."""
    start = Path.cwd() if start is None else Path(start)
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").is_file() and (folder / "src" / "house_price").is_dir():
            return folder
    return start


def find_data_dir(filenames: tuple[str, ...] = DATA_FILES) -> Path | None:
    """Find the folder that holds train.csv and test.csv.

    Looks in $HOUSE_PRICE_DATA_DIR, the current folder, ./data and <project>/data.
    Returns None when no folder has all the files.
    """
    candidates = []
    if os.environ.get(DATA_DIR_ENV):
        candidates.append(Path(os.environ[DATA_DIR_ENV]))
    cwd = Path.cwd()
    candidates += [cwd, cwd / "data", find_project_dir(cwd) / "data"]
    for folder in candidates:
        if all((folder / name).is_file() for name in filenames):
            return folder
    return None


def load_raw(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read train.csv and test.csv from ``data_dir``."""
    data_dir = Path(data_dir)
    return pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")


def remove_outliers(train: pd.DataFrame) -> pd.DataFrame:
    """Drop the very large houses from the training data (never from test data)."""
    keep = train["Gr Liv Area"] < OUTLIER_GR_LIV_AREA
    return train[keep].reset_index(drop=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ID columns, fix data types and fill the NAs that mean "the house has none"."""
    df = df.drop(columns=ID_COLS, errors="ignore").copy()

    for col in CATEGORICAL_NUMBER_COLS:
        if col in df:
            codes = pd.to_numeric(df[col], errors="coerce")
            df[col] = codes.map(lambda v: "None" if pd.isna(v) else str(int(v)))

    text_cols = [c for c in df.columns if c in TEXT_COLS or not is_numeric_dtype(df[c])]
    text_cols = [c for c in text_cols if c not in CATEGORICAL_NUMBER_COLS]
    df[text_cols] = df[text_cols].astype(object).fillna("None").astype(str)

    zero_cols = [c for c in ZERO_FILL_COLS if c in df]
    df[zero_cols] = df[zero_cols].fillna(0)
    # Lot Frontage is really unknown, so it is filled inside the pipeline (DomainImputer).
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the data and add the engineered features (used for train and test)."""
    return add_features(clean(df))
