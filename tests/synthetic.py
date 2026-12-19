"""Make fake data with the same columns as the Ames housing data.

Used by the tests and by CI to run the whole notebook without the real (not committed) data.
The values are random, only the column names, types and categories are realistic.

    python tests/synthetic.py --out ci-data --rows 400
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_PATH = Path(__file__).with_name("ames_schema.json")


def load_schema() -> list[dict]:
    return json.loads(SCHEMA_PATH.read_text())["columns"]


def make_synthetic(n_rows: int = 300, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for col in load_schema():
        name = col["name"]
        if name == "SalePrice":
            continue
        if col["kind"] == "cat":
            values = rng.choice(col["values"], size=n_rows).astype(object)
        else:
            low, mid, high = col["min"], col["median"], col["max"]
            mid = min(max(mid, low), high)
            if high > low:
                values = rng.triangular(low, mid, high, size=n_rows)
            else:
                values = np.full(n_rows, low)
            if col["kind"] == "int":
                values = np.round(values)
        if col["missing"] > 0:
            values = pd.Series(values, dtype=object if col["kind"] == "cat" else float)
            values[rng.random(n_rows) < col["missing"]] = np.nan
        data[name] = values
    df = pd.DataFrame(data)
    df["Order"] = np.arange(1, n_rows + 1)
    df["PID"] = rng.integers(500_000_000, 999_999_999, size=n_rows)
    df["Gr Liv Area"] = df["Gr Liv Area"].clip(upper=3900)  # keep rows below the outlier cut
    if with_target:
        price = (
            20_000
            + 60 * df["Gr Liv Area"]
            + 12_000 * df["Overall Qual"]
            + 30 * df["Total Bsmt SF"].fillna(0)
        )
        df["SalePrice"] = np.round(price * rng.lognormal(0, 0.1, size=n_rows))
    return df


def write_dataset(out_dir: Path, n_rows: int = 400, seed: int = 0) -> Path:
    """Write train.csv (with SalePrice) and test.csv (without) to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_synthetic(n_rows, seed).to_csv(out_dir / "train.csv", index=False)
    test = make_synthetic(max(n_rows // 3, 10), seed + 1, with_target=False)
    test.to_csv(out_dir / "test.csv", index=False)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("Wrote synthetic data to", write_dataset(args.out, args.rows, args.seed))
