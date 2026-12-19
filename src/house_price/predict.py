"""Save, load and use a trained model.

Command line, after the notebook has saved ``outputs/final_model.joblib``::

    python -m house_price.predict --input data/test.csv --output outputs/submission.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import find_project_dir, prepare

DEFAULT_MODEL = Path("outputs") / "final_model.joblib"
ID_COL = "Order"


def save_model(model, columns, path, name: str = "") -> Path:
    """Save a fitted pipeline together with the input columns it expects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "columns": list(columns),
        "name": name,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, path)
    return path


def load_model(path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        print(
            f"Warning: model saved with scikit-learn {bundle.get('sklearn_version')}, "
            f"running {sklearn.__version__}."
        )
    return bundle


def predict_prices(bundle: dict, raw: pd.DataFrame) -> np.ndarray:
    """Predict sale prices in dollars for raw rows (same columns as test.csv)."""
    X = prepare(raw)
    missing = [c for c in bundle["columns"] if c not in X.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    return np.expm1(bundle["model"].predict(X[bundle["columns"]]))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Predict house prices with a saved model.")
    parser.add_argument("--model", type=Path, default=None, help=f"default: {DEFAULT_MODEL}")
    parser.add_argument("--input", type=Path, required=True, help="CSV with test.csv columns")
    parser.add_argument("--output", type=Path, required=True, help="where to write predictions")
    args = parser.parse_args(argv)

    model_path = args.model or find_project_dir() / DEFAULT_MODEL
    bundle = load_model(model_path)
    raw = pd.read_csv(args.input)
    prices = predict_prices(bundle, raw)
    ids = raw[ID_COL] if ID_COL in raw else pd.Series(range(len(raw)), name=ID_COL)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: ids, "SalePrice": prices}).to_csv(args.output, index=False)
    print(f"Wrote {len(prices)} predictions with {bundle.get('name') or 'model'} to {args.output}")


if __name__ == "__main__":
    main()
