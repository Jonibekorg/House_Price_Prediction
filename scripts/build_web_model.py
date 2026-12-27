"""Train the Ridge model for the web page and write web/model.js.

    python scripts/build_web_model.py path/to/AmesHousing.csv

The input is the public Ames data (2,930 sales). A random 733 houses are held out, Ridge is tuned
on the other 2,197 with 5-fold cross-validation, and every number on the page comes from the
held-out houses. The fitted pipeline is exported as plain numbers so the page can run it exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from house_price import make_pipe, make_preprocessor, remove_outliers
from house_price.config import ORDINAL_ORDERS, OUTLIER_GR_LIV_AREA, RANDOM_STATE, TARGET
from house_price.data import prepare
from house_price.pipelines import column_groups

ALPHAS = [1, 3, 10, 30, 100, 300]
SHOWN_HOUSES = 60


def export_pipeline(pipe, X: pd.DataFrame) -> dict:
    """Numbers the browser needs: how each column is transformed and what it adds to log(price)."""
    groups = column_groups(X)
    prep, coef = pipe.named_steps["prep"], pipe.named_steps["model"].coef_
    num, ordi, nom = (prep.named_transformers_[k] for k in ("num", "ord", "nom"))
    out, at = {"num": {}, "ord": {}, "nom": {}}, 0
    for i, col in enumerate(groups.numeric):
        fill, log, scale = num.named_steps["fill"], num.named_steps["log"], num.named_steps["scale"]
        out["num"][col] = [
            float(fill.statistics_[i]),
            int(log.log_columns_[i]),
            float(scale.mean_[i]),
            float(scale.scale_[i]),
            float(coef[at + i]),
        ]
    at += len(groups.numeric)
    for i, col in enumerate(groups.ordinal):
        scale = ordi.named_steps["scale"]
        out["ord"][col] = [
            ORDINAL_ORDERS[col],
            float(ordi.named_steps["fill"].statistics_[i]),
            float(scale.mean_[i]),
            float(scale.scale_[i]),
            float(coef[at + i]),
        ]
    at += len(groups.ordinal)
    for col, cats in zip(groups.nominal, nom.categories_, strict=True):
        share = X[col].value_counts(normalize=True)
        out["nom"][col] = {
            str(c): [float(coef[at + j]), float(share.get(c, 0))] for j, c in enumerate(cats)
        }
        at += len(cats)
    assert at == len(coef)
    out["intercept"] = float(pipe.named_steps["model"].intercept_)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    raw = pd.read_csv(parser.parse_args().csv, dtype={"PID": str})
    train_raw, test_raw = train_test_split(raw, test_size=733, random_state=RANDOM_STATE)
    train_raw = remove_outliers(train_raw)
    X, y = prepare(train_raw.drop(columns=TARGET)), np.log1p(train_raw[TARGET].to_numpy())
    X_test, y_test = prepare(test_raw.drop(columns=TARGET)), test_raw[TARGET].to_numpy(dtype=float)

    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_pipe(make_preprocessor(X), Ridge()),
        {"model__alpha": ALPHAS},
        cv=folds,
        scoring="neg_root_mean_squared_error",
    ).fit(X, y)
    pipe = search.best_estimator_
    pred = np.expm1(pipe.predict(X_test[X.columns]))
    off = np.abs(pred / y_test - 1)
    usual = (X_test["Gr Liv Area"] < OUTLIER_GR_LIV_AREA).to_numpy()
    stats = {
        "alpha": search.best_params_["model__alpha"],
        "cvLogRmse": round(-float(search.best_score_), 4),
        "mae": round(mean_absolute_error(y_test, pred)),
        "r2": round(r2_score(y_test, pred), 3),
        "big": int((~usual).sum()),
        "r2Usual": round(r2_score(y_test[usual], pred[usual]), 3),
        "medianOff": round(float(np.median(off)), 4),
        "within10": round(float((off <= 0.10).mean()), 3),
        "baselineMae": round(mean_absolute_error(y_test, np.full(len(y_test), y_test.mean()))),
        "train": len(X),
        "test": len(X_test),
    }
    # The pipeline fills unknown values from the training data; do it here so the page need not.
    filled = pipe.named_steps["impute"].transform(X_test[X.columns]).reset_index(drop=True)
    normal = filled.index[
        (filled["Sale Condition"] == "Normal") & filled["Bldg Type"].eq("1Fam")
    ].to_numpy()
    shown = np.random.default_rng(RANDOM_STATE).choice(normal, SHOWN_HOUSES, replace=False)
    model = {
        "stats": stats,
        **export_pipeline(pipe, pipe.named_steps["impute"].transform(X)),
        "pairs": [
            [round(a / 1000, 1), round(float(p) / 1000, 1)]
            for a, p in zip(y_test, pred, strict=True)
        ],
        "columns": list(filled.columns),
        "houses": [
            {
                "row": json.loads(filled.loc[[i]].to_json(orient="values"))[0],
                "sold": int(y_test[i]),
                "check": round(float(pred[i])),
            }
            for i in shown
        ],
    }
    path = Path(__file__).resolve().parents[1] / "web" / "model.js"
    text = json.dumps(model, separators=(",", ":"))
    path.write_text(f"// Written by scripts/build_web_model.py\nwindow.MODEL={text};\n")
    print(stats, path.stat().st_size)


if __name__ == "__main__":
    main()
