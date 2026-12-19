"""Preprocessing 'recipes' (ColumnTransformer) and model pipelines.

Every pipeline starts with DomainImputer and is cloned and fitted per fold, so nothing is
learned from validation or test rows (no data leakage).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

from .config import ORDINAL_ORDERS, POLY_COLS
from .features import DomainImputer, SkewedLog1p


@dataclass
class ColumnGroups:
    numeric: list[str]
    ordinal: list[str]
    nominal: list[str]


def column_groups(X: pd.DataFrame) -> ColumnGroups:
    """Split the columns into numbers, ordered categories and unordered categories."""
    numeric = [c for c in X.columns if is_numeric_dtype(X[c])]
    ordinal = [c for c in ORDINAL_ORDERS if c in X.columns and c not in numeric]
    nominal = [c for c in X.columns if c not in numeric and c not in ordinal]
    return ColumnGroups(numeric, ordinal, nominal)


def _ordinal_encoder(cols: list[str]) -> OrdinalEncoder:
    # A value never seen in training becomes NaN and is then filled with the median.
    return OrdinalEncoder(
        categories=[ORDINAL_ORDERS[c] for c in cols],
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
    )


def _onehot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _scaled_numeric() -> Pipeline:
    return Pipeline(
        [
            ("fill", SimpleImputer(strategy="median")),
            ("log", SkewedLog1p()),
            ("scale", StandardScaler()),
        ]
    )


def make_preprocessor(
    X: pd.DataFrame, kind: str = "scaled", poly_degree: int | None = None
) -> ColumnTransformer:
    """Build the recipe that turns every column into numbers.

    kind="scaled": for linear models (log of skewed columns + scaling).
    kind="tree":   for tree models (no scaling needed).
    poly_degree:   with kind="scaled", add powers and products of POLY_COLS.
    """
    groups = column_groups(X)
    if kind == "tree":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median"), groups.numeric),
                (
                    "ord",
                    Pipeline(
                        [
                            ("enc", _ordinal_encoder(groups.ordinal)),
                            ("fill", SimpleImputer(strategy="median")),
                        ]
                    ),
                    groups.ordinal,
                ),
                ("nom", _onehot(), groups.nominal),
            ]
        )
    if kind != "scaled":
        raise ValueError(f"kind must be 'scaled' or 'tree', not {kind!r}")

    numeric = groups.numeric
    transformers = []
    if poly_degree is not None:
        poly_cols = [c for c in POLY_COLS if c in numeric]
        numeric = [c for c in numeric if c not in poly_cols]
        poly = Pipeline(
            [
                ("fill", SimpleImputer(strategy="median")),
                ("log", SkewedLog1p()),
                ("scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
                ("scale2", StandardScaler()),
            ]
        )
        transformers.append(("poly", poly, poly_cols))
    ordinal = Pipeline(
        [
            ("enc", _ordinal_encoder(groups.ordinal)),
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    transformers += [
        ("num", _scaled_numeric(), numeric),
        ("ord", ordinal, groups.ordinal),
        ("nom", _onehot(), groups.nominal),
    ]
    return ColumnTransformer(transformers)


def make_pipe(prep: ColumnTransformer, model) -> Pipeline:
    """Full pipeline: learned imputation -> preprocessing recipe -> model."""
    return Pipeline([("impute", DomainImputer()), ("prep", prep), ("model", model)])
