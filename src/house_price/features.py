"""Feature engineering and the custom transformers used in the pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add combined features. Returns a new DataFrame, so it is safe to run twice."""
    df = df.copy()
    df["TotalSF"] = df["Total Bsmt SF"] + df["1st Flr SF"] + df["2nd Flr SF"]
    # One house was remodeled after it was sold, so ages are clipped at 0.
    df["HouseAge"] = (df["Yr Sold"] - df["Year Built"]).clip(lower=0)
    df["RemodAge"] = (df["Yr Sold"] - df["Year Remod/Add"]).clip(lower=0)
    df["TotalBath"] = (
        df["Full Bath"] + 0.5 * df["Half Bath"] + df["Bsmt Full Bath"] + 0.5 * df["Bsmt Half Bath"]
    )
    porch_cols = ["Wood Deck SF", "Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch"]
    df["TotalPorchSF"] = df[porch_cols].sum(axis=1)
    df["HasGarage"] = (df["Garage Area"] > 0).astype(int)
    # Garage Yr Blt is missing for houses without a garage and is close to Year Built.
    return df.drop(columns=["Garage Yr Blt"], errors="ignore")


class DomainImputer(BaseEstimator, TransformerMixin):
    """Fill values that need numbers learned from the training data.

    * Lot Frontage: median of the house's neighborhood (overall median as a fallback).
    * Mas Vnr Type: houses marked "None" that do have a veneer area get the most common type.

    It is the first step of every pipeline, so it only learns from the training folds.
    """

    def __init__(
        self,
        frontage_col: str = "Lot Frontage",
        group_col: str = "Neighborhood",
        veneer_type_col: str = "Mas Vnr Type",
        veneer_area_col: str = "Mas Vnr Area",
    ):
        self.frontage_col = frontage_col
        self.group_col = group_col
        self.veneer_type_col = veneer_type_col
        self.veneer_area_col = veneer_area_col

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DomainImputer needs a pandas DataFrame")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        self.frontage_by_group_ = pd.Series(dtype=float)
        self.frontage_median_ = np.nan
        if self.frontage_col in X:
            self.frontage_median_ = X[self.frontage_col].median()
            if self.group_col in X:
                self.frontage_by_group_ = X.groupby(self.group_col)[self.frontage_col].median()

        self.veneer_type_ = "None"
        if self.veneer_type_col in X:
            types = X.loc[X[self.veneer_type_col] != "None", self.veneer_type_col]
            if len(types):
                self.veneer_type_ = types.mode().iloc[0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "frontage_by_group_")
        X = X.copy()
        if self.frontage_col in X:
            if self.group_col in X:
                group_median = X[self.group_col].map(self.frontage_by_group_).astype(float)
                X[self.frontage_col] = X[self.frontage_col].fillna(group_median)
            X[self.frontage_col] = X[self.frontage_col].fillna(self.frontage_median_)
        if self.veneer_type_col in X and self.veneer_area_col in X:
            wrong = (X[self.veneer_type_col] == "None") & (X[self.veneer_area_col] > 0)
            X.loc[wrong, self.veneer_type_col] = self.veneer_type_
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


class SkewedLog1p(BaseEstimator, TransformerMixin):
    """Apply log(1 + x) to the columns that are strongly right-skewed in the training data.

    Linear models fit better when big values (like a huge lot) are not far away from the rest.
    Only columns with skew above ``threshold`` and no negative values are changed.
    """

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        skew = pd.DataFrame(X).skew().to_numpy()
        no_negatives = np.nanmin(X, axis=0) >= 0 if len(X) else np.ones(X.shape[1], bool)
        self.log_columns_ = (skew > self.threshold) & no_negatives
        return self

    def transform(self, X):
        check_is_fitted(self, "log_columns_")
        X = np.array(X, dtype=float, copy=True)
        cols = self.log_columns_
        X[:, cols] = np.log1p(np.clip(X[:, cols], 0, None))
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "log_columns_")
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)
