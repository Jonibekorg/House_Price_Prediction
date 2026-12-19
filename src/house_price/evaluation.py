"""Cross-validation, metrics, blending and result tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils.validation import check_is_fitted

METRICS = ["log_RMSE", "RMSE_$", "MAE_$", "R2"]


def get_metrics(y_true_log, y_pred_log) -> dict[str, float]:
    """Score predictions made on the log scale, both in log units and in dollars."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return {
        "log_RMSE": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "RMSE_$": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE_$": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


@dataclass(repr=False)
class CVResult:
    """Everything one cross-validation run produced, so nothing has to be refitted later."""

    name: str
    model: object  # the unfitted estimator, used to train the final model
    folds: list[tuple[np.ndarray, np.ndarray]]
    train_scores: pd.DataFrame  # one row per fold
    val_scores: pd.DataFrame  # one row per fold
    oof_pred: np.ndarray  # out-of-fold prediction for every training row (log scale)
    train_preds: list[np.ndarray]  # per fold: predictions for that fold's training rows
    first_fold_model: object = None  # fitted on the training rows of fold 1
    search_results: list[pd.DataFrame] = field(default_factory=list)  # inner search per fold
    best_params: list[dict] = field(default_factory=list)  # parameters chosen in each fold

    def __repr__(self) -> str:
        val = self.val_scores["log_RMSE"]
        return f"CVResult({self.name!r}: val log RMSE {val.mean():.4f}, std {val.std():.4f})"

    def summary(self) -> dict:
        row = {"Model": self.name}
        for metric in METRICS:
            row["Train " + metric] = self.train_scores[metric].mean()
            row["Val " + metric] = self.val_scores[metric].mean()
        row["Val log_RMSE std"] = self.val_scores["log_RMSE"].std()
        return row


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, folds, name: str = "") -> CVResult:
    """Fit a fresh copy of ``model`` on every fold and keep scores and predictions.

    If ``model`` is a GridSearchCV / RandomizedSearchCV, the search runs inside each fold
    (nested cross-validation), so the validation score of a tuned model stays honest.
    """
    folds = [(np.asarray(tr), np.asarray(va)) for tr, va in folds]
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    oof = np.full(len(y), np.nan)
    train_scores, val_scores, train_preds = [], [], []
    search_results, best_params, first = [], [], None
    for i, (train_idx, val_idx) in enumerate(folds):
        m = clone(model)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred_train = m.predict(X.iloc[train_idx])
        pred_val = m.predict(X.iloc[val_idx])
        oof[val_idx] = pred_val
        train_preds.append(pred_train)
        train_scores.append(get_metrics(y.iloc[train_idx], pred_train))
        val_scores.append(get_metrics(y.iloc[val_idx], pred_val))
        if hasattr(m, "cv_results_"):
            search_results.append(pd.DataFrame(m.cv_results_).assign(outer_fold=i))
            best_params.append(m.best_params_)
        if i == 0:
            first = m
    return CVResult(
        name=name,
        model=model,
        folds=folds,
        train_scores=pd.DataFrame(train_scores),
        val_scores=pd.DataFrame(val_scores),
        oof_pred=oof,
        train_preds=train_preds,
        first_fold_model=first,
        search_results=search_results,
        best_params=best_params,
    )


class BlendRegressor(RegressorMixin, BaseEstimator):
    """Average the predictions of several models (each is a full pipeline)."""

    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y):
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        return np.mean([est.predict(X) for est in self.estimators_], axis=0)

    @classmethod
    def from_fitted(cls, named_fitted):
        """Build a blend from models that are already fitted (no refitting)."""
        blend = cls(named_fitted)
        blend.estimators_ = [est for _, est in named_fitted]
        return blend


def blend_results(members: list[CVResult], y: pd.Series, name: str) -> CVResult:
    """Score the average of several models using their cached fold predictions.

    No model is refitted: every member already has out-of-fold predictions on the same folds.
    """
    folds = members[0].folds
    for member in members[1:]:
        same = all(np.array_equal(a[1], b[1]) for a, b in zip(folds, member.folds, strict=True))
        if not same:
            raise ValueError("all members must be cross-validated on the same folds")
    y = np.asarray(y, dtype=float)
    oof = np.mean([m.oof_pred for m in members], axis=0)
    train_preds = [np.mean([m.train_preds[k] for m in members], axis=0) for k in range(len(folds))]
    train_scores = [get_metrics(y[tr], p) for (tr, _), p in zip(folds, train_preds, strict=True)]
    val_scores = [get_metrics(y[va], oof[va]) for _, va in folds]
    model = BlendRegressor([(m.name, m.model) for m in members])
    first = BlendRegressor.from_fitted([(m.name, m.first_fold_model) for m in members])
    return CVResult(
        name=name,
        model=model,
        folds=folds,
        train_scores=pd.DataFrame(train_scores),
        val_scores=pd.DataFrame(val_scores),
        oof_pred=oof,
        train_preds=train_preds,
        first_fold_model=first,
    )


def results_table(results) -> pd.DataFrame:
    """One row per model, best (lowest validation log RMSE) first."""
    results = results.values() if isinstance(results, dict) else results
    table = pd.DataFrame([r.summary() for r in results]).set_index("Model")
    table["Gap (val - train)"] = table["Val log_RMSE"] - table["Train log_RMSE"]
    return table.sort_values("Val log_RMSE")


def search_curve(result: CVResult, param: str) -> pd.DataFrame:
    """Average the inner search scores over the outer folds, per value of ``param``.

    The searches must use scoring="neg_root_mean_squared_error" (log RMSE on y = log price).
    """
    if not result.search_results:
        raise ValueError(f"{result.name} was not cross-validated with a search")
    all_runs = pd.concat(result.search_results, ignore_index=True)
    col = "param_" + param
    all_runs[col] = all_runs[col].astype(float)
    curve = pd.DataFrame({"validation": -all_runs.groupby(col)["mean_test_score"].mean()})
    if "mean_train_score" in all_runs:
        curve["train"] = -all_runs.groupby(col)["mean_train_score"].mean()
    curve.index.name = param
    return curve


def error_table(oof_pred_log, y_log, info: pd.DataFrame) -> pd.DataFrame:
    """Per-house real price, predicted price and percentage error."""
    errors = info.copy()
    errors["Real"] = np.expm1(np.asarray(y_log, dtype=float))
    errors["Predicted"] = np.expm1(np.asarray(oof_pred_log, dtype=float))
    errors["Error %"] = (errors["Predicted"] - errors["Real"]) / errors["Real"] * 100
    errors["Abs error %"] = errors["Error %"].abs()
    return errors


def error_by_group(errors: pd.DataFrame, column: str, min_houses: int = 1) -> pd.DataFrame:
    """Average error per group (e.g. per Sale Condition), worst group first.

    Groups with fewer than ``min_houses`` houses are left out (their average is mostly noise).
    """
    grouped = errors.groupby(column).agg(
        Houses=("Abs error %", "size"),
        **{"Mean abs error %": ("Abs error %", "mean")},
        **{"Median abs error %": ("Abs error %", "median")},
        **{"Mean error % (bias)": ("Error %", "mean")},
    )
    grouped = grouped[grouped["Houses"] >= min_houses]
    return grouped.sort_values("Mean abs error %", ascending=False)
