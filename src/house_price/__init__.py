"""Helpers for the house price prediction notebook (Ames housing data)."""

from .config import RANDOM_STATE, TARGET
from .data import clean, find_data_dir, find_project_dir, load_raw, prepare, remove_outliers
from .evaluation import (
    BlendRegressor,
    CVResult,
    blend_results,
    cross_validate_model,
    error_by_group,
    error_table,
    get_metrics,
    results_table,
    search_curve,
)
from .features import DomainImputer, SkewedLog1p, add_features
from .pipelines import column_groups, make_pipe, make_preprocessor
from .predict import load_model, predict_prices, save_model

__version__ = "0.2.0"

__all__ = [
    "RANDOM_STATE",
    "TARGET",
    "BlendRegressor",
    "CVResult",
    "DomainImputer",
    "SkewedLog1p",
    "add_features",
    "blend_results",
    "clean",
    "column_groups",
    "cross_validate_model",
    "error_by_group",
    "error_table",
    "find_data_dir",
    "find_project_dir",
    "get_metrics",
    "load_model",
    "load_raw",
    "make_pipe",
    "make_preprocessor",
    "predict_prices",
    "prepare",
    "remove_outliers",
    "results_table",
    "save_model",
    "search_curve",
]
