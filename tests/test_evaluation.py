import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold

from house_price import (
    BlendRegressor,
    blend_results,
    cross_validate_model,
    error_by_group,
    error_table,
    get_metrics,
    make_pipe,
    make_preprocessor,
    results_table,
    search_curve,
)


@pytest.fixture(scope="module")
def folds(xy):
    X, _ = xy
    return list(KFold(3, shuffle=True, random_state=0).split(X))


@pytest.fixture(scope="module")
def ridge_result(xy, folds):
    X, y = xy
    return cross_validate_model(make_pipe(make_preprocessor(X), Ridge(10)), X, y, folds, "ridge")


@pytest.fixture(scope="module")
def dummy_result(xy, folds):
    X, y = xy
    return cross_validate_model(make_pipe(make_preprocessor(X), DummyRegressor()), X, y, folds, "d")


def test_get_metrics_perfect():
    y = np.log1p([100_000, 200_000, 300_000])
    m = get_metrics(y, y)
    assert m["log_RMSE"] == 0 and m["RMSE_$"] == pytest.approx(0, abs=1e-6) and m["R2"] == 1


def test_cross_validate_fills_every_oof_prediction(ridge_result, xy):
    _, y = xy
    assert not np.isnan(ridge_result.oof_pred).any()
    assert len(ridge_result.val_scores) == 3
    assert ridge_result.first_fold_model is not None
    tr, _ = ridge_result.folds[0]
    assert len(ridge_result.train_preds[0]) == len(tr)
    row = ridge_result.summary()
    assert row["Val log_RMSE"] == pytest.approx(ridge_result.val_scores["log_RMSE"].mean())
    assert row["Val log_RMSE std"] >= 0


def test_nested_search_keeps_inner_results(xy, folds):
    X, y = xy
    search = GridSearchCV(
        make_pipe(make_preprocessor(X), Ridge()),
        {"model__alpha": [1.0, 100.0]},
        cv=KFold(2, shuffle=True, random_state=0),
        scoring="neg_root_mean_squared_error",
        return_train_score=True,
    )
    res = cross_validate_model(search, X, y, folds, "search")
    assert len(res.search_results) == 3 and len(res.best_params) == 3
    curve = search_curve(res, "model__alpha")
    assert curve.index.tolist() == [1.0, 100.0]
    assert {"train", "validation"} <= set(curve.columns)
    assert (curve > 0).all().all()


def test_search_curve_needs_search(ridge_result):
    with pytest.raises(ValueError):
        search_curve(ridge_result, "model__alpha")


def test_blend_is_average_of_members(ridge_result, dummy_result, xy):
    _, y = xy
    blend = blend_results([ridge_result, dummy_result], y, "blend")
    expected = (ridge_result.oof_pred + dummy_result.oof_pred) / 2
    np.testing.assert_allclose(blend.oof_pred, expected)
    assert isinstance(blend.model, BlendRegressor)


def test_blend_needs_same_folds(ridge_result, xy):
    X, y = xy
    other_folds = list(KFold(3, shuffle=True, random_state=1).split(X))
    other = cross_validate_model(ridge_result.model, X, y, other_folds, "other")
    with pytest.raises(ValueError):
        blend_results([ridge_result, other], y, "bad")


def test_blend_regressor_fit_predict(xy):
    X, y = xy
    members = [
        ("a", make_pipe(make_preprocessor(X), Ridge(1))),
        ("b", make_pipe(make_preprocessor(X), DummyRegressor())),
    ]
    blend = BlendRegressor(members).fit(X, y)
    expected = np.mean([est.predict(X) for est in blend.estimators_], axis=0)
    np.testing.assert_allclose(blend.predict(X), expected)


def test_results_table_sorted(ridge_result, dummy_result):
    table = results_table({"ridge": ridge_result, "d": dummy_result})
    assert table.index[0] == "ridge"
    assert "Gap (val - train)" in table and "Val log_RMSE std" in table


def test_error_tables():
    info = pd.DataFrame({"Sale Condition": ["Normal", "Normal", "Abnorml"]})
    y = np.log1p([100.0, 200.0, 100.0])
    pred = np.log1p([110.0, 200.0, 150.0])
    errors = error_table(pred, y, info)
    assert errors["Error %"].round(6).tolist() == [10.0, 0.0, 50.0]
    grouped = error_by_group(errors, "Sale Condition")
    assert grouped.index[0] == "Abnorml"
    assert grouped.loc["Normal", "Houses"] == 2


def test_error_by_group_min_houses():
    info = pd.DataFrame({"Neighborhood": ["A", "A", "B"]})
    errors = error_table(np.log1p([110.0, 90.0, 300.0]), np.log1p([100.0, 100.0, 100.0]), info)
    assert error_by_group(errors, "Neighborhood", min_houses=2).index.tolist() == ["A"]


def test_cv_result_repr_is_short(ridge_result):
    text = repr(ridge_result)
    assert text.startswith("CVResult('ridge'") and len(text) < 100
