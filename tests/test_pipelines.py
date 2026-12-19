import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from house_price import column_groups, make_pipe, make_preprocessor, prepare
from house_price.config import ORDINAL_ORDERS


def test_column_groups_cover_every_column_once(xy):
    X, _ = xy
    groups = column_groups(X)
    all_cols = groups.numeric + groups.ordinal + groups.nominal
    assert sorted(all_cols) == sorted(X.columns)
    assert set(groups.ordinal) == set(ORDINAL_ORDERS)
    assert "Mo Sold" in groups.nominal and "MS SubClass" in groups.nominal


@pytest.mark.parametrize(
    "kind,degree,model",
    [
        ("scaled", None, Ridge(alpha=10)),
        ("scaled", 2, Ridge(alpha=10)),
        ("tree", None, DecisionTreeRegressor(max_depth=3, random_state=0)),
    ],
)
def test_pipelines_fit_and_predict(xy, raw_test, kind, degree, model):
    X, y = xy
    pipe = make_pipe(make_preprocessor(X, kind, poly_degree=degree), model).fit(X, y)
    test = prepare(raw_test)[X.columns]
    pred = pipe.predict(test)
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all()


def test_unknown_ordinal_value_does_not_break(xy):
    X, y = xy
    pipe = make_pipe(make_preprocessor(X, "scaled"), Ridge()).fit(X, y)
    odd = X.head(3).copy()
    odd["Exter Qual"] = "NeverSeen"
    odd["Functional"] = "None"  # not in the Functional order
    transformed = pipe[:-1].transform(odd)
    assert np.isfinite(transformed).all()


def test_scaled_preprocessor_has_feature_names(xy):
    X, y = xy
    pipe = make_pipe(make_preprocessor(X, "scaled"), Ridge()).fit(X, y)
    names = pipe.named_steps["prep"].get_feature_names_out()
    assert len(names) == len(pipe.named_steps["model"].coef_)
    assert any(n.startswith("ord__Exter Qual") for n in names)


def test_bad_kind():
    with pytest.raises(ValueError):
        make_preprocessor(__import__("pandas").DataFrame({"a": [1]}), "nope")
