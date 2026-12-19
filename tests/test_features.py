import numpy as np
import pandas as pd
import pytest

from house_price import DomainImputer, SkewedLog1p, add_features


def _house(**overrides):
    row = {
        "Total Bsmt SF": 800, "1st Flr SF": 1000, "2nd Flr SF": 500,
        "Yr Sold": 2008, "Year Built": 1990, "Year Remod/Add": 2000,
        "Full Bath": 2, "Half Bath": 1, "Bsmt Full Bath": 1, "Bsmt Half Bath": 0,
        "Wood Deck SF": 100, "Open Porch SF": 20, "Enclosed Porch": 0,
        "3Ssn Porch": 0, "Screen Porch": 30, "Garage Area": 400, "Garage Yr Blt": 1990,
    }  # fmt: skip
    row.update(overrides)
    return pd.DataFrame([row])


def test_add_features_values():
    out = add_features(_house()).iloc[0]
    assert out["TotalSF"] == 2300
    assert out["HouseAge"] == 18
    assert out["RemodAge"] == 8
    assert out["TotalBath"] == 3.5
    assert out["TotalPorchSF"] == 150
    assert out["HasGarage"] == 1
    assert "Garage Yr Blt" not in out


def test_add_features_clips_negative_ages():
    out = add_features(_house(**{"Year Remod/Add": 2009, "Garage Area": 0})).iloc[0]
    assert out["RemodAge"] == 0
    assert out["HasGarage"] == 0


def test_add_features_returns_copy():
    df = _house()
    add_features(df)
    assert "TotalSF" not in df and "Garage Yr Blt" in df


def _frontage_frame():
    return pd.DataFrame(
        {
            "Neighborhood": ["A", "A", "A", "B", "B"],
            "Lot Frontage": [50.0, 70.0, np.nan, 100.0, np.nan],
            "Mas Vnr Type": ["BrkFace", "BrkFace", "Stone", "None", "None"],
            "Mas Vnr Area": [100.0, 120.0, 50.0, 0.0, 80.0],
        }
    )


def test_domain_imputer_uses_neighborhood_median():
    out = DomainImputer().fit_transform(_frontage_frame())
    assert out["Lot Frontage"].tolist() == [50.0, 70.0, 60.0, 100.0, 100.0]


def test_domain_imputer_unknown_neighborhood_uses_overall_median():
    imputer = DomainImputer().fit(_frontage_frame())
    new = pd.DataFrame(
        {"Neighborhood": ["Z"], "Lot Frontage": [np.nan], "Mas Vnr Type": ["None"],
         "Mas Vnr Area": [0.0]}
    )  # fmt: skip
    assert imputer.transform(new)["Lot Frontage"].iloc[0] == 70.0


def test_domain_imputer_fixes_veneer_type_only_when_area_positive():
    out = DomainImputer().fit_transform(_frontage_frame())
    assert out["Mas Vnr Type"].tolist() == ["BrkFace", "BrkFace", "Stone", "None", "BrkFace"]


def test_domain_imputer_learns_only_from_fit_data():
    train = _frontage_frame().iloc[:3]
    imputer = DomainImputer().fit(train)
    out = imputer.transform(_frontage_frame())
    # Neighborhood B was not in the fit data, so it gets the overall fit median (60).
    assert out["Lot Frontage"].iloc[4] == 60.0


def test_domain_imputer_needs_dataframe():
    with pytest.raises(TypeError):
        DomainImputer().fit(np.zeros((3, 2)))


def test_skewed_log1p_only_changes_skewed_non_negative_columns():
    rng = np.random.default_rng(0)
    skewed = rng.lognormal(0, 1.5, 500)
    normal = rng.normal(10, 1, 500)
    negative_skewed = skewed - 5
    X = np.column_stack([skewed, normal, negative_skewed])
    tf = SkewedLog1p().fit(X)
    assert tf.log_columns_.tolist() == [True, False, False]
    out = tf.transform(X)
    np.testing.assert_allclose(out[:, 0], np.log1p(skewed))
    np.testing.assert_allclose(out[:, 1:], X[:, 1:])
    assert tf.get_feature_names_out(["a", "b", "c"]).tolist() == ["a", "b", "c"]
