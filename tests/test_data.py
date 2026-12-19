import numpy as np
import pandas as pd
import pytest

from house_price import clean, find_data_dir, load_raw, prepare, remove_outliers
from house_price.config import CATEGORICAL_NUMBER_COLS, TEXT_COLS, ZERO_FILL_COLS
from house_price.data import DATA_DIR_ENV


def test_clean_drops_ids_and_fills_text(raw_train):
    cleaned = clean(raw_train)
    assert "Order" not in cleaned and "PID" not in cleaned
    assert cleaned[TEXT_COLS].isna().sum().sum() == 0
    assert cleaned[ZERO_FILL_COLS].isna().sum().sum() == 0
    for col in CATEGORICAL_NUMBER_COLS:
        assert cleaned[col].map(type).eq(str).all()


def test_clean_does_not_change_input(raw_train):
    before = raw_train.copy()
    clean(raw_train)
    pd.testing.assert_frame_equal(raw_train, before)


def test_clean_is_idempotent(raw_train):
    once = clean(raw_train)
    pd.testing.assert_frame_equal(clean(once), once)


def test_prepare_can_run_twice(raw_train):
    # Re-running a notebook cell must not fail (it used to raise KeyError).
    first = prepare(raw_train)
    second = prepare(raw_train)
    pd.testing.assert_frame_equal(first, second)


def test_clean_text_column_that_is_all_missing(raw_test):
    test = raw_test.copy()
    test["Pool QC"] = np.nan  # read as a float column by pandas
    assert (clean(test)["Pool QC"] == "None").all()


def test_remove_outliers():
    df = pd.DataFrame({"Gr Liv Area": [1000, 4000, 5000, 3999]}, index=[5, 6, 7, 8])
    out = remove_outliers(df)
    assert out["Gr Liv Area"].tolist() == [1000, 3999]
    assert out.index.tolist() == [0, 1]


def test_find_data_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    assert find_data_dir() is None

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("a\n1\n")
    assert find_data_dir() is None, "test.csv is missing, so the folder must not be used"
    (data / "test.csv").write_text("a\n2\n")
    assert find_data_dir() == data

    other = tmp_path / "elsewhere"
    other.mkdir()
    for name in ("train.csv", "test.csv"):
        (other / name).write_text("a\n3\n")
    monkeypatch.setenv(DATA_DIR_ENV, str(other))
    assert find_data_dir() == other


def test_load_raw(tmp_path):
    (tmp_path / "train.csv").write_text("a,SalePrice\n1,100\n")
    (tmp_path / "test.csv").write_text("a\n2\n")
    train, test = load_raw(tmp_path)
    assert train.shape == (1, 2) and test.shape == (1, 1)


@pytest.mark.parametrize("col", ["Mo Sold", "MS SubClass"])
def test_number_codes_become_strings(col):
    df = pd.DataFrame({col: [1, 12, np.nan]})
    assert clean(df)[col].tolist() == ["1", "12", "None"]
