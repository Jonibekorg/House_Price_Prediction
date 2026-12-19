import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from house_price import load_model, make_pipe, make_preprocessor, predict_prices, save_model
from house_price.predict import main


def test_save_load_predict_roundtrip(xy, raw_test, tmp_path):
    X, y = xy
    model = make_pipe(make_preprocessor(X), Ridge(10)).fit(X, y)
    path = save_model(model, X.columns, tmp_path / "m" / "model.joblib", name="ridge")
    bundle = load_model(path)
    assert bundle["name"] == "ridge" and bundle["columns"] == list(X.columns)
    prices = predict_prices(bundle, raw_test)
    assert prices.shape == (len(raw_test),)
    assert (prices > 0).all() and np.isfinite(prices).all()


def test_cli_writes_submission(xy, raw_test, tmp_path):
    X, y = xy
    model = make_pipe(make_preprocessor(X), Ridge(10)).fit(X, y)
    model_path = save_model(model, X.columns, tmp_path / "model.joblib")
    raw_test.to_csv(tmp_path / "test.csv", index=False)
    out = tmp_path / "out" / "submission.csv"
    main(["--model", str(model_path), "--input", str(tmp_path / "test.csv"), "--output", str(out)])
    sub = pd.read_csv(out)
    assert sub.columns.tolist() == ["Order", "SalePrice"]
    assert sub["Order"].tolist() == raw_test["Order"].tolist()
