# House Price Prediction

**[Live demo: what is this house worth?](https://ames-house-prices.vercel.app)** (source in [`web/`](web/)). Change a house and see its estimate move, with the Ridge pipeline running in the browser.

Predicting house sale prices (Ames housing data, `SalePrice` target) with scikit-learn and XGBoost.
The analysis is one step-by-step notebook with a short explanation before each part; the reusable
code (cleaning, features, pipelines, cross-validation) is a small tested package in `src/house_price/`.

## What the notebook covers

1. Exploratory data analysis (target skew, correlations, outliers, missing values)
2. Cleaning (outlier removal, ID columns, `NA` meaning "no such feature", number codes as categories)
3. Feature engineering (`TotalSF`, `HouseAge`, `TotalBath`, ...)
4. Preprocessing with `Pipeline` + `ColumnTransformer`: ordinal encoding for every ordered category,
   one-hot encoding, log of skewed columns and scaling for linear models, `Lot Frontage` filled with the
   neighborhood median, all learned from training folds only (no data leakage)
5. 5-fold cross-validation with 4 metrics (log RMSE, RMSE, MAE, R²) and their spread across folds
6. Models: Baseline, Linear, Polynomial (degree 2-3), Ridge, Lasso, Decision Tree, Random Forest,
   Gradient Boosting, XGBoost, and a blend of Lasso + Gradient Boosting + XGBoost.
   Tuned models (Ridge, Lasso, Tree, Random Forest, XGBoost) use **nested** cross-validation, so their
   scores are as honest as the untuned ones
7. Model comparison, final model, submission file and saved model
8. Feature importance (permutation importance on validation data)
9. Error analysis: worst houses, errors per sale condition and neighborhood

## Project structure

```
House_Price_Prediction/
├── README.md
├── LICENSE
├── pyproject.toml            # package, test and lint settings
├── requirements.txt
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml  # lint + tests (oldest and newest library versions) + notebook run
├── notebooks/
│   └── house_price_prediction.ipynb
├── src/house_price/
│   ├── config.py             # column groups and category orders
│   ├── data.py               # finding, loading and cleaning the data
│   ├── features.py           # feature engineering, DomainImputer, SkewedLog1p
│   ├── pipelines.py          # preprocessing recipes and model pipelines
│   ├── evaluation.py         # cross-validation, metrics, blending, result tables
│   └── predict.py            # save / load the model, command-line predictions
├── tests/                    # pytest tests on synthetic data (no real data needed)
├── data/                     # put train.csv and test.csv here (git-ignored)
└── outputs/                  # submission.csv and final_model.joblib (created by the notebook, git-ignored)
```

## How to run

**Google Colab:** open `notebooks/house_price_prediction.ipynb` in Colab and choose Runtime > Run all.
The first cell installs the `house_price` package from this GitHub repository, and Part 2 asks you to
upload `train.csv` and `test.csv`. The submission file is downloaded at the end.

**Locally** (Python 3.10+), from the repository folder:

```bash
pip install -r requirements.txt
```

Copy `train.csv` and `test.csv` into `data/`, then:

```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```

The data can also live elsewhere: set `HOUSE_PRICE_DATA_DIR` to the folder that holds both files.
The full run takes about 10 minutes on a 4-core machine (nested cross-validation of the tuned models).

**Predicting with the saved model** (after the notebook has run once):

```bash
python -m house_price.predict --input data/test.csv --output outputs/submission.csv
```

## Development

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

`pytest` runs the fast unit tests. `pytest -m slow` runs the whole notebook on synthetic data
(`HOUSE_PRICE_QUICK=1` makes the searches small). CI runs both, plus `ruff`, on the oldest supported
library versions and on the newest ones. To lint and strip notebook outputs before every commit:

```bash
pre-commit install
```

## Data

`train.csv` and `test.csv` are not included in this repository. Add them yourself (see `data/`).
The data is the Ames, Iowa housing dataset by Dean De Cock: *"Ames, Iowa: Alternative to the Boston
Housing Data as an End of Semester Regression Project"*, Journal of Statistics Education, 19(3), 2011.
`tests/ames_schema.json` holds only its column names, types and value ranges, to generate synthetic test data.

## Results

Validation scores from 5-fold cross-validation (mean over the folds; log RMSE is the error on the log
of the price, lower is better). These example numbers come from a random 2197 / 733 split of the public
Ames data, not from the lab's `train.csv`, so your numbers will be slightly different: replace them
with the table from Part 15 after running the notebook on your data.

| Model | Val log RMSE (± std) | Val RMSE ($) | Val R² |
|---|---|---|---|
| 9. Blend (Lasso + Gradient Boosting + XGBoost) | **0.1075** (± 0.012) | 18,595 | 0.943 |
| 5. Lasso | 0.1095 (± 0.011) | 19,286 | 0.939 |
| 4. Ridge | 0.1100 (± 0.011) | 19,405 | 0.938 |
| 8b. XGBoost (tuned) | 0.1100 (± 0.012) | 19,021 | 0.940 |
| 8a. Gradient Boosting | 0.1150 (± 0.013) | 20,153 | 0.933 |
| 2. Linear Regression | 0.1183 (± 0.014) | 20,732 | 0.929 |
| 3. Polynomial (degree 2) | 0.1189 (± 0.015) | 20,672 | 0.930 |
| 3. Polynomial (degree 3) | 0.1260 (± 0.016) | 23,062 | 0.911 |
| 7. Random Forest (tuned) | 0.1272 (± 0.010) | 23,426 | 0.909 |
| 6. Decision Tree | 0.1773 (± 0.016) | 31,601 | 0.835 |
| 1. Baseline (mean) | 0.4001 (± 0.014) | 79,295 | -0.034 |

The most important columns are total floor area (`TotalSF`), `Overall Qual` and `Gr Liv Area`.
The biggest errors are on sales that are not "Normal" (Family and Abnormal sales: about 17% average error,
against about 6% for normal sales).

## License

MIT, see [LICENSE](LICENSE).
