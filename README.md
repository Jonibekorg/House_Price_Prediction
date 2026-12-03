# House Price Prediction

Predicting house sale prices (Ames-style housing data, `SalePrice` target) with scikit-learn and XGBoost.
Everything is in one step-by-step notebook, with a short explanation before each part.

## What the notebook covers

1. Exploratory data analysis (target skew, correlations, outliers, missing values)
2. Cleaning (outlier removal, ID columns, `NA` meaning "no such feature")
3. Feature engineering (`TotalSF`, `HouseAge`, `TotalBath`, ...)
4. Preprocessing with `Pipeline` + `ColumnTransformer` (ordinal / one-hot encoding, scaling, no data leakage)
5. 5-fold cross-validation with 4 metrics (log RMSE, RMSE, MAE, R²)
6. Models: Baseline, Linear, Polynomial (deg 1-3), Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, XGBoost
7. Model comparison, final submission file, error analysis

## Project structure

```
House_Price_Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── house_price_prediction.ipynb
└── data/                 # put train.csv and test.csv here (git-ignored)
```

## How to run

**Google Colab:** open `notebooks/house_price_prediction.ipynb`, choose Runtime > Run all, and upload `train.csv` and `test.csv` when asked.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/house_price_prediction.ipynb
```

The notebook looks for `train.csv` and `test.csv` in the folder it runs from, so copy them next to the notebook (or run Jupyter from `data/`).

## Data

`train.csv` and `test.csv` are not included in this repository. Add them yourself (see `data/`).

## Results

Run the notebook to see the model comparison table and chart (Part 14). Add your numbers here after running it.
