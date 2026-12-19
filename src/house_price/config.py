"""Shared settings: column groups and category orders for the Ames housing data."""

RANDOM_STATE = 42
TARGET = "SalePrice"
ID_COLS = ["Order", "PID"]

# Houses with a living area of 4000 sq ft or more are removed from train.csv
# (a few huge but very cheap houses, recommended by the dataset author).
OUTLIER_GR_LIV_AREA = 4000

# Text columns of the Ames data. NA in most of them means "the house does not have this".
TEXT_COLS = [
    "MS Zoning", "Street", "Alley", "Lot Shape", "Land Contour", "Utilities", "Lot Config",
    "Land Slope", "Neighborhood", "Condition 1", "Condition 2", "Bldg Type", "House Style",
    "Roof Style", "Roof Matl", "Exterior 1st", "Exterior 2nd", "Mas Vnr Type", "Exter Qual",
    "Exter Cond", "Foundation", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1",
    "BsmtFin Type 2", "Heating", "Heating QC", "Central Air", "Electrical", "Kitchen Qual",
    "Functional", "Fireplace Qu", "Garage Type", "Garage Finish", "Garage Qual", "Garage Cond",
    "Paved Drive", "Pool QC", "Fence", "Misc Feature", "Sale Type", "Sale Condition",
]  # fmt: skip

# Numbers that are really categories (a code or a month, not an amount).
CATEGORICAL_NUMBER_COLS = ["MS SubClass", "Mo Sold"]

# Area / count columns where NA means "none of it" (no basement, no garage, ...).
ZERO_FILL_COLS = [
    "Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
    "Bsmt Full Bath", "Bsmt Half Bath", "Garage Area", "Garage Cars",
]  # fmt: skip

# Columns whose categories have a natural order, from worst to best.
QUALITY_SCALE = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
QUALITY_COLS = [
    "Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
    "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC",
]  # fmt: skip
BSMT_FIN_SCALE = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
ORDINAL_ORDERS = {
    **{col: QUALITY_SCALE for col in QUALITY_COLS},
    "Bsmt Exposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFin Type 1": BSMT_FIN_SCALE,
    "BsmtFin Type 2": BSMT_FIN_SCALE,
    "Garage Finish": ["None", "Unf", "RFn", "Fin"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "Lot Shape": ["IR3", "IR2", "IR1", "Reg"],
    "Paved Drive": ["N", "P", "Y"],
    "Land Slope": ["Sev", "Mod", "Gtl"],
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
}

NEW_FEATURES = ["TotalSF", "HouseAge", "RemodAge", "TotalBath", "TotalPorchSF", "HasGarage"]

# Columns that get squared / cubed terms in the polynomial model.
POLY_COLS = ["Overall Qual", "Gr Liv Area", "TotalSF", "Garage Cars", "TotalBath", "HouseAge"]
