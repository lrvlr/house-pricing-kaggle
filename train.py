import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

import preprocess as pp
import transformers as ct

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

train = pd.read_csv("train.csv", index_col="Id")
test = pd.read_csv("test.csv", index_col="Id")

pp.rename_cols(train)
pp.rename_cols(test)

# ---------------------------------------------------------------------------
# Feature config
# ---------------------------------------------------------------------------

OUTLIERS = [1299, 524, 935]

DISMISS = [
    "EnclosedPorch", "MiscVal", "BsmtHalfBath", "3SsnPorch", "PoolArea",
    "ScreenPorch", "Kitchen", "PoolQC", "MiscFeature", "Alley", "Fence",
    "Utilities", "LandSlope", "Street", "Functional",
]

CAT_BIVARIATES = {
    "Conditions":  ("Condition1",   "Condition2"),
    "Roof":        ("RoofStyle",    "RoofMatl"),
    "Exterior":    ("Exterior1st",  "Exterior2nd"),
    "External":    ("ExterQual",    "ExterCond"),
    "Basement":    ("BsmtQual",     "BsmtCond"),
    "BasementFin": ("BsmtFinType1", "BsmtFinType2"),
    "Sale":        ("SaleType",     "SaleCondition"),
    "Garage":      ("GarageQual",   "GarageCond"),
    "GarageTF":    ("GarageType",   "GarageFinish"),
    "HeatingCond": ("Heating",      "HeatingQC"),
    "Lot":         ("LotShape",     "LotConfig"),
}

NUM_BIVARIATES_MULT = {
    "LotFrontageOverArea":    ("LotFrontage",  "LotArea"),
    "YearsBTWbuiltAndRemod":  ("YearRemodAdd", "YearBuilt"),
    "BsmtUnfPCT":             ("BsmtUnfSF",    "TotalBsmtSF"),
    "GrOverLotArea":          ("GrLivArea",    "LotArea"),
}

NUM_BIVARIATES_BOOL = {
    "RemodAfter1984": ("YearRemodAdd", 1983),
    "2ndFlr":         ("2ndFlrSF",     0),
    "LowQualFin":     ("LowQualFinSF", 0),
}

CBRT_COLS = ["MasVnrArea", "WoodDeckSF", "OpenPorchSF"]
LOG_COLS = ["LotFrontage", "LotArea"]
LOG_BIVS = ["GrOverLotArea"]
CBRT_BIVS = ["BsmtUnfPCT"]

# Columns dropped because they are merged into bivariates
REMOVE_AFTER_BIVS = [
    "Condition1", "Condition2", "RoofStyle", "RoofMatl",
    "Exterior1st", "Exterior2nd", "ExterQual", "ExterCond",
    "BsmtQual", "BsmtCond", "BsmtFinType1", "BsmtFinType2",
    "SaleType", "SaleCondition", "GarageQual", "GarageCond",
    "GarageType", "GarageFinish", "Heating", "HeatingQC",
    "LotShape", "LotConfig",
]

# ---------------------------------------------------------------------------
# Build feature lists
# ---------------------------------------------------------------------------

num = [c for c in train.select_dtypes(include="number").columns if c not in DISMISS]
cat = [c for c in train.select_dtypes(include=["object", "str"]).columns if c not in DISMISS]

cat_encoded = cat + list(CAT_BIVARIATES.keys())
cat_encoded = [c for c in cat_encoded if c not in REMOVE_AFTER_BIVS]

num.remove("SalePrice")

# ---------------------------------------------------------------------------
# Transformers
# ---------------------------------------------------------------------------

cbe = ct.CatBoostCustom(cat=cat_encoded)
cbi = ct.CatBivariates(features=CAT_BIVARIATES)
nbi = ct.NumBivariates(features=NUM_BIVARIATES_MULT)
nbib = ct.NumBivariatesBool(features=NUM_BIVARIATES_BOOL)
lcr = ct.LogRtTransformer(log=LOG_COLS, cbrt=CBRT_COLS)
lcr_bivs = ct.LogRtTransformer(log=LOG_BIVS, cbrt=CBRT_BIVS)

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

numerical_transformer = Pipeline(steps=[
    ("log_cbrt",    lcr),
    ("num_bivs",    nbi),
    ("bool_bivs",   nbib),
    ("log_cbrt_biv", lcr_bivs),
    ("imputer",     SimpleImputer()),
    ("scaler",      RobustScaler(quantile_range=(5.0, 95.0))),
])

categorical_transformer = Pipeline(steps=[
    ("cat_bivs",  cbi),
    ("encoder",   cbe),
    ("imputer",   SimpleImputer(strategy="constant", fill_value=-1)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, num),
    ("cat", categorical_transformer, cat),
])

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model",        XGBRegressor(random_state=1, n_jobs=-1)),
])

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

train_clean = train.drop(index=[i for i in OUTLIERS if i in train.index])
train_clean["SalePrice"] = np.log(train_clean["SalePrice"])

X = train_clean[num + cat]
y = train_clean["SalePrice"]

X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=1)

params_grid = {
    "model__learning_rate": np.arange(0.01, 0.05, 0.01),
    "model__n_estimators":  [400, 695],
}

search = GridSearchCV(pipe, params_grid, cv=5, n_jobs=-1, verbose=2)
search.fit(X_train, y_train)

print(f"\nBest params (CV score={search.best_score_:.3f}):")
print(search.best_params_)

preds = search.predict(X_val)
rmse = root_mean_squared_error(y_val, preds)
print(f"Validation RMSE: {rmse:.5f}")

# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------

biv_num_cols = list(NUM_BIVARIATES_MULT.keys()) + list(NUM_BIVARIATES_BOOL.keys())
feature_names = num + biv_num_cols + cat_encoded
importances = search.best_estimator_.named_steps["model"].feature_importances_

top_features = sorted(zip(importances, feature_names), reverse=True)[:15]
print("\nTop 15 features:")
for score, name in top_features:
    print(f"  {name:<30} {score:.4f}")

# ---------------------------------------------------------------------------
# Generate Kaggle submission
# ---------------------------------------------------------------------------

best_model = search.best_estimator_
best_model.fit(X, y)

preds_test = best_model.predict(test[num + cat])
submission = pd.DataFrame({
    "Id":        test.index,
    "SalePrice": np.exp(preds_test),
})
submission.to_csv("submission.csv", index=False)
print("\nsubmission.csv written.")
