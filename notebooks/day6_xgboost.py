
# ============================================================
# DAY 9: CORRECTED XGBOOST CYCLONE WIND SPEED PREDICTION
# Odisha Cyclone Intelligence Project
# ============================================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "odisha_ml_dataset.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

REPORT_DIR = (
    PROJECT_DIR / "reports" / "model_evaluation"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n========== LOADING ML DATASET ==========")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset shape:", df.shape)


# ============================================================
# 3. SELECT FEATURES AND TARGET
# ============================================================

feature_columns = [
    "wind_speed_kt",
    "previous_wind_3h",
    "previous_wind_6h",
    "NEWDELHI_PRES",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "wind_change_3h",
    "wind_change_6h",
    "latitude",
    "longitude",
    "distance_from_land",
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos"
]

target_column = "target_wind_12h"

required_columns = feature_columns + [
    target_column,
    "SID"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nAll required columns are available.")


# ============================================================
# 4. DATA PREPARATION
# ============================================================

df = df.dropna(
    subset=[target_column, "SID"]
).copy()

for col in feature_columns + [target_column]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

X = df[feature_columns]
y = df[target_column]
groups = df["SID"]

print("\n========== DATA PREPARATION ==========")

print("Features:", len(feature_columns))
print("Target:", target_column)
print("Usable observations:", len(df))
print("Unique cyclones:", groups.nunique())

print("\nMissing feature values:")
print(X.isnull().sum())

print(
    "\nTotal missing feature values:",
    X.isnull().sum().sum()
)


# ============================================================
# 5. CYCLONE-WISE TRAIN TEST SPLIT
# ============================================================

print("\n========== CYCLONE-WISE DATA SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

overlap = set(train_groups).intersection(
    set(test_groups)
)

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("Training cyclones:", train_groups.nunique())
print("Testing cyclones:", test_groups.nunique())

print("Cyclone overlap:", len(overlap))

if overlap:
    raise ValueError(
        "Cyclone leakage detected! "
        "The same cyclone exists in both datasets."
    )

print("PASS: No cyclone overlap detected.")


# ============================================================
# 6. BUILD XGBOOST PIPELINE
# ============================================================

print("\n========== CREATING XGBOOST MODEL ==========")

xgb_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "model",
        XGBRegressor(
            n_estimators=500,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=5,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    )
])


# ============================================================
# 7. TRAIN MODEL
# ============================================================

print("\n========== TRAINING XGBOOST ==========")

xgb_pipeline.fit(X_train, y_train)

print("XGBoost training completed!")


# ============================================================
# 8. MAKE PREDICTIONS
# ============================================================

y_pred = xgb_pipeline.predict(X_test)


# ============================================================
# 9. PERSISTENCE BASELINE
# ============================================================

# Assumption:
# Future wind speed remains equal to current wind speed.

baseline_pred = X_test["wind_speed_kt"].copy()

# Use training median only if current wind speed is missing.

baseline_pred = baseline_pred.fillna(
    y_train.median()
)

baseline_pred = baseline_pred.to_numpy()


# ============================================================
# 10. MODEL EVALUATION
# ============================================================

xgb_mae = mean_absolute_error(
    y_test,
    y_pred
)

xgb_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

xgb_r2 = r2_score(
    y_test,
    y_pred
)


baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_pred
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_pred
)


print("\n========== XGBOOST RESULTS ==========")

print(f"MAE  : {xgb_mae:.4f} knots")
print(f"RMSE : {xgb_rmse:.4f} knots")
print(f"R2   : {xgb_r2:.4f}")


print("\n========== PERSISTENCE BASELINE ==========")

print(f"MAE  : {baseline_mae:.4f} knots")
print(f"RMSE : {baseline_rmse:.4f} knots")
print(f"R2   : {baseline_r2:.4f}")


# ============================================================
# 11. COMPARE MODELS
# ============================================================

metrics_df = pd.DataFrame([
    {
        "Model": "XGBoost",
        "MAE": xgb_mae,
        "RMSE": xgb_rmse,
        "R2": xgb_r2
    },
    {
        "Model": "Persistence Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    }
])

print("\n========== MODEL COMPARISON ==========")

print(metrics_df.to_string(index=False))

metrics_path = (
    REPORT_DIR / "xgboost_evaluation_corrected.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


# ============================================================
# 12. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "SID": groups.iloc[test_idx].values,
    "actual_wind_12h": y_test.values,
    "predicted_wind_12h": y_pred,
    "persistence_prediction": baseline_pred,
    "current_wind_speed": X_test["wind_speed_kt"].values
})

predictions_path = (
    REPORT_DIR / "xgboost_predictions_corrected.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# 13. SAVE FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": (
        xgb_pipeline
        .named_steps["model"]
        .feature_importances_
    )
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_path = (
    REPORT_DIR / "xgboost_feature_importance_corrected.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance_df.to_string(index=False))


# ============================================================
# 14. SAVE TRAINED MODEL
# ============================================================

model_path = (
    MODEL_DIR /
    "xgboost_cyclone_model_corrected.joblib"
)

joblib.dump(
    xgb_pipeline,
    model_path
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n========== SAVED OUTPUT FILES ==========")

print("XGBoost model:", model_path)

print("Evaluation:", metrics_path)

print("Predictions:", predictions_path)

print("Feature importance:", importance_path)

print("\nALL MODEL OUTPUTS SAVED SUCCESSFULLY!")

print("\nDAY 9 CORRECTED XGBOOST TRAINING COMPLETED!")
