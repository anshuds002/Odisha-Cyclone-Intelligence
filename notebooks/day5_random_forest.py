
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_ml_dataset.csv"
)

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== LOADING ML DATASET ==========")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Dataset shape:", df.shape)

# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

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

required_columns = (
    feature_columns + [target_column, "SID"]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nAll required columns are available.")

X = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

y = pd.to_numeric(
    df[target_column],
    errors="coerce"
)

groups = df["SID"]

# Remove rows with missing target or cyclone ID

valid = y.notna() & groups.notna()

X = X.loc[valid]
y = y.loc[valid]
groups = groups.loc[valid]

print("Valid observations:", len(X))
print("Unique cyclones:", groups.nunique())

# ==========================================
# 4. CYCLONE-WISE TRAIN TEST SPLIT
# ==========================================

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

overlap = set(train_groups) & set(test_groups)

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("Training cyclones:", train_groups.nunique())
print("Testing cyclones:", test_groups.nunique())

print("Cyclone overlap:", len(overlap))

if overlap:
    raise ValueError(
        "Data leakage detected: Cyclones appear in both sets!"
    )

print("PASS: No cyclone overlap detected.")

# ==========================================
# 5. CREATE RANDOM FOREST PIPELINE
# ==========================================

print("\n========== CREATING RANDOM FOREST ==========")

pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "model",
        RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])

# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\n========== TRAINING RANDOM FOREST ==========")

pipeline.fit(X_train, y_train)

print("Random Forest training completed!")

# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

y_pred = pipeline.predict(X_test)

# ==========================================
# 8. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\n========== RANDOM FOREST RESULTS ==========")

print(f"MAE  : {mae:.4f} knots")
print(f"RMSE : {rmse:.4f} knots")
print(f"R2   : {r2:.4f}")

# ==========================================
# 9. PERSISTENCE BASELINE
# ==========================================

# Assumption: Current wind speed remains unchanged
# for the next 12 hours.

baseline_pred = X_test["wind_speed_kt"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_pred)
)

baseline_r2 = r2_score(
    y_test,
    baseline_pred
)

print("\n========== PERSISTENCE BASELINE ==========")

print(f"MAE  : {baseline_mae:.4f} knots")
print(f"RMSE : {baseline_rmse:.4f} knots")
print(f"R2   : {baseline_r2:.4f}")

# ==========================================
# 10. COMPARE MODELS
# ==========================================

comparison = pd.DataFrame({
    "Model": [
        "Random Forest",
        "Persistence Baseline"
    ],
    "MAE": [
        mae,
        baseline_mae
    ],
    "RMSE": [
        rmse,
        baseline_rmse
    ],
    "R2": [
        r2,
        baseline_r2
    ]
})

print("\n========== MODEL COMPARISON ==========")

print(comparison.to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "model_comparison_corrected.csv",
    index=False
)

# ==========================================
# 11. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": pipeline.named_steps[
        "model"
    ].feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance.to_string(index=False))

importance.to_csv(
    REPORT_DIR / "feature_importance_corrected.csv",
    index=False
)

# ==========================================
# 12. SAVE PREDICTIONS
# ==========================================

predictions = pd.DataFrame({
    "SID": groups.iloc[test_idx].values,
    "Actual_Wind_12h": y_test.values,
    "Predicted_Wind_12h": y_pred,
    "Persistence_Prediction": baseline_pred.values
})

predictions.to_csv(
    REPORT_DIR / "random_forest_predictions_corrected.csv",
    index=False
)

# ==========================================
# 13. SAVE TRAINED MODEL
# ==========================================

MODEL_FILE = (
    MODEL_DIR /
    "random_forest_cyclone_model_corrected.joblib"
)

joblib.dump(pipeline, MODEL_FILE)

print("\n========== SAVED OUTPUTS ==========")

print("Model:", MODEL_FILE)

print(
    "Comparison:",
    REPORT_DIR / "model_comparison_corrected.csv"
)

print(
    "Feature importance:",
    REPORT_DIR / "feature_importance_corrected.csv"
)

print(
    "Predictions:",
    REPORT_DIR / "random_forest_predictions_corrected.csv"
)

print("\nALL MODEL OUTPUTS SAVED SUCCESSFULLY!")

print("\nDAY 9 CORRECTED RANDOM FOREST TRAINING COMPLETED!")
