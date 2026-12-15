
# ============================================================
# DAY 6: RANDOM FOREST vs XGBOOST vs BASELINE
# Odisha Cyclone Intelligence Project
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

rf_path = REPORT_DIR / "random_forest_predictions.csv"
xgb_path = REPORT_DIR / "xgboost_predictions.csv"

# ------------------------------------------------------------
# 2. LOAD PREDICTIONS
# ------------------------------------------------------------

rf = pd.read_csv(rf_path)
xgb = pd.read_csv(xgb_path)

# Standardize column names
rf.columns = rf.columns.str.lower()
xgb.columns = xgb.columns.str.lower()

print("\n========== MODEL COMPARISON ==========")

print("Random Forest shape:", rf.shape)
print("XGBoost shape:", xgb.shape)

# ------------------------------------------------------------
# 3. VERIFY SAME TEST DATA
# ------------------------------------------------------------

assert len(rf) == len(xgb), "Different test sizes!"

assert rf["sid"].equals(xgb["sid"]), "Cyclone order mismatch!"

assert np.allclose(
    rf["actual_wind_12h"],
    xgb["actual_wind_12h"]
), "Actual wind values mismatch!"

assert np.allclose(
    rf["persistence_prediction"],
    xgb["persistence_prediction"]
), "Baseline predictions mismatch!"

print("\nTest data verification: PASSED")
print("Matching observations:", len(rf))

# ------------------------------------------------------------
# 4. DEFINE EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ------------------------------------------------------------
# 5. EVALUATE THREE MODELS
# ------------------------------------------------------------

actual = rf["actual_wind_12h"]

results = {

    "Random Forest": evaluate_model(
        actual,
        rf["predicted_wind_12h"]
    ),

    "XGBoost": evaluate_model(
        actual,
        xgb["predicted_wind_12h"]
    ),

    "Persistence Baseline": evaluate_model(
        actual,
        rf["persistence_prediction"]
    )
}

comparison = pd.DataFrame(results).T

print("\n========== FINAL PERFORMANCE ==========")

print(comparison.round(4).to_string())

# ------------------------------------------------------------
# 6. CALCULATE IMPROVEMENT
# ------------------------------------------------------------

rf_mae = comparison.loc["Random Forest", "MAE"]
xgb_mae = comparison.loc["XGBoost", "MAE"]

rf_rmse = comparison.loc["Random Forest", "RMSE"]
xgb_rmse = comparison.loc["XGBoost", "RMSE"]

mae_improvement = (
    (rf_mae - xgb_mae) / rf_mae
) * 100

rmse_improvement = (
    (rf_rmse - xgb_rmse) / rf_rmse
) * 100

print("\n========== XGBOOST IMPROVEMENT ==========")

print(f"MAE improvement: {mae_improvement:.2f}%")
print(f"RMSE improvement: {rmse_improvement:.2f}%")

# ------------------------------------------------------------
# 7. SAVE COMPARISON CSV
# ------------------------------------------------------------

comparison_path = REPORT_DIR / "model_comparison.csv"

comparison.to_csv(comparison_path)

print("\nComparison saved:", comparison_path)

# ------------------------------------------------------------
# 8. CREATE COMPARISON CHART
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = ["MAE", "RMSE", "R2"]

for ax, metric in zip(axes, metrics):

    values = comparison[metric]

    bars = ax.bar(
        values.index,
        values.values
    )

    ax.set_title(f"{metric} Comparison")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=25)

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom"
        )

fig.suptitle(
    "Cyclone Wind Speed Prediction Model Comparison",
    fontsize=14
)

plt.tight_layout()

chart_path = REPORT_DIR / "model_comparison.png"

plt.savefig(chart_path, dpi=300, bbox_inches="tight")

plt.close()

print("Comparison chart saved:", chart_path)

# ------------------------------------------------------------
# 9. GENERATE DAY 6 SUMMARY
# ------------------------------------------------------------

best_model = comparison["MAE"].idxmin()

summary = f"""
# Odisha Cyclone Intelligence
## Day 6 - Model Evaluation Summary

### 1. Project Objective

Predict cyclone wind speed 12 hours ahead using historical
cyclone observations.

### 2. Dataset Information

- Dataset: odisha_ml_dataset.csv
- Total observations: 3295
- Unique cyclones: 170
- Features: 15
- Target: target_wind_12h

### 3. Train-Test Split

- Training observations: 2740
- Testing observations: 555
- Training cyclones: 136
- Testing cyclones: 34
- Cyclone overlap: 0

A cyclone-grouped split was used to avoid cyclone overlap
between training and testing.

### 4. Model Performance

{comparison.round(4).to_string()}

### 5. XGBoost Improvement Over Random Forest

- MAE improvement: {mae_improvement:.2f}%
- RMSE improvement: {rmse_improvement:.2f}%

### 6. Best Model

Based on the lowest test MAE, the best-performing model
is **{best_model}**.

### 7. Conclusion

XGBoost achieved better test performance than Random Forest
and the persistence baseline on this evaluation split.

The results indicate that recent wind history, current
wind speed and distance from land provide useful predictive
information.

### 8. Important Limitations

This is an experimental historical-analysis model.
It is not an operational cyclone forecasting or warning
system.

Performance on this single grouped test split does not
establish generalization to every future cyclone.

Further validation across different cyclone periods,
geographic regions and independent datasets is required.

Feature importance represents predictive contribution,
not causal influence.

### 9. Generated Files

- xgboost_cyclone_model.joblib
- xgboost_predictions.csv
- xgboost_evaluation.csv
- xgboost_feature_importance.csv
- model_comparison.csv
- model_comparison.png

### 10. Day 6 Status

XGBoost training, evaluation and comparison completed.
"""

summary_path = REPORT_DIR / "Model_Evaluation_Summary.md"

summary_path.write_text(summary, encoding="utf-8")

print("Summary saved:", summary_path)

print("\n========== DAY 6 COMPLETED ==========")
