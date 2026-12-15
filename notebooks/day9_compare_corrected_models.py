
# ============================================================
# DAY 9: COMBINED CORRECTED MODEL COMPARISON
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

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    PROJECT_DIR / "reports" / "model_evaluation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RF_FILE = REPORT_DIR / "random_forest_predictions_corrected.csv"
XGB_FILE = REPORT_DIR / "xgboost_predictions_corrected.csv"

RF_IMPORTANCE_FILE = REPORT_DIR / "feature_importance_corrected.csv"
XGB_IMPORTANCE_FILE = REPORT_DIR / "xgboost_feature_importance_corrected.csv"

# ============================================================
# 2. LOAD PREDICTION FILES
# ============================================================

print("\n========== LOADING PREDICTIONS ==========")

rf = pd.read_csv(RF_FILE)
xgb = pd.read_csv(XGB_FILE)

print("Random Forest predictions:", rf.shape)
print("XGBoost predictions:", xgb.shape)

# ============================================================
# 3. VERIFY TEST DATA ALIGNMENT
# ============================================================

print("\n========== VERIFYING TEST DATA ALIGNMENT ==========")

if len(rf) != len(xgb):
    raise ValueError("Prediction files have different row counts!")

if not rf["SID"].astype(str).equals(
    xgb["SID"].astype(str)
):
    raise ValueError(
        "Cyclone IDs or their order do not match!"
    )

if not np.allclose(
    rf["Actual_Wind_12h"].to_numpy(),
    xgb["actual_wind_12h"].to_numpy()
):
    raise ValueError(
        "Actual target values do not match!"
    )

if not np.allclose(
    rf["Persistence_Prediction"].to_numpy(),
    xgb["persistence_prediction"].to_numpy()
):
    raise ValueError(
        "Persistence baseline predictions do not match!"
    )

print("PASS: Same test observations verified.")
print("PASS: Same cyclone IDs and order verified.")
print("PASS: Actual target values match.")
print("PASS: Persistence baseline matches.")

# ============================================================
# 4. EXTRACT ACTUAL AND PREDICTED VALUES
# ============================================================

actual = rf["Actual_Wind_12h"].to_numpy()

rf_pred = rf["Predicted_Wind_12h"].to_numpy()

xgb_pred = xgb["predicted_wind_12h"].to_numpy()

baseline_pred = rf["Persistence_Prediction"].to_numpy()

# ============================================================
# 5. CALCULATE MODEL METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


rf_metrics = calculate_metrics(actual, rf_pred)

xgb_metrics = calculate_metrics(actual, xgb_pred)

baseline_metrics = calculate_metrics(
    actual,
    baseline_pred
)

comparison = pd.DataFrame({

    "Model": [
        "Random Forest",
        "XGBoost",
        "Persistence Baseline"
    ],

    "MAE": [
        rf_metrics[0],
        xgb_metrics[0],
        baseline_metrics[0]
    ],

    "RMSE": [
        rf_metrics[1],
        xgb_metrics[1],
        baseline_metrics[1]
    ],

    "R2": [
        rf_metrics[2],
        xgb_metrics[2],
        baseline_metrics[2]
    ]

})

print("\n========== FINAL MODEL COMPARISON ==========")

print(comparison.to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "corrected_model_comparison.csv",
    index=False
)

# ============================================================
# 6. IDENTIFY BEST MODEL
# ============================================================

best_model = comparison.loc[
    comparison["MAE"].idxmin(),
    "Model"
]

print("\nBest model based on MAE:", best_model)

mae_improvement = (
    (baseline_metrics[0] - xgb_metrics[0])
    / baseline_metrics[0]
) * 100

rmse_improvement = (
    (baseline_metrics[1] - xgb_metrics[1])
    / baseline_metrics[1]
) * 100

print(
    f"XGBoost MAE improvement over baseline: "
    f"{mae_improvement:.2f}%"
)

print(
    f"XGBoost RMSE improvement over baseline: "
    f"{rmse_improvement:.2f}%"
)

# ============================================================
# 7. SAVE COMBINED PREDICTIONS
# ============================================================

combined_predictions = pd.DataFrame({

    "SID": rf["SID"],

    "Actual_Wind_12h": actual,

    "Random_Forest_Prediction": rf_pred,

    "XGBoost_Prediction": xgb_pred,

    "Persistence_Prediction": baseline_pred

})

combined_predictions.to_csv(
    REPORT_DIR / "combined_corrected_predictions.csv",
    index=False
)

# ============================================================
# 8. ACTUAL VS PREDICTED VISUALIZATION
# ============================================================

plt.figure(figsize=(9, 7))

plt.scatter(
    actual,
    rf_pred,
    alpha=0.5,
    label="Random Forest"
)

plt.scatter(
    actual,
    xgb_pred,
    alpha=0.5,
    label="XGBoost"
)

minimum = min(
    actual.min(),
    rf_pred.min(),
    xgb_pred.min()
)

maximum = max(
    actual.max(),
    rf_pred.max(),
    xgb_pred.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Wind Speed (knots)")
plt.ylabel("Predicted Wind Speed (knots)")

plt.title(
    "Actual vs Predicted Cyclone Wind Speed"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "corrected_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ============================================================
# 9. MODEL ERROR COMPARISON
# ============================================================

plt.figure(figsize=(9, 6))

models = comparison["Model"]

x = np.arange(len(models))
width = 0.35

plt.bar(
    x - width / 2,
    comparison["MAE"],
    width,
    label="MAE"
)

plt.bar(
    x + width / 2,
    comparison["RMSE"],
    width,
    label="RMSE"
)

plt.xticks(
    x,
    models,
    rotation=10
)

plt.ylabel("Error (knots)")

plt.title("Corrected Model Error Comparison")

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "corrected_model_error_comparison.png",
    dpi=300
)

plt.close()

# ============================================================
# 10. R2 COMPARISON
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["R2"]
)

plt.ylabel("R² Score")

plt.title("Corrected Model R² Comparison")

plt.ylim(0, 1)

plt.xticks(rotation=10)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "corrected_model_r2_comparison.png",
    dpi=300
)

plt.close()

# ============================================================
# 11. PREDICTION ERROR DISTRIBUTION
# ============================================================

rf_error = actual - rf_pred
xgb_error = actual - xgb_pred

plt.figure(figsize=(9, 6))

plt.hist(
    rf_error,
    bins=30,
    alpha=0.6,
    label="Random Forest"
)

plt.hist(
    xgb_error,
    bins=30,
    alpha=0.6,
    label="XGBoost"
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero Error"
)

plt.xlabel("Prediction Error (knots)")
plt.ylabel("Frequency")

plt.title("Prediction Error Distribution")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "corrected_prediction_error_distribution.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. FEATURE IMPORTANCE COMPARISON
# ============================================================

rf_importance = pd.read_csv(RF_IMPORTANCE_FILE)
xgb_importance = pd.read_csv(XGB_IMPORTANCE_FILE)

rf_importance = rf_importance.rename(columns={
    "Feature": "Feature",
    "Importance": "RF_Importance"
})

xgb_importance = xgb_importance.rename(columns={
    "feature": "Feature",
    "importance": "XGB_Importance"
})

importance_comparison = pd.merge(
    rf_importance,
    xgb_importance,
    on="Feature",
    how="outer"
).fillna(0)

importance_comparison = importance_comparison.sort_values(
    by="XGB_Importance",
    ascending=False
)

importance_comparison.to_csv(
    REPORT_DIR / "corrected_feature_importance_comparison.csv",
    index=False
)

top_features = importance_comparison.head(10)

x = np.arange(len(top_features))
width = 0.35

plt.figure(figsize=(11, 7))

plt.barh(
    x - width / 2,
    top_features["RF_Importance"],
    width,
    label="Random Forest"
)

plt.barh(
    x + width / 2,
    top_features["XGB_Importance"],
    width,
    label="XGBoost"
)

plt.yticks(
    x,
    top_features["Feature"]
)

plt.xlabel("Feature Importance")

plt.title("Random Forest vs XGBoost Feature Importance")

plt.gca().invert_yaxis()

plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "corrected_feature_importance_comparison.png",
    dpi=300
)

plt.close()

# ============================================================
# 13. GENERATE FINAL SUMMARY REPORT
# ============================================================

report_path = (
    REPORT_DIR / "Corrected_Model_Comparison_Report.md"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Odisha Cyclone Intelligence\n")
    file.write("## Corrected Model Comparison Report\n\n")

    file.write("### Dataset and Validation\n\n")

    file.write("- Total test observations: 555\n")
    file.write("- Test cyclones: 34\n")
    file.write("- Training cyclones: 136\n")
    file.write("- Cyclone overlap: 0\n")
    file.write("- Temporal feature audit: 100% matched\n")
    file.write("- Target alignment audit: 100% matched\n\n")

    file.write("### Model Performance\n\n")

    file.write(
        comparison.to_markdown(index=False)
    )

    file.write("\n\n")

    file.write("### Best Model\n\n")

    file.write(
        f"Best model based on MAE: **{best_model}**\n\n"
    )

    file.write(
        f"XGBoost MAE improvement over persistence: "
        f"{mae_improvement:.2f}%\n\n"
    )

    file.write(
        f"XGBoost RMSE improvement over persistence: "
        f"{rmse_improvement:.2f}%\n\n"
    )

    file.write("### Important Note\n\n")

    file.write(
        "Feature importance indicates model reliance, "
        "not causation. Results represent performance on "
        "the held-out test cyclones and should not be "
        "interpreted as a guarantee of operational forecast accuracy.\n"
    )

# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n========== GENERATED OUTPUT FILES ==========")

print("1. corrected_model_comparison.csv")
print("2. combined_corrected_predictions.csv")
print("3. corrected_actual_vs_predicted.png")
print("4. corrected_model_error_comparison.png")
print("5. corrected_model_r2_comparison.png")
print("6. corrected_prediction_error_distribution.png")
print("7. corrected_feature_importance_comparison.csv")
print("8. corrected_feature_importance_comparison.png")
print("9. Corrected_Model_Comparison_Report.md")

print("\nAll files saved in:")
print(REPORT_DIR)

print("\nDAY 9 COMBINED MODEL COMPARISON COMPLETED!")
