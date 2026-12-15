
# ============================================================
# DAY 8: ERROR ANALYSIS BY WIND INTENSITY
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load XGBoost predictions
df = pd.read_csv(
    REPORT_DIR / "xgboost_predictions.csv"
)

print("\n========== DAY 8 ERROR ANALYSIS ==========")

print("Dataset shape:", df.shape)

# Calculate prediction errors
df["error"] = (
    df["actual_wind_12h"] -
    df["predicted_wind_12h"]
)

df["absolute_error"] = df["error"].abs()

df["squared_error"] = df["error"] ** 2

# Divide observations into wind intensity groups
bins = [0, 33, 63, 82, float("inf")]

labels = [
    "Depression / Deep Depression",
    "Cyclonic Storm",
    "Severe Cyclonic Storm",
    "Very Severe / Higher"
]

df["intensity_category"] = pd.cut(
    df["actual_wind_12h"],
    bins=bins,
    labels=labels,
    right=False
)

# Calculate category-wise performance
results = []

for category, group in df.groupby(
    "intensity_category",
    observed=False
):

    if len(group) == 0:
        continue

    mae = mean_absolute_error(
        group["actual_wind_12h"],
        group["predicted_wind_12h"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            group["actual_wind_12h"],
            group["predicted_wind_12h"]
        )
    )

    mean_error = group["error"].mean()

    results.append({
        "intensity_category": str(category),
        "observations": len(group),
        "MAE": mae,
        "RMSE": rmse,
        "mean_error": mean_error
    })

summary = pd.DataFrame(results)

print("\n========== INTENSITY-WISE PERFORMANCE ==========")

print(summary.round(3).to_string(index=False))

# Save results
output_path = REPORT_DIR / "day8_intensity_error_analysis.csv"

summary.to_csv(output_path, index=False)

print("\nResults saved:", output_path)

print("\n========== DAY 8 STEP 1 COMPLETED ==========")
