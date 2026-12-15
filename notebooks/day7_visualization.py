
# ============================================================
# DAY 7: ACTUAL VS PREDICTED WIND SPEED
# Odisha Cyclone Intelligence
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD XGBOOST PREDICTIONS
# ------------------------------------------------------------

file_path = REPORT_DIR / "xgboost_predictions.csv"

df = pd.read_csv(file_path)

print("\n========== DAY 7 VISUALIZATION ==========")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

# ------------------------------------------------------------
# 3. SELECT ACTUAL AND PREDICTED VALUES
# ------------------------------------------------------------

actual = df["actual_wind_12h"]

predicted = df["predicted_wind_12h"]

# ------------------------------------------------------------
# 4. CREATE SCATTER PLOT
# ------------------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.6,
    label="XGBoost Predictions"
)

# Perfect prediction reference line

minimum = min(actual.min(), predicted.min())

maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Wind Speed (knots)")

plt.ylabel("Predicted Wind Speed (knots)")

plt.title(
    "Actual vs Predicted Cyclone Wind Speed\n"
    "XGBoost Model - 12 Hour Prediction"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

# ------------------------------------------------------------
# 5. SAVE CHART
# ------------------------------------------------------------

output_path = REPORT_DIR / "day7_actual_vs_predicted.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved successfully:")
print(output_path)

print("\n========== STEP 1 COMPLETED ==========")

# ============================================================
# STEP 2: PREDICTION ERROR DISTRIBUTION
# ============================================================

# Calculate prediction errors

errors = actual - predicted

print("\n========== PREDICTION ERROR ANALYSIS ==========")

print("Mean Error:", round(errors.mean(), 4))

print("Mean Absolute Error:", round(errors.abs().mean(), 4))

print("Maximum Error:", round(errors.max(), 4))

print("Minimum Error:", round(errors.min(), 4))

# Create histogram

plt.figure(figsize=(9, 6))

plt.hist(
    errors,
    bins=25,
    edgecolor="black",
    alpha=0.75
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero Error"
)

plt.xlabel("Prediction Error (knots)")

plt.ylabel("Frequency")

plt.title("XGBoost Prediction Error Distribution")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

# Save chart

error_path = REPORT_DIR / "day7_prediction_error.png"

plt.savefig(
    error_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nError distribution saved:", error_path)

print("\n========== STEP 2 COMPLETED ==========")

