
# ============================================================
# DAY 8: HIGH PREDICTION ERROR ANALYSIS
# ============================================================

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load predictions
df = pd.read_csv(
    REPORT_DIR / "xgboost_predictions.csv"
)

print("\n========== HIGH ERROR ANALYSIS ==========")

# Calculate errors
df["error"] = (
    df["actual_wind_12h"] -
    df["predicted_wind_12h"]
)

df["absolute_error"] = df["error"].abs()

# Identify 20 largest errors
high_errors = df.sort_values(
    by="absolute_error",
    ascending=False
).head(20)

# Display important columns
columns = [
    "SID",
    "actual_wind_12h",
    "predicted_wind_12h",
    "current_wind_speed",
    "error",
    "absolute_error"
]

print("\n========== TOP 20 HIGH ERROR OBSERVATIONS ==========")

print(
    high_errors[columns]
    .round(3)
    .to_string(index=False)
)

# Save results
output_path = REPORT_DIR / "day8_high_error_observations.csv"

high_errors[columns].to_csv(
    output_path,
    index=False
)

print("\nResults saved:", output_path)

print("\n========== STEP 3 COMPLETED ==========")
