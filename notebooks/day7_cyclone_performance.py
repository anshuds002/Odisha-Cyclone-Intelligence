
# ============================================================
# DAY 7: CYCLONE-WISE MODEL PERFORMANCE ANALYSIS
# ============================================================

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD PREDICTIONS
# ------------------------------------------------------------

file_path = REPORT_DIR / "xgboost_predictions.csv"

df = pd.read_csv(file_path)

print("\n========== CYCLONE-WISE PERFORMANCE ==========")

print("Dataset shape:", df.shape)

# ------------------------------------------------------------
# 3. CALCULATE ERRORS
# ------------------------------------------------------------

df["error"] = (
    df["actual_wind_12h"] -
    df["predicted_wind_12h"]
)

df["absolute_error"] = df["error"].abs()

df["squared_error"] = df["error"] ** 2

# ------------------------------------------------------------
# 4. GROUP BY CYCLONE
# ------------------------------------------------------------

results = []

for sid, group in df.groupby("SID"):

    actual = group["actual_wind_12h"]

    predicted = group["predicted_wind_12h"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mean_error = (
        actual - predicted
    ).mean()

    results.append({
        "SID": sid,
        "observations": len(group),
        "mean_actual_wind": actual.mean(),
        "MAE": mae,
        "RMSE": rmse,
        "mean_error": mean_error
    })

cyclone_results = pd.DataFrame(results)

# ------------------------------------------------------------
# 5. SORT RESULTS
# ------------------------------------------------------------

cyclone_results = cyclone_results.sort_values(
    by="MAE",
    ascending=True
)

print("\nTotal cyclones evaluated:",
      len(cyclone_results))

print("\n========== BEST PERFORMING CYCLONES ==========")

print(
    cyclone_results.head(10).round(3).to_string(index=False)
)

print("\n========== WORST PERFORMING CYCLONES ==========")

print(
    cyclone_results.tail(10).sort_values(
        by="MAE",
        ascending=False
    ).round(3).to_string(index=False)
)

# ------------------------------------------------------------
# 6. OVERALL CYCLONE-WISE SUMMARY
# ------------------------------------------------------------

print("\n========== CYCLONE MAE SUMMARY ==========")

print(
    cyclone_results["MAE"].describe().round(3)
)

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

output_path = REPORT_DIR / "day7_cyclone_wise_performance.csv"

cyclone_results.to_csv(
    output_path,
    index=False
)

print("\nResults saved:", output_path)

print("\n========== STEP 5 COMPLETED ==========")
