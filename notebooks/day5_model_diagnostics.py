
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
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
    BASE_DIR / "reports" / "model_evaluation"
    / "random_forest_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "reports" / "model_evaluation"
    / "diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD PREDICTIONS
# ==========================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "SID",
    "Actual_Wind_12h",
    "Predicted_Wind_12h",
    "Persistence_Prediction"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required prediction columns are missing.")

df = df.dropna(subset=required_columns).copy()

df["Error"] = (
    df["Predicted_Wind_12h"] - df["Actual_Wind_12h"]
)

df["Absolute_Error"] = df["Error"].abs()

print("\n========== MODEL DIAGNOSTICS ==========")

print("\nTOTAL TEST RECORDS:", len(df))
print("UNIQUE TEST CYCLONES:", df["SID"].nunique())

# ==========================================
# 3. ACTUAL VS PREDICTED PLOT
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    df["Actual_Wind_12h"],
    df["Predicted_Wind_12h"],
    alpha=0.65
)

minimum = min(
    df["Actual_Wind_12h"].min(),
    df["Predicted_Wind_12h"].min()
)

maximum = max(
    df["Actual_Wind_12h"].max(),
    df["Predicted_Wind_12h"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Wind Speed (knots)")
plt.ylabel("Predicted Wind Speed (knots)")
plt.title("Actual vs Predicted Cyclone Wind Speed")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ==========================================
# 4. RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

plt.hist(
    df["Error"],
    bins=25,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero error"
)

plt.xlabel("Prediction Error (knots)")
plt.ylabel("Number of Observations")
plt.title("Random Forest Prediction Error Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_error_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. RANDOM FOREST VS BASELINE
# ==========================================

models = [
    "Random Forest",
    "Persistence Baseline"
]

mae_values = [
    mean_absolute_error(
        df["Actual_Wind_12h"],
        df["Predicted_Wind_12h"]
    ),
    mean_absolute_error(
        df["Actual_Wind_12h"],
        df["Persistence_Prediction"]
    )
]

rmse_values = [
    np.sqrt(mean_squared_error(
        df["Actual_Wind_12h"],
        df["Predicted_Wind_12h"]
    )),
    np.sqrt(mean_squared_error(
        df["Actual_Wind_12h"],
        df["Persistence_Prediction"]
    ))
]

comparison = pd.DataFrame({
    "Model": models,
    "MAE": mae_values,
    "RMSE": rmse_values
})

print("\nMODEL ERROR COMPARISON:")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "model_error_comparison.csv",
    index=False
)

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    mae_values,
    width,
    label="MAE"
)

plt.bar(
    x + width / 2,
    rmse_values,
    width,
    label="RMSE"
)

plt.xticks(x, models)
plt.ylabel("Error (knots)")
plt.title("Random Forest vs Persistence Baseline")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_model_error_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. PERFORMANCE BY WIND SPEED GROUP
# ==========================================

# These are analytical groups for this project,
# not official cyclone intensity classifications.

bins = [-np.inf, 34, 64, np.inf]

labels = [
    "Lower (<34 kt)",
    "Middle (34–<64 kt)",
    "Higher (>=64 kt)"
]

df["Wind_Group"] = pd.cut(
    df["Actual_Wind_12h"],
    bins=bins,
    labels=labels,
    right=False
)

group_results = []

for group, data in df.groupby(
    "Wind_Group",
    observed=False
):
    if len(data) == 0:
        continue

    group_results.append({
        "Wind_Group": str(group),
        "Observations": len(data),
        "MAE": mean_absolute_error(
            data["Actual_Wind_12h"],
            data["Predicted_Wind_12h"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            data["Actual_Wind_12h"],
            data["Predicted_Wind_12h"]
        ))
    })

group_results = pd.DataFrame(group_results)

print("\nPERFORMANCE BY WIND SPEED GROUP:")
print(group_results.to_string(index=False))

group_results.to_csv(
    OUTPUT_DIR / "performance_by_wind_group.csv",
    index=False
)

# ==========================================
# 7. CYCLONE-WISE PERFORMANCE
# ==========================================

cyclone_results = (
    df.groupby("SID")
    .agg(
        observations=("Actual_Wind_12h", "size"),
        actual_mean=("Actual_Wind_12h", "mean"),
        predicted_mean=("Predicted_Wind_12h", "mean"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Error", lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .reset_index()
)

cyclone_results = cyclone_results.sort_values(
    "MAE",
    ascending=False
)

print("\nWORST 10 CYCLONES BY MAE:")
print(cyclone_results.head(10).to_string(index=False))

print("\nBEST 10 CYCLONES BY MAE:")
print(
    cyclone_results.tail(10)
    .sort_values("MAE")
    .to_string(index=False)
)

cyclone_results.to_csv(
    OUTPUT_DIR / "cyclone_wise_performance.csv",
    index=False
)

# ==========================================
# 8. CYCLONE-WISE MAE PLOT
# ==========================================

top_cyclones = cyclone_results.head(10).sort_values("MAE")

plt.figure(figsize=(10, 6))

plt.barh(
    top_cyclones["SID"],
    top_cyclones["MAE"]
)

plt.xlabel("Mean Absolute Error (knots)")
plt.ylabel("Cyclone SID")
plt.title("10 Cyclones with Highest Prediction Error")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_worst_cyclone_errors.png",
    dpi=300
)

plt.close()

# ==========================================
# 9. FINAL METRICS
# ==========================================

print("\n========== FINAL DIAGNOSTIC SUMMARY ==========")

print(
    "Random Forest MAE:",
    round(mae_values[0], 4)
)

print(
    "Random Forest RMSE:",
    round(rmse_values[0], 4)
)

print(
    "Random Forest R2:",
    round(
        r2_score(
            df["Actual_Wind_12h"],
            df["Predicted_Wind_12h"]
        ),
        4
    )
)

print(
    "Mean prediction error:",
    round(df["Error"].mean(), 4)
)

print(
    "Median absolute error:",
    round(df["Absolute_Error"].median(), 4)
)

print("\nALL DIAGNOSTIC FILES SAVED IN:")
print(OUTPUT_DIR)

print("\nMODEL DIAGNOSTICS COMPLETED!")

