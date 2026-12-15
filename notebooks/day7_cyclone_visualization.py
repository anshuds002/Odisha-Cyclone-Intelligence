
# ============================================================
# DAY 7: WORST PERFORMING CYCLONES VISUALIZATION
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load cyclone-wise results
df = pd.read_csv(
    REPORT_DIR / "day7_cyclone_wise_performance.csv"
)

# Select 10 worst-performing cyclones
worst = df.sort_values(
    by="MAE",
    ascending=False
).head(10)

print("\n========== WORST CYCLONES ==========")

print(
    worst[["SID", "observations", "MAE", "RMSE"]]
    .round(3)
    .to_string(index=False)
)

# Create visualization
plt.figure(figsize=(11, 7))

plt.barh(
    worst["SID"].astype(str),
    worst["MAE"]
)

plt.xlabel("Mean Absolute Error (knots)")

plt.ylabel("Cyclone SID")

plt.title(
    "10 Worst Performing Cyclones\n"
    "XGBoost Model"
)

plt.gca().invert_yaxis()

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

# Save chart
output_path = REPORT_DIR / "day7_worst_cyclones.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved:", output_path)

print("\n========== CYCLONE VISUALIZATION COMPLETED ==========")
