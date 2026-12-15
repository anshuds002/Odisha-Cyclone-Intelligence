
# ============================================================
# DAY 7: XGBOOST FEATURE IMPORTANCE
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load feature importance
file_path = REPORT_DIR / "xgboost_feature_importance.csv"

df = pd.read_csv(file_path)

# Sort importance
df = df.sort_values(
    by="importance",
    ascending=True
)

print("\n========== FEATURE IMPORTANCE ==========")

print(df.sort_values(
    by="importance",
    ascending=False
).to_string(index=False))

# Create horizontal bar chart
plt.figure(figsize=(10, 7))

plt.barh(
    df["feature"],
    df["importance"]
)

plt.xlabel("Feature Importance")

plt.ylabel("Features")

plt.title(
    "XGBoost Feature Importance\n"
    "Odisha Cyclone Intelligence"
)

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

# Save chart
output_path = REPORT_DIR / "day7_feature_importance.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFeature importance chart saved:")
print(output_path)

print("\n========== STEP 4 COMPLETED ==========")
