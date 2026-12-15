
# ============================================================
# DAY 8: INTENSITY-WISE ERROR VISUALIZATION
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load intensity analysis
df = pd.read_csv(
    REPORT_DIR / "day8_intensity_error_analysis.csv"
)

print("\n========== INTENSITY ERROR VISUALIZATION ==========")

print(df.round(3).to_string(index=False))

# Create MAE chart
plt.figure(figsize=(11, 6))

bars = plt.bar(
    df["intensity_category"],
    df["MAE"]
)

plt.title(
    "XGBoost Prediction Error by Cyclone Intensity"
)

plt.xlabel("Cyclone Intensity Category")

plt.ylabel("Mean Absolute Error (knots)")

plt.xticks(rotation=20, ha="right")

# Add values above bars
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save chart
output_path = REPORT_DIR / "day8_intensity_mae.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved:", output_path)

print("\n========== STEP 2 COMPLETED ==========")
