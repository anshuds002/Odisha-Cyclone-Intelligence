
# ============================================================
# DAY 7: MODEL PERFORMANCE COMPARISON
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load comparison results
df = pd.read_csv(
    REPORT_DIR / "model_comparison.csv",
    index_col=0
)

print("\n========== MODEL PERFORMANCE COMPARISON ==========")

print(df.round(4))

# Metrics to visualize
metrics = ["MAE", "RMSE", "R2"]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

for ax, metric in zip(axes, metrics):

    values = df[metric]

    bars = ax.bar(
        values.index,
        values.values
    )

    ax.set_title(f"{metric} Comparison")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom"
        )

    ax.grid(axis="y", alpha=0.3)

fig.suptitle(
    "Random Forest vs XGBoost vs Persistence Baseline",
    fontsize=14
)

plt.tight_layout()

# Save chart
output_path = REPORT_DIR / "day7_model_comparison.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nComparison chart saved:")
print(output_path)

print("\n========== STEP 3 COMPLETED ==========")
