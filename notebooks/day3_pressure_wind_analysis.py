
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "odisha_cyclone_tracks_final.csv"
)

OUTPUT_DIR = BASE_DIR / "reports" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------
print("Loading cyclone dataset...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

# Convert columns to numeric
for col in ["LAT", "LON", "NEWDELHI_WIND", "NEWDELHI_PRES"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# --------------------------------------------------
# 3. Select Odisha screening region
# --------------------------------------------------
regional = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
].copy()

# Keep rows where both wind and pressure are available
paired_data = regional.dropna(
    subset=["NEWDELHI_WIND", "NEWDELHI_PRES"]
).copy()

print("\nDATA SUMMARY")
print("Regional observations:", len(regional))
print("Observations with both wind and pressure:", len(paired_data))
print("Unique cyclones:", paired_data["SID"].nunique())

# --------------------------------------------------
# 4. Calculate correlation
# --------------------------------------------------
pearson_corr = paired_data["NEWDELHI_PRES"].corr(
    paired_data["NEWDELHI_WIND"],
    method="pearson"
)

spearman_corr = paired_data["NEWDELHI_PRES"].corr(
    paired_data["NEWDELHI_WIND"],
    method="spearman"
)

print("\nCORRELATION RESULTS")
print("Pearson correlation:", round(pearson_corr, 4))
print("Spearman correlation:", round(spearman_corr, 4))

# --------------------------------------------------
# 5. Create scatter plot
# --------------------------------------------------
plt.figure(figsize=(10, 6))

plt.scatter(
    paired_data["NEWDELHI_PRES"],
    paired_data["NEWDELHI_WIND"],
    alpha=0.55,
    s=25
)

# Add a simple linear trend line
if len(paired_data) >= 2:
    x = paired_data["NEWDELHI_PRES"].to_numpy()
    y = paired_data["NEWDELHI_WIND"].to_numpy()

    if np.unique(x).size > 1:
        slope, intercept = np.polyfit(x, y, 1)

        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = slope * x_line + intercept

        plt.plot(
            x_line,
            y_line,
            linewidth=2,
            label="Linear trend"
        )

        plt.legend()

plt.title("Cyclone Wind Speed vs Atmospheric Pressure")
plt.xlabel("Atmospheric Pressure (hPa)")
plt.ylabel("Wind Speed (knots)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_wind_vs_pressure.png",
    dpi=300
)

plt.show()
plt.close()

# --------------------------------------------------
# 6. Save correlation results
# --------------------------------------------------
correlation_results = pd.DataFrame({
    "Analysis": [
        "Pearson correlation",
        "Spearman correlation"
    ],
    "Correlation": [
        pearson_corr,
        spearman_corr
    ],
    "Observations": [
        len(paired_data),
        len(paired_data)
    ]
})

correlation_results.to_csv(
    OUTPUT_DIR / "wind_pressure_correlation.csv",
    index=False
)

# --------------------------------------------------
# 7. Print interpretation guidance
# --------------------------------------------------
print("\nINTERPRETATION GUIDE")

if pd.notna(pearson_corr):
    if pearson_corr < -0.5:
        print("Strong negative linear association.")
    elif pearson_corr < -0.3:
        print("Moderate negative linear association.")
    elif pearson_corr < 0:
        print("Weak negative linear association.")
    elif pearson_corr > 0.5:
        print("Strong positive linear association.")
    elif pearson_corr > 0.3:
        print("Moderate positive linear association.")
    else:
        print("Weak linear association or little linear relationship.")

print("\nFiles saved:")
print("06_wind_vs_pressure.png")
print("wind_pressure_correlation.csv")

print("\nPRESSURE AND WIND ANALYSIS COMPLETED!")
