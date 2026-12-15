
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

TRACK_FILE = BASE_DIR / "data" / "processed" / "odisha_cyclone_tracks_final.csv"

EDA_DIR = BASE_DIR / "reports" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load final dataset
# --------------------------------------------------
print("Loading final cyclone dataset...")

df = pd.read_csv(TRACK_FILE, low_memory=False)

df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"], errors="coerce", utc=True
)

numeric_cols = [
    "SEASON", "LAT", "LON",
    "NEWDELHI_WIND", "NEWDELHI_PRES"
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nDATASET INFORMATION")
print("Shape:", df.shape)
print("Unique cyclones:", df["SID"].nunique())

# --------------------------------------------------
# 3. Cyclone frequency by year
# --------------------------------------------------
yearly_cyclones = (
    df.groupby("SEASON")["SID"]
    .nunique()
    .reset_index(name="cyclone_count")
    .dropna(subset=["SEASON"])
)

yearly_cyclones["SEASON"] = yearly_cyclones["SEASON"].astype(int)

yearly_cyclones.to_csv(
    EDA_DIR / "cyclone_frequency_by_year.csv",
    index=False
)

plt.figure(figsize=(14, 6))

plt.plot(
    yearly_cyclones["SEASON"],
    yearly_cyclones["cyclone_count"],
    marker="o",
    linewidth=1.5
)

plt.title("Cyclone Frequency by Year")
plt.xlabel("Year")
plt.ylabel("Number of Unique Cyclones")
plt.xticks(
    np.arange(
        yearly_cyclones["SEASON"].min(),
        yearly_cyclones["SEASON"].max() + 1,
        10
    ),
    rotation=45
)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(EDA_DIR / "01_cyclone_frequency.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 4. Wind speed distribution
# --------------------------------------------------
wind_data = df["NEWDELHI_WIND"].dropna()

print("\nWIND SPEED STATISTICS (KNOTS)")
print(wind_data.describe())

plt.figure(figsize=(10, 6))

plt.hist(
    wind_data,
    bins=25,
    edgecolor="black"
)

plt.title("Distribution of New Delhi Wind Speed")
plt.xlabel("Wind Speed (knots)")
plt.ylabel("Number of Observations")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(EDA_DIR / "02_wind_distribution.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 5. Strongest cyclones by recorded wind speed
# --------------------------------------------------
storm_summary = (
    df.groupby("SID")
    .agg(
        SEASON=("SEASON", "first"),
        NAME=("NAME", "first"),
        max_wind=("NEWDELHI_WIND", "max"),
        min_pressure=("NEWDELHI_PRES", "min")
    )
    .reset_index()
)

storm_summary["NAME"] = (
    storm_summary["NAME"].fillna("UNNAMED")
)

strongest_cyclones = (
    storm_summary
    .dropna(subset=["max_wind"])
    .sort_values("max_wind", ascending=False)
    .head(15)
)

strongest_cyclones.to_csv(
    EDA_DIR / "top_15_strongest_cyclones.csv",
    index=False
)

print("\nTOP 15 CYCLONES BY RECORDED NEW DELHI WIND")
print(strongest_cyclones.to_string(index=False))

plt.figure(figsize=(12, 7))

labels = (
    strongest_cyclones["NAME"].astype(str)
    + " ("
    + strongest_cyclones["SEASON"].astype("Int64").astype(str)
    + ")"
)

plt.barh(
    labels[::-1],
    strongest_cyclones["max_wind"].iloc[::-1]
)

plt.title("Top 15 Strongest Cyclones by Recorded Wind")
plt.xlabel("Maximum Wind Speed (knots)")
plt.ylabel("Cyclone")
plt.tight_layout()

plt.savefig(EDA_DIR / "03_top_strongest_cyclones.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 6. Pressure distribution
# --------------------------------------------------
pressure_data = df["NEWDELHI_PRES"].dropna()

print("\nPRESSURE STATISTICS (hPa)")
print(pressure_data.describe())

plt.figure(figsize=(10, 6))

plt.hist(
    pressure_data,
    bins=25,
    edgecolor="black"
)

plt.title("Distribution of New Delhi Atmospheric Pressure")
plt.xlabel("Pressure (hPa)")
plt.ylabel("Number of Observations")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(EDA_DIR / "04_pressure_distribution.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 7. Map of regional wind observations
# --------------------------------------------------
regional_points = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90) &
    df["NEWDELHI_WIND"].notna()
].copy()

print("\nREGIONAL WIND OBSERVATIONS:", len(regional_points))
print(
    "Cyclones represented:",
    regional_points["SID"].nunique()
)

plt.figure(figsize=(10, 8))

scatter = plt.scatter(
    regional_points["LON"],
    regional_points["LAT"],
    c=regional_points["NEWDELHI_WIND"],
    cmap="plasma",
    s=18,
    alpha=0.75
)

plt.colorbar(
    scatter,
    label="Wind Speed (knots)"
)

plt.title("Cyclone Wind Observations in Odisha Screening Region")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.xlim(80, 90)
plt.ylim(15, 23)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(EDA_DIR / "05_odisha_regional_wind_map.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 8. Save overall storm summary
# --------------------------------------------------
storm_summary.to_csv(
    EDA_DIR / "cyclone_summary.csv",
    index=False
)

print("\n========== DAY 3 EDA COMPLETED ==========")
print("Charts and CSV reports saved in:", EDA_DIR)

