
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "raw" / "ibtracs_ni.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TRACK_OUTPUT = PROCESSED_DIR / "odisha_cyclone_tracks_final.csv"
MODEL_OUTPUT = PROCESSED_DIR / "odisha_intensity_model_data.csv"

# --------------------------------------------------
# 2. Load original IBTrACS data
# --------------------------------------------------
print("Loading IBTrACS dataset...")

df = pd.read_csv(
    RAW_FILE,
    skiprows=[1],
    low_memory=False
)

print("Original dataset shape:", df.shape)

# --------------------------------------------------
# 3. Select required columns
# --------------------------------------------------
columns = [
    "SID",
    "SEASON",
    "NAME",
    "ISO_TIME",
    "LAT",
    "LON",
    "NEWDELHI_WIND",
    "NEWDELHI_PRES",
    "NEWDELHI_GRADE",
    "BASIN",
    "SUBBASIN",
    "NATURE",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

# Keep only columns that exist in the downloaded file
available_columns = [col for col in columns if col in df.columns]
df = df[available_columns].copy()

# --------------------------------------------------
# 4. Clean dates and numeric columns
# --------------------------------------------------
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    errors="coerce",
    utc=True
)

numeric_columns = [
    "SEASON",
    "LAT",
    "LON",
    "NEWDELHI_WIND",
    "NEWDELHI_PRES",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows without essential storm identity, date or coordinates
df = df.dropna(subset=["SID", "ISO_TIME", "LAT", "LON"])

# Remove invalid geographic coordinates
df = df[
    df["LAT"].between(-90, 90) &
    df["LON"].between(0, 360)
].copy()

# Remove duplicate observations for the same cyclone and time
df = df.drop_duplicates(
    subset=["SID", "ISO_TIME"]
)

df = df.sort_values(
    ["SID", "ISO_TIME"]
).reset_index(drop=True)

print("Cleaned full dataset shape:", df.shape)

# --------------------------------------------------
# 5. Identify observations inside the Odisha region
# --------------------------------------------------
# This is a broad geographic screening box.
# It is NOT an official Odisha landfall boundary.

regional = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
].copy()

regional_sids = regional["SID"].unique()

print("Regional observations:", len(regional))
print("Cyclones entering screening region:", len(regional_sids))

# --------------------------------------------------
# 6. Retain the complete tracks of those cyclones
# --------------------------------------------------
tracks = df[
    df["SID"].isin(regional_sids)
].copy()

# Standardized intensity columns
# Original New Delhi wind is in knots.
tracks["wind_speed_kt"] = tracks["NEWDELHI_WIND"]

# Convert knots to metres per second
tracks["wind_speed_ms"] = (
    tracks["NEWDELHI_WIND"] * 0.514444
)

# New Delhi pressure is in millibars (hPa)
tracks["pressure_hpa"] = tracks["NEWDELHI_PRES"]

# Flag observations physically inside the screening box
tracks["is_regional_point"] = (
    tracks["LAT"].between(15, 23) &
    tracks["LON"].between(80, 90)
)

# --------------------------------------------------
# 7. Save complete tracks
# --------------------------------------------------
tracks.to_csv(TRACK_OUTPUT, index=False)

# --------------------------------------------------
# 8. Create a separate intensity-observation dataset
# --------------------------------------------------
# Keep only rows with an observed New Delhi wind value.
# Missing wind values are NOT replaced with zero.

model_data = tracks.dropna(
    subset=["wind_speed_kt"]
).copy()

model_data.to_csv(MODEL_OUTPUT, index=False)

# --------------------------------------------------
# 9. Print final report
# --------------------------------------------------
print("\n========== FINAL DATASET REPORT ==========")

print("\nComplete Odisha-related tracks:")
print("Rows:", len(tracks))
print("Unique cyclones:", tracks["SID"].nunique())

print("\nIntensity observations:")
print("Rows:", len(model_data))
print("Unique cyclones:", model_data["SID"].nunique())

print("\nMissing intensity values in complete tracks:")
print(tracks["wind_speed_kt"].isna().sum())

print("\nAvailable intensity values:")
print(model_data["wind_speed_kt"].notna().sum())

print("\nWind speed range (knots):")
print(model_data["wind_speed_kt"].describe())

print("\nPressure availability:")
print(model_data["pressure_hpa"].notna().sum())

print("\nFiles saved:")
print(TRACK_OUTPUT)
print(MODEL_OUTPUT)

print("\nDAY 2 FINAL DATASET CREATED SUCCESSFULLY!")
