
import pandas as pd
import numpy as np
import os

# -----------------------------------
# 1. LOAD RAW DATA
# -----------------------------------

file_path = "data/raw/ibtracs_ni.csv"

df = pd.read_csv(
    file_path,
    skiprows=[1],
    low_memory=False
)

print("Original Dataset Shape:", df.shape)

# -----------------------------------
# 2. SELECT IMPORTANT COLUMNS
# -----------------------------------

columns = [
    "SID",
    "SEASON",
    "NAME",
    "ISO_TIME",
    "LAT",
    "LON",
    "WMO_WIND",
    "WMO_PRES",
    "BASIN",
    "SUBBASIN",
    "NATURE",
    "TRACK_TYPE",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

df = df[columns].copy()

# -----------------------------------
# 3. INSPECT RAW WIND AND PRESSURE
# -----------------------------------

print("\nOriginal wind values:")
print(df["WMO_WIND"].astype(str).str.strip().value_counts().head(15))

print("\nOriginal pressure values:")
print(df["WMO_PRES"].astype(str).str.strip().value_counts().head(15))

# -----------------------------------
# 4. CONVERT DATE
# -----------------------------------

df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    errors="coerce",
    utc=True
)

# -----------------------------------
# 5. CONVERT NUMERIC COLUMNS
# -----------------------------------

numeric_columns = [
    "LAT",
    "LON",
    "WMO_WIND",
    "WMO_PRES",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].replace(r"^\s*$", np.nan, regex=True),
        errors="coerce"
    )

# -----------------------------------
# 6. CHECK MISSING VALUES
# -----------------------------------

print("\nMissing values after conversion:")
print(df[numeric_columns].isnull().sum())

# -----------------------------------
# 7. REMOVE INVALID DATES
# -----------------------------------

df = df.dropna(subset=["ISO_TIME"])

# -----------------------------------
# 8. REMOVE INVALID COORDINATES
# -----------------------------------

df = df[
    df["LAT"].between(-90, 90) &
    df["LON"].between(-180, 180)
].copy()

# -----------------------------------
# 9. REMOVE DUPLICATE OBSERVATIONS
# -----------------------------------

df = df.drop_duplicates(
    subset=["SID", "ISO_TIME"]
)

# -----------------------------------
# 10. SORT DATA CHRONOLOGICALLY
# -----------------------------------

df = df.sort_values(
    by=["SID", "ISO_TIME"]
).reset_index(drop=True)

# -----------------------------------
# 11. CREATE OUTPUT DIRECTORY
# -----------------------------------

os.makedirs("data/processed", exist_ok=True)

# -----------------------------------
# 12. SAVE CLEAN DATASET
# -----------------------------------

output_path = "data/processed/cyclone_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCLEANING COMPLETED!")

print("Cleaned Dataset Shape:", df.shape)

print("Unique Cyclones:", df["SID"].nunique())

print("Year Range:",
      df["SEASON"].min(),
      "-",
      df["SEASON"].max())

print("\nFinal Missing Values:")
print(df[["WMO_WIND", "WMO_PRES"]].isnull().sum())

# -----------------------------------
# 13. SELECT CYCLONES NEAR ODISHA
# -----------------------------------

# Broad geographical screening area,
# not an official Odisha risk boundary.

odisha_area = (
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
)

# Find storm IDs that entered this area
odisha_sids = df.loc[odisha_area, "SID"].unique()

# Retain their complete tracks
odisha_tracks = df[
    df["SID"].isin(odisha_sids)
].copy()

odisha_tracks.to_csv(
    "data/processed/odisha_cyclone_tracks.csv",
    index=False
)

print("\nODISHA REGIONAL ANALYSIS")

print("Cyclones entering screening area:",
      len(odisha_sids))

print("Complete track observations:",
      odisha_tracks.shape[0])

print("\nCyclones identified:")
print(
    odisha_tracks[
        ["SID", "NAME", "SEASON"]
    ].drop_duplicates().sort_values("SEASON").tail(20)
)

print("\nDAY 2 COMPLETED!")
