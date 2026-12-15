
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_feature_engineered_v2.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_ml_dataset.csv"
)

# Load engineered dataset
df = pd.read_csv(INPUT_FILE, low_memory=False)

# Candidate model features
feature_columns = [
    "wind_speed_kt",
    "previous_wind_3h",
    "previous_wind_6h",
    "NEWDELHI_PRES",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "wind_change_3h",
    "wind_change_6h",
    "latitude",
    "longitude",
    "distance_from_land",
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos"
]

target_column = "target_wind_12h"

# Keep only rows with a known future target
ml_df = df.dropna(subset=[target_column]).copy()

# Keep identifiers for later cyclone-wise splitting
# and model evaluation, but do not use them as model inputs.
metadata_columns = ["SID", "NAME", "SEASON", "ISO_TIME"]

ml_df = ml_df[
    metadata_columns + feature_columns + [target_column]
].copy()

# Convert features and target to numeric
for col in feature_columns + [target_column]:
    ml_df[col] = pd.to_numeric(ml_df[col], errors="coerce")

print("\n========== MACHINE LEARNING DATASET ==========")

print("\nDATASET SHAPE:")
print(ml_df.shape)

print("\nVALID TARGET RECORDS:")
print(ml_df[target_column].notna().sum())

print("\nFEATURE MISSING VALUES:")
print(ml_df[feature_columns].isnull().sum())

print("\nTARGET STATISTICS:")
print(ml_df[target_column].describe())

print("\nFEATURE COLUMNS:")
print(feature_columns)

print("\nSAMPLE DATA:")
print(ml_df.head(10).to_string(index=False))

# Save without filling missing feature values.
ml_df.to_csv(OUTPUT_FILE, index=False)

print("\nSAVED FILE:")
print(OUTPUT_FILE)

print("\nMACHINE LEARNING DATASET PREPARATION COMPLETED!")
