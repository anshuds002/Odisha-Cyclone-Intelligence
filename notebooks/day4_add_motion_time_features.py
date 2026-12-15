
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_feature_engineered.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_feature_engineered_v2.csv"
)

# Load engineered dataset
df = pd.read_csv(INPUT_FILE, low_memory=False)

# Convert date
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"], errors="coerce", utc=True
)

# Convert numeric columns
numeric_columns = [
    "LAT", "LON", "DIST2LAND",
    "STORM_SPEED", "STORM_DIR"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# --------------------------------
# 1. LOCATION FEATURES
# --------------------------------

df["latitude"] = df["LAT"]
df["longitude"] = df["LON"]

df["distance_from_land"] = df["DIST2LAND"]

# --------------------------------
# 2. STORM MOVEMENT FEATURES
# --------------------------------

df["storm_speed"] = df["STORM_SPEED"]

# Convert direction into radians
direction_rad = np.deg2rad(df["STORM_DIR"])

# Circular direction representation
df["storm_dir_sin"] = np.sin(direction_rad)
df["storm_dir_cos"] = np.cos(direction_rad)

# --------------------------------
# 3. TIME FEATURES
# --------------------------------

df["month"] = df["ISO_TIME"].dt.month
df["hour"] = df["ISO_TIME"].dt.hour

# Cyclical month features
df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

# Cyclical hour features
df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

# --------------------------------
# 4. CHECK RESULTS
# --------------------------------

new_features = [
    "latitude",
    "longitude",
    "distance_from_land",
    "storm_speed",
    "storm_dir_sin",
    "storm_dir_cos",
    "month",
    "hour",
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos"
]

print("\n========== ADDITIONAL FEATURES ==========")

print("\nDATASET SHAPE:")
print(df.shape)

print("\nNEW FEATURE MISSING VALUES:")
print(df[new_features].isnull().sum())

print("\nNEW FEATURE SAMPLE:")
print(df[new_features].head(10).to_string(index=False))

# Save
df.to_csv(OUTPUT_FILE, index=False)

print("\nSAVED FILE:")
print(OUTPUT_FILE)

print("\nADDITIONAL FEATURE ENGINEERING COMPLETED!")
