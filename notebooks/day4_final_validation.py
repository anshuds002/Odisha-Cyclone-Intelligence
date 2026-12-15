
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_ml_dataset.csv"
)

df = pd.read_csv(INPUT_FILE)

features = [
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

target = "target_wind_12h"

print("\n========== FINAL DATASET VALIDATION ==========")

print("\n1. DATASET SHAPE:")
print(df.shape)

print("\n2. UNIQUE CYCLONES:")
print(df["SID"].nunique())

print("\n3. FEATURE MISSING VALUES:")
print(df[features].isnull().sum())

print("\n4. FEATURE MISSING PERCENTAGE:")
print((df[features].isnull().mean() * 100).round(2))

print("\n5. COMPLETE FEATURE ROWS:")
complete_rows = df[features].notna().all(axis=1).sum()
print(complete_rows)

print("\n6. TARGET WIND SPEED STATISTICS:")
print(df[target].describe())

print("\n7. FINAL TARGET MISSING VALUES:")
print(df[target].isnull().sum())

print("\n8. DUPLICATE RECORDS:")
print(df.duplicated(subset=["SID", "ISO_TIME"]).sum())

print("\nFINAL VALIDATION COMPLETED!")
