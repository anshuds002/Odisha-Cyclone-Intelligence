
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPORT = ROOT / "reports" / "model_evaluation"
DATA = ROOT / "data" / "processed"

mismatches = pd.read_csv(
    REPORT / "day8_temporal_mismatch_details.csv"
)

engineered = pd.read_csv(
    DATA / "odisha_feature_engineered_v2.csv"
)

engineered["ISO_TIME"] = pd.to_datetime(
    engineered["ISO_TIME"], utc=True
)

mismatches["ISO_TIME"] = pd.to_datetime(
    mismatches["ISO_TIME"], utc=True
)

features = [
    "previous_wind_3h",
    "previous_wind_6h",
    "previous_pressure_3h",
    "previous_pressure_6h"
]

# Keep unique cyclone-time records from mismatch report
keys = mismatches[["SID", "ISO_TIME"]].drop_duplicates()

comparison = keys.merge(
    engineered[["SID", "ISO_TIME"] + features],
    on=["SID", "ISO_TIME"],
    how="left",
    validate="one_to_one"
)

print("\n========== ENGINEERED DATASET COMPARISON ==========")

print("Mismatch observations:", len(keys))

print("\nMissing values in engineered dataset:")
print(comparison[features].isna().sum())

print("\nFirst 20 affected observations:")
print(comparison.head(20).to_string(index=False))

print("\n========== COMPARISON COMPLETED ==========")
