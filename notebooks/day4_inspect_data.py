
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Input dataset
INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "odisha_intensity_model_data.csv"
)

# Load dataset
df = pd.read_csv(INPUT_FILE, low_memory=False)

# Convert date column
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    errors="coerce",
    utc=True
)

# Sort by cyclone and observation time
df = df.sort_values(["SID", "ISO_TIME"]).copy()

print("\n========== DAY 4: DATA INSPECTION ==========")

# 1. Dataset information
print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 2. Missing values
print("\nMISSING VALUES:")
print(
    df[["SID", "ISO_TIME", "NEWDELHI_WIND", "NEWDELHI_PRES"]]
    .isnull()
    .sum()
)

# 3. Calculate time difference between observations
df["TIME_GAP_HOURS"] = (
    df.groupby("SID")["ISO_TIME"]
    .diff()
    .dt.total_seconds() / 3600
)

print("\nOBSERVATION TIME INTERVALS:")
print(df["TIME_GAP_HOURS"].value_counts().sort_index().head(20))

# 4. Time interval summary
print("\nTIME GAP SUMMARY:")
print(df["TIME_GAP_HOURS"].describe())

# 5. Number of observations per cyclone
observations = df.groupby("SID").size()

print("\nOBSERVATIONS PER CYCLONE:")
print(observations.describe())

# 6. Display sample observations
print("\nSAMPLE DATA:")
print(
    df[
        ["SID", "NAME", "ISO_TIME", "LAT", "LON",
         "NEWDELHI_WIND", "NEWDELHI_PRES"]
    ].head(15).to_string(index=False)
)

print("\nDATA INSPECTION COMPLETED!")
