
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILE = (
    ROOT / "data" / "processed"
    / "odisha_intensity_model_data.csv"
)

df = pd.read_csv(FILE)

df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"], utc=True, errors="coerce"
)

df = df.dropna(
    subset=["SID", "ISO_TIME", "wind_speed_kt"]
).copy()

df = df.sort_values(["SID", "ISO_TIME"])

df["previous_time"] = (
    df.groupby("SID")["ISO_TIME"].shift(1)
)

df["interval_hours"] = (
    df["ISO_TIME"] - df["previous_time"]
).dt.total_seconds() / 3600

intervals = df["interval_hours"].dropna()

print("\n========== OBSERVATION INTERVAL ANALYSIS ==========")

print("\nINTERVAL DISTRIBUTION:")
print(intervals.value_counts().sort_index().to_string())

print("\nINTERVAL SUMMARY:")
print(intervals.describe())

print("\nEXACT 3-HOUR INTERVALS:")
print((intervals == 3).sum())

print("\nNON-3-HOUR INTERVALS:")
print((intervals != 3).sum())

print("\nEXACT 6-HOUR INTERVALS:")
print((intervals == 6).sum())

print("\n========== ANALYSIS COMPLETED ==========")
