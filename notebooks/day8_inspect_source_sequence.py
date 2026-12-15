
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

df = df.sort_values(["SID", "ISO_TIME"])

sid = "1982120N11083"

storm = df[df["SID"] == sid].copy()

storm["previous_time"] = storm["ISO_TIME"].shift(1)
storm["previous_time_2"] = storm["ISO_TIME"].shift(2)

storm["gap_1_hours"] = (
    storm["ISO_TIME"] - storm["previous_time"]
).dt.total_seconds() / 3600

storm["gap_2_hours"] = (
    storm["ISO_TIME"] - storm["previous_time_2"]
).dt.total_seconds() / 3600

columns = [
    "SID",
    "ISO_TIME",
    "wind_speed_kt",
    "NEWDELHI_PRES",
    "previous_time",
    "gap_1_hours",
    "previous_time_2",
    "gap_2_hours"
]

print("\n========== CYCLONE SOURCE SEQUENCE ==========")
print("Cyclone:", sid)
print("Total observations:", len(storm))

print(
    storm[columns].to_string(index=False)
)

print("\n========== SEQUENCE INSPECTION COMPLETED ==========")

