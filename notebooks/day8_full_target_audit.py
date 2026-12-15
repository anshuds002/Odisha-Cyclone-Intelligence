
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================================
# DAY 8 - FULL DATASET TARGET ALIGNMENT AUDIT
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "data" / "processed" / "odisha_ml_dataset.csv"

TRACKS_PATH = ROOT / "data" / "processed" / "odisha_cyclone_tracks_final.csv"

OUTPUT_DIR = ROOT / "reports" / "model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "day8_full_target_alignment_audit.csv"


# =====================================================
# 1. LOAD DATASETS
# =====================================================

print("\n========== LOADING DATASETS ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"ML dataset not found: {MODEL_PATH}")

if not TRACKS_PATH.exists():
    raise FileNotFoundError(f"Tracks dataset not found: {TRACKS_PATH}")

model = pd.read_csv(MODEL_PATH)
tracks = pd.read_csv(TRACKS_PATH)

print("ML dataset shape:", model.shape)
print("Complete tracks shape:", tracks.shape)


# =====================================================
# 2. VALIDATE REQUIRED COLUMNS
# =====================================================

required_model = [
    "SID",
    "ISO_TIME",
    "target_wind_12h"
]

required_tracks = [
    "SID",
    "ISO_TIME",
    "wind_speed_kt"
]

for col in required_model:
    if col not in model.columns:
        raise ValueError(f"Missing ML dataset column: {col}")

for col in required_tracks:
    if col not in tracks.columns:
        raise ValueError(f"Missing tracks column: {col}")


# =====================================================
# 3. CONVERT DATA TYPES
# =====================================================

model["ISO_TIME"] = pd.to_datetime(
    model["ISO_TIME"], utc=True, errors="coerce"
)

tracks["ISO_TIME"] = pd.to_datetime(
    tracks["ISO_TIME"], utc=True, errors="coerce"
)

model["target_wind_12h"] = pd.to_numeric(
    model["target_wind_12h"], errors="coerce"
)

tracks["wind_speed_kt"] = pd.to_numeric(
    tracks["wind_speed_kt"], errors="coerce"
)

# Remove rows without valid cyclone IDs or timestamps
model = model.dropna(subset=["SID", "ISO_TIME"]).copy()

tracks = tracks.dropna(subset=["SID", "ISO_TIME"]).copy()


# =====================================================
# 4. CREATE EXACT 12-HOUR FUTURE TIMESTAMP
# =====================================================

print("\n========== CREATING FUTURE TIMESTAMPS ==========")

model["future_time"] = model["ISO_TIME"] + pd.Timedelta(hours=12)

print("Future timestamps created.")


# =====================================================
# 5. PREPARE TRACK DATA FOR LOOKUP
# =====================================================

# Group by cyclone and timestamp.
# This also handles duplicate timestamps safely.

future_tracks = (
    tracks.groupby(["SID", "ISO_TIME"], as_index=False)
    .agg(
        future_wind=("wind_speed_kt", "mean"),
        future_wind_count=("wind_speed_kt", "count"),
        future_wind_unique=("wind_speed_kt", "nunique")
    )
)

future_tracks = future_tracks.rename(
    columns={"ISO_TIME": "future_time"}
)

print("Unique cyclone-time records:", len(future_tracks))


# =====================================================
# 6. MATCH EXACT 12-HOUR OBSERVATIONS
# =====================================================

print("\n========== MATCHING 12-HOUR TARGETS ==========")

audit = model.merge(
    future_tracks,
    on=["SID", "future_time"],
    how="left"
)

# A conflicting duplicate timestamp is ambiguous.
audit["status"] = "PENDING"

# No matching future observation
audit.loc[
    audit["future_wind_count"].isna(),
    "status"
] = "NO_FUTURE_OBSERVATION"

# Conflicting wind values at the same future timestamp
audit.loc[
    audit["future_wind_unique"].fillna(0) > 1,
    "status"
] = "AMBIGUOUS_DUPLICATE"

# Target value is missing
audit.loc[
    audit["target_wind_12h"].isna(),
    "status"
] = "MISSING_TARGET"

# Compare only valid, unambiguous matches
valid = (
    audit["target_wind_12h"].notna()
    & audit["future_wind"].notna()
    & (audit["future_wind_unique"] <= 1)
)

audit.loc[
    valid,
    "difference"
] = (
    audit.loc[valid, "target_wind_12h"]
    - audit.loc[valid, "future_wind"]
)

# Floating point tolerance
tolerance = 0.01

audit.loc[
    valid & (audit["difference"].abs() <= tolerance),
    "status"
] = "MATCH"

audit.loc[
    valid & (audit["difference"].abs() > tolerance),
    "status"
] = "MISMATCH"


# =====================================================
# 7. PRINT AUDIT SUMMARY
# =====================================================

print("\n========== FULL TARGET ALIGNMENT AUDIT ==========")

print("Total ML observations:", len(audit))

print("\nSTATUS SUMMARY")

summary = audit["status"].value_counts()

print(summary.to_string())

matches = (audit["status"] == "MATCH").sum()
mismatches = (audit["status"] == "MISMATCH").sum()
no_future = (audit["status"] == "NO_FUTURE_OBSERVATION").sum()
missing = (audit["status"] == "MISSING_TARGET").sum()
ambiguous = (audit["status"] == "AMBIGUOUS_DUPLICATE").sum()

print("\n========== FINAL COUNTS ==========")

print("Correct target matches:", matches)
print("Target mismatches:", mismatches)
print("No future observation:", no_future)
print("Missing target values:", missing)
print("Ambiguous duplicate timestamps:", ambiguous)


# =====================================================
# 8. CALCULATE MATCH ACCURACY
# =====================================================

comparable = matches + mismatches

if comparable > 0:
    accuracy = (matches / comparable) * 100
else:
    accuracy = 0

print("\n========== TARGET ALIGNMENT ACCURACY ==========")

print(f"Comparable observations: {comparable}")
print(f"Correct alignment: {accuracy:.2f}%")


# =====================================================
# 9. DISPLAY MISMATCH EXAMPLES
# =====================================================

print("\n========== FIRST 20 MISMATCHES ==========")

mismatch_rows = audit[
    audit["status"] == "MISMATCH"
][
    [
        "SID",
        "ISO_TIME",
        "future_time",
        "target_wind_12h",
        "future_wind",
        "difference"
    ]
]

if len(mismatch_rows) > 0:
    print(mismatch_rows.head(20).to_string(index=False))
else:
    print("No mismatches found.")


# =====================================================
# 10. SAVE COMPLETE AUDIT
# =====================================================

audit.to_csv(OUTPUT_PATH, index=False)

print("\n========== AUDIT FILE SAVED ==========")
print(OUTPUT_PATH)

print("\n========== DAY 8 FULL AUDIT COMPLETED ==========")
