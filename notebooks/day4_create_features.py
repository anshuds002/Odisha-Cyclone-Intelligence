
import pandas as pd
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_intensity_model_data.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "odisha_feature_engineered.csv"
)

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================

df = pd.read_csv(INPUT_FILE, low_memory=False)

# Convert columns to appropriate data types
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"], errors="coerce", utc=True
)

df["NEWDELHI_WIND"] = pd.to_numeric(
    df["NEWDELHI_WIND"], errors="coerce"
)

df["NEWDELHI_PRES"] = pd.to_numeric(
    df["NEWDELHI_PRES"], errors="coerce"
)

df["wind_speed_kt"] = pd.to_numeric(
    df["wind_speed_kt"], errors="coerce"
)

# Remove invalid records
df = df.dropna(
    subset=["SID", "ISO_TIME", "wind_speed_kt"]
)

# Sort observations chronologically within each cyclone
df = df.sort_values(
    ["SID", "ISO_TIME"]
).copy()

# ==========================================
# 2. CHECK DUPLICATE RECORDS
# ==========================================

duplicates = df.duplicated(
    subset=["SID", "ISO_TIME"]
).sum()

print("Duplicate cyclone-time records:", duplicates)

if duplicates > 0:
    raise ValueError(
        "Duplicate SID and ISO_TIME records found. "
        "Resolve duplicates before feature engineering."
    )

# ==========================================
# 3. EXACT TIMESTAMP-BASED LAG FEATURES
# ==========================================

print("\nGenerating exact timestamp-based lag features...")

for lag in [3, 6]:

    # Extract historical observations
    past = df[
        [
            "SID",
            "ISO_TIME",
            "wind_speed_kt",
            "NEWDELHI_PRES"
        ]
    ].copy()

    # Move historical timestamps forward
    # to match the current observation timestamp
    past["ISO_TIME"] = (
        past["ISO_TIME"] + pd.Timedelta(hours=lag)
    )

    # Rename historical feature columns
    past = past.rename(
        columns={
            "wind_speed_kt": f"previous_wind_{lag}h",
            "NEWDELHI_PRES": f"previous_pressure_{lag}h"
        }
    )

    # Match using cyclone ID and exact timestamp
    df = df.merge(
        past,
        on=["SID", "ISO_TIME"],
        how="left",
        validate="one_to_one"
    )

    print(f"{lag}-hour lag features generated.")

# ==========================================
# 4. WIND SPEED CHANGE FEATURES
# ==========================================

df["wind_change_3h"] = (
    df["wind_speed_kt"] - df["previous_wind_3h"]
)

df["wind_change_6h"] = (
    df["wind_speed_kt"] - df["previous_wind_6h"]
)

# ==========================================
# 5. EXACT 12-HOUR FUTURE WIND TARGET
# ==========================================

future = df[
    ["SID", "ISO_TIME", "wind_speed_kt"]
].copy()

# Shift future timestamps backwards by 12 hours
future["ISO_TIME"] = (
    future["ISO_TIME"] - pd.Timedelta(hours=12)
)

future = future.rename(
    columns={
        "wind_speed_kt": "target_wind_12h"
    }
)

# Match each current observation with its
# wind speed exactly 12 hours in the future
df = df.merge(
    future,
    on=["SID", "ISO_TIME"],
    how="left",
    validate="one_to_one"
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE ENGINEERING ==========")

print("\nDATASET SHAPE:")
print(df.shape)

feature_columns = [
    "previous_wind_3h",
    "previous_wind_6h",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "wind_change_3h",
    "wind_change_6h",
    "target_wind_12h"
]

print("\nFEATURE MISSING VALUES:")
print(df[feature_columns].isnull().sum())

print("\nFEATURE AVAILABILITY:")

for col in feature_columns:
    available = df[col].notna().sum()
    missing = df[col].isna().sum()

    print(
        f"{col}: "
        f"{available} available, "
        f"{missing} missing"
    )

print("\nEXACT 12-HOUR TARGET AVAILABILITY:")
print(
    "Available targets:",
    df["target_wind_12h"].notna().sum()
)

print(
    "Missing targets:",
    df["target_wind_12h"].isna().sum()
)

# ==========================================
# 7. DISPLAY SAMPLE FEATURE DATA
# ==========================================

print("\nSAMPLE FEATURE DATA:")

sample_columns = [
    "SID",
    "ISO_TIME",
    "wind_speed_kt",
    "previous_wind_3h",
    "previous_wind_6h",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "NEWDELHI_PRES",
    "wind_change_3h",
    "wind_change_6h",
    "target_wind_12h"
]

print(
    df[sample_columns]
    .head(20)
    .to_string(index=False)
)

# ==========================================
# 8. SAVE FEATURE-ENGINEERED DATASET
# ==========================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSAVED FILE:")
print(OUTPUT_FILE)

print("\nFEATURE ENGINEERING COMPLETED!")
