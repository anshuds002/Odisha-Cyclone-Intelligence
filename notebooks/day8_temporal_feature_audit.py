
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================================
# DAY 8 - TEMPORAL FEATURE VALIDATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    ROOT / "data" / "processed"
    / "odisha_intensity_model_data.csv"
)

MODEL_PATH = (
    ROOT / "data" / "processed"
    / "odisha_ml_dataset.csv"
)

OUTPUT_DIR = ROOT / "reports" / "model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "day8_temporal_feature_audit.csv"


# =====================================================
# 1. LOAD DATA
# =====================================================

print("\n========== LOADING DATASETS ==========")

source = pd.read_csv(SOURCE_PATH)
model = pd.read_csv(MODEL_PATH)

for df in [source, model]:
    df["ISO_TIME"] = pd.to_datetime(
        df["ISO_TIME"], utc=True, errors="coerce"
    )

print("Source dataset:", source.shape)
print("ML dataset:", model.shape)


# =====================================================
# 2. PREPARE SOURCE DATA
# =====================================================

source = source.dropna(
    subset=["SID", "ISO_TIME", "wind_speed_kt"]
).copy()

source = source.sort_values(
    ["SID", "ISO_TIME"]
).copy()

if source.duplicated(["SID", "ISO_TIME"]).any():
    raise ValueError("Duplicate source cyclone-time records found.")

for col in ["wind_speed_kt", "NEWDELHI_PRES"]:
    source[col] = pd.to_numeric(
        source[col], errors="coerce"
    )

# Exact lookup by cyclone and timestamp
lookup = source.set_index(["SID", "ISO_TIME"])


# =====================================================
# 3. RECONSTRUCT HISTORICAL FEATURES
# =====================================================

print("\n========== RECONSTRUCTING PAST FEATURES ==========")

audit = model[[
    "SID",
    "ISO_TIME",
    "wind_speed_kt",
    "NEWDELHI_PRES",
    "previous_wind_3h",
    "previous_wind_6h",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "wind_change_3h",
    "wind_change_6h"
]].copy()

audit = audit.reset_index(drop=True)

def get_past_value(sid, timestamp, hours, column):

    past_time = timestamp - pd.Timedelta(hours=hours)

    key = (sid, past_time)

    try:
        return lookup.at[key, column]
    except KeyError:
        return np.nan


for hours in [3, 6]:

    audit[f"expected_wind_{hours}h"] = [
        get_past_value(sid, time, hours, "wind_speed_kt")
        for sid, time in zip(audit["SID"], audit["ISO_TIME"])
    ]

    audit[f"expected_pressure_{hours}h"] = [
        get_past_value(sid, time, hours, "NEWDELHI_PRES")
        for sid, time in zip(audit["SID"], audit["ISO_TIME"])
    ]


# =====================================================
# 4. COMPARE ACTUAL AND EXPECTED VALUES
# =====================================================

print("\n========== CHECKING FEATURE ALIGNMENT ==========")

checks = {
    "previous_wind_3h": "expected_wind_3h",
    "previous_wind_6h": "expected_wind_6h",
    "previous_pressure_3h": "expected_pressure_3h",
    "previous_pressure_6h": "expected_pressure_6h"
}

results = []

for actual_col, expected_col in checks.items():

    actual = pd.to_numeric(
        audit[actual_col], errors="coerce"
    )

    expected = pd.to_numeric(
        audit[expected_col], errors="coerce"
    )

    both_missing = actual.isna() & expected.isna()
    both_present = actual.notna() & expected.notna()

    equal = pd.Series(False, index=audit.index)

    equal.loc[both_present] = np.isclose(
        actual.loc[both_present],
        expected.loc[both_present],
        rtol=0,
        atol=0.000001
    )

    matched = both_missing | equal

    mismatch_count = (~matched).sum()

    results.append({
        "feature": actual_col,
        "total_rows": len(audit),
        "matched_rows": int(matched.sum()),
        "mismatched_rows": int(mismatch_count),
        "accuracy_percentage": round(
            matched.mean() * 100, 2
        )
    })

    print(f"\n{actual_col}")
    print("Matched:", matched.sum())
    print("Mismatched:", mismatch_count)
    print(f"Accuracy: {matched.mean() * 100:.2f}%")


# =====================================================
# 5. CHECK WIND CHANGE CALCULATIONS
# =====================================================

print("\n========== CHECKING WIND CHANGE FORMULAS ==========")

for hours in [3, 6]:

    previous_col = f"previous_wind_{hours}h"
    change_col = f"wind_change_{hours}h"

    expected_change = (
        audit["wind_speed_kt"] - audit[previous_col]
    )

    actual_change = audit[change_col]

    valid = (
        expected_change.notna()
        & actual_change.notna()
    )

    matched = np.isclose(
        actual_change[valid],
        expected_change[valid],
        rtol=0,
        atol=0.000001
    )

    print(f"\n{change_col}")
    print("Comparable rows:", valid.sum())
    print("Correct calculations:", matched.sum())
    print("Incorrect calculations:", (~matched).sum())


# =====================================================
# 6. SAVE AUDIT RESULTS
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n========== FINAL TEMPORAL AUDIT ==========")

print(results_df.to_string(index=False))

print("\nReport saved:")
print(OUTPUT_PATH)

print("\n========== TEMPORAL AUDIT COMPLETED ==========")

