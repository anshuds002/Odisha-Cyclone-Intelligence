
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================================
# DAY 8 - STEP 2: FEATURE LEAKAGE AUDIT
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "odisha_ml_dataset.csv"

OUTPUT_DIR = ROOT / "reports" / "model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "day8_feature_leakage_audit.csv"


# =====================================================
# 1. DEFINE MODEL FEATURES AND TARGET
# =====================================================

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


# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\n========== LOADING ML DATASET ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# =====================================================
# 3. CHECK REQUIRED COLUMNS
# =====================================================

print("\n========== CHECKING REQUIRED COLUMNS ==========")

required_columns = feature_columns + [target_column, "SID"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("Missing columns:", missing_columns)
    raise ValueError("Required columns are missing.")

print("All 15 features and target column are present.")


# =====================================================
# 4. CHECK TARGET IS NOT AN INPUT FEATURE
# =====================================================

print("\n========== TARGET INCLUSION CHECK ==========")

if target_column in feature_columns:
    print("WARNING: Target is included in feature list!")
else:
    print("PASS: Target is not included in feature list.")


# =====================================================
# 5. CHECK SUSPICIOUS FEATURE NAMES
# =====================================================

print("\n========== SUSPICIOUS FEATURE NAME CHECK ==========")

suspicious_words = [
    "target",
    "future",
    "next",
    "lead",
    "t_plus",
    "12h",
    "ahead"
]

suspicious_features = [
    col for col in feature_columns
    if any(word in col.lower() for word in suspicious_words)
]

if suspicious_features:
    print("WARNING: Review these feature names:")
    print(suspicious_features)
else:
    print("PASS: No obviously future-related feature names found.")


# =====================================================
# 6. CONVERT FEATURES AND TARGET TO NUMERIC
# =====================================================

for col in feature_columns + [target_column]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# =====================================================
# 7. CHECK DIRECT FEATURE-TARGET EQUALITY
# =====================================================

print("\n========== DIRECT TARGET LEAKAGE CHECK ==========")

equality_results = []

for col in feature_columns:

    valid = df[col].notna() & df[target_column].notna()

    equal_count = np.isclose(
        df.loc[valid, col],
        df.loc[valid, target_column],
        rtol=0,
        atol=0.000001
    ).sum()

    valid_count = valid.sum()

    percentage = (
        equal_count / valid_count * 100
        if valid_count > 0 else 0
    )

    equality_results.append({
        "feature": col,
        "equal_to_target_count": int(equal_count),
        "valid_observations": int(valid_count),
        "equality_percentage": round(percentage, 2)
    })

    print(
        f"{col}: {equal_count}/{valid_count} "
        f"({percentage:.2f}%)"
    )


# =====================================================
# 8. CHECK FEATURE-TARGET CORRELATION
# =====================================================

print("\n========== FEATURE-TARGET CORRELATION ==========")

correlation_results = []

for col in feature_columns:

    valid = df[[col, target_column]].dropna()

    if len(valid) > 1:
        correlation = valid[col].corr(valid[target_column])
    else:
        correlation = np.nan

    correlation_results.append({
        "feature": col,
        "correlation_with_target": correlation,
        "observations": len(valid)
    })

    print(f"{col}: {correlation:.4f}" if pd.notna(correlation)
          else f"{col}: Not available")


# =====================================================
# 9. IDENTIFY VERY HIGH CORRELATIONS
# =====================================================

print("\n========== HIGH CORRELATION REVIEW ==========")

high_correlations = [
    item for item in correlation_results
    if pd.notna(item["correlation_with_target"])
    and abs(item["correlation_with_target"]) >= 0.98
]

if high_correlations:
    print("WARNING: Features with absolute correlation >= 0.98")

    for item in high_correlations:
        print(
            item["feature"],
            "Correlation:",
            round(item["correlation_with_target"], 4)
        )

    print("High correlation requires investigation; it does not prove leakage.")
else:
    print("No feature has absolute correlation >= 0.98.")


# =====================================================
# 10. CHECK MISSING VALUES
# =====================================================

print("\n========== FEATURE MISSING VALUE CHECK ==========")

for col in feature_columns:

    missing_count = df[col].isna().sum()

    missing_percentage = (
        missing_count / len(df) * 100
    )

    print(
        f"{col}: {missing_count} missing "
        f"({missing_percentage:.2f}%)"
    )


# =====================================================
# 11. CREATE COMBINED REPORT
# =====================================================

equality_df = pd.DataFrame(equality_results)
correlation_df = pd.DataFrame(correlation_results)

report = equality_df.merge(
    correlation_df,
    on="feature"
)

report["missing_values"] = [
    df[col].isna().sum() for col in report["feature"]
]

report["missing_percentage"] = [
    round(df[col].isna().mean() * 100, 2)
    for col in report["feature"]
]

report.to_csv(OUTPUT_PATH, index=False)


# =====================================================
# 12. FINAL SUMMARY
# =====================================================

print("\n========== FINAL LEAKAGE AUDIT SUMMARY ==========")

print("Total observations:", len(df))
print("Total model features:", len(feature_columns))

print(
    "Features directly equal to target in at least one row:",
    (report["equal_to_target_count"] > 0).sum()
)

print(
    "Features with correlation >= 0.98:",
    len(high_correlations)
)

print("\nReport saved:")
print(OUTPUT_PATH)

print("\n========== FEATURE AUDIT COMPLETED ==========")
