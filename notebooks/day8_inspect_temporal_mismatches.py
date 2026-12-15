
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = ROOT / "data" / "processed" / "odisha_intensity_model_data.csv"
MODEL_PATH = ROOT / "data" / "processed" / "odisha_ml_dataset.csv"

OUTPUT_PATH = (
    ROOT / "reports" / "model_evaluation"
    / "day8_temporal_mismatch_details.csv"
)

source = pd.read_csv(SOURCE_PATH)
model = pd.read_csv(MODEL_PATH)

for df in [source, model]:
    df["ISO_TIME"] = pd.to_datetime(
        df["ISO_TIME"], utc=True, errors="coerce"
    )

for col in ["wind_speed_kt", "NEWDELHI_PRES"]:
    source[col] = pd.to_numeric(source[col], errors="coerce")

source = source.dropna(
    subset=["SID", "ISO_TIME", "wind_speed_kt"]
).sort_values(["SID", "ISO_TIME"])

lookup = source.set_index(["SID", "ISO_TIME"])

def get_expected(sid, timestamp, hours, column):
    key = (sid, timestamp - pd.Timedelta(hours=hours))
    try:
        return lookup.at[key, column]
    except KeyError:
        return np.nan

mismatch_rows = []

checks = {
    "previous_wind_3h": (3, "wind_speed_kt"),
    "previous_wind_6h": (6, "wind_speed_kt"),
    "previous_pressure_3h": (3, "NEWDELHI_PRES"),
    "previous_pressure_6h": (6, "NEWDELHI_PRES")
}

for _, row in model.iterrows():

    for feature, (hours, source_column) in checks.items():

        expected = get_expected(
            row["SID"], row["ISO_TIME"],
            hours, source_column
        )

        actual = pd.to_numeric(
            pd.Series([row[feature]]),
            errors="coerce"
        ).iloc[0]

        both_missing = pd.isna(actual) and pd.isna(expected)

        equal = (
            pd.notna(actual)
            and pd.notna(expected)
            and np.isclose(actual, expected, atol=0.000001)
        )

        if not both_missing and not equal:

            mismatch_rows.append({
                "SID": row["SID"],
                "ISO_TIME": row["ISO_TIME"],
                "feature": feature,
                "hours": hours,
                "actual_feature_value": actual,
                "expected_source_value": expected,
                "current_wind": row["wind_speed_kt"],
                "current_pressure": row["NEWDELHI_PRES"]
            })

result = pd.DataFrame(mismatch_rows)

result.to_csv(OUTPUT_PATH, index=False)

print("\n========== MISMATCH DETAILS ==========")
print("Total mismatches:", len(result))

if not result.empty:
    print("\nMismatch counts by feature:")
    print(result["feature"].value_counts())

    print("\nFirst 25 mismatches:")
    print(result.head(25).to_string(index=False))

    print("\nMissing-value mismatch counts:")
    print(
        result.assign(
            actual_missing=result["actual_feature_value"].isna(),
            expected_missing=result["expected_source_value"].isna()
        ).groupby(
            ["feature", "actual_missing", "expected_missing"]
        ).size()
    )

print("\nSaved:", OUTPUT_PATH)
