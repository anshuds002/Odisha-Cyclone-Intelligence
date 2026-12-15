
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "odisha_cyclone_tracks_final.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "reports" / "eda" /
    "cyclone_wise_correlation.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading cyclone dataset...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Dataset shape:", df.shape)

# ==========================================
# 3. CONVERT COLUMNS TO NUMERIC
# ==========================================

numeric_columns = [
    "LAT",
    "LON",
    "NEWDELHI_WIND",
    "NEWDELHI_PRES"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# 4. SELECT ODISHA SCREENING REGION
# ==========================================

regional = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
].copy()

print("\nRegional observations:", len(regional))

# ==========================================
# 5. CYCLONE-WISE CORRELATION
# ==========================================

results = []

for sid, storm in regional.groupby("SID"):

    paired = storm.dropna(
        subset=["NEWDELHI_WIND", "NEWDELHI_PRES"]
    )

    # Require at least 5 paired observations
    if len(paired) < 5:
        continue

    # Calculate Pearson correlation
    correlation = paired["NEWDELHI_PRES"].corr(
        paired["NEWDELHI_WIND"],
        method="pearson"
    )

    results.append({
        "SID": sid,
        "NAME": storm["NAME"].iloc[0],
        "SEASON": storm["SEASON"].iloc[0],
        "paired_observations": len(paired),
        "pearson_correlation": correlation
    })

# ==========================================
# 6. CREATE RESULTS DATAFRAME
# ==========================================

result_df = pd.DataFrame(results)

# Remove undefined correlations
result_df = result_df.dropna(
    subset=["pearson_correlation"]
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== CYCLONE-WISE CORRELATION ANALYSIS ==========")

print(
    "Cyclones analysed:",
    len(result_df)
)

if not result_df.empty:

    print("\nCORRELATION SUMMARY")

    print(
        result_df["pearson_correlation"].describe()
    )

    print("\nTOP 10 NEGATIVE CORRELATIONS")

    print(
        result_df.sort_values(
            "pearson_correlation",
            ascending=True
        ).head(10).to_string(index=False)
    )

    print("\nTOP 10 POSITIVE CORRELATIONS")

    print(
        result_df.sort_values(
            "pearson_correlation",
            ascending=False
        ).head(10).to_string(index=False)
    )

else:
    print("No cyclones had enough valid paired observations.")

print("\nCSV FILE SAVED:")
print(OUTPUT_FILE)

print("\nCYCLONE-WISE ANALYSIS COMPLETED!")
