
import pandas as pd
import numpy as np

# 1. Load original NOAA dataset
df = pd.read_csv(
    "data/raw/ibtracs_ni.csv",
    skiprows=[1],
    low_memory=False
)

print("Original Dataset:", df.shape)

# 2. Wind speed columns
wind_columns = [
    "WMO_WIND",
    "NEWDELHI_WIND",
    "USA_WIND",
    "TOKYO_WIND",
    "BOM_WIND",
    "CMA_WIND",
    "HKO_WIND",
    "KMA_WIND",
    "REUNION_WIND",
    "NADI_WIND"
]

# 3. Pressure columns
pressure_columns = [
    "WMO_PRES",
    "NEWDELHI_PRES",
    "USA_PRES",
    "TOKYO_PRES",
    "BOM_PRES",
    "CMA_PRES",
    "HKO_PRES",
    "KMA_PRES",
    "REUNION_PRES",
    "NADI_PRES"
]

# 4. Convert empty strings and values to numeric
for col in wind_columns + pressure_columns:
    df[col] = pd.to_numeric(
        df[col].replace(r"^\s*$", np.nan, regex=True),
        errors="coerce"
    )

# 5. Check wind availability
print("\n========== WIND SPEED AVAILABILITY ==========")

for col in wind_columns:
    available = df[col].notna().sum()
    missing = df[col].isna().sum()
    percentage = available / len(df) * 100

    print(
        f"{col}: Available={available}, "
        f"Missing={missing}, "
        f"Coverage={percentage:.2f}%"
    )

# 6. Check pressure availability
print("\n========== PRESSURE AVAILABILITY ==========")

for col in pressure_columns:
    available = df[col].notna().sum()
    missing = df[col].isna().sum()
    percentage = available / len(df) * 100

    print(
        f"{col}: Available={available}, "
        f"Missing={missing}, "
        f"Coverage={percentage:.2f}%"
    )

# 7. Check New Delhi data year-wise
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    errors="coerce",
    utc=True
)

print("\n========== NEW DELHI WIND BY YEAR ==========")

yearly_data = (
    df.groupby("SEASON")
    [["NEWDELHI_WIND", "NEWDELHI_PRES"]]
    .count()
)

print(yearly_data.tail(25).to_string())

# 8. Check Odisha screening area coverage
odisha_area = (
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
)

regional = df[odisha_area].copy()

print("\n========== REGIONAL WIND COVERAGE ==========")

for col in wind_columns:
    print(
        col,
        "Available:",
        regional[col].notna().sum(),
        "out of",
        len(regional)
    )

print("\nWIND AND PRESSURE ANALYSIS COMPLETED!")
