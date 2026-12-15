
import pandas as pd
import numpy as np

# Load original data
df = pd.read_csv(
    "data/raw/ibtracs_ni.csv",
    skiprows=[1],
    low_memory=False
)

# Convert required columns
columns = [
    "LAT", "LON",
    "WMO_WIND", "NEWDELHI_WIND", "USA_WIND",
    "WMO_PRES", "NEWDELHI_PRES", "USA_PRES"
]

for col in columns:
    df[col] = pd.to_numeric(
        df[col].replace(r"^\s*$", np.nan, regex=True),
        errors="coerce"
    )

# Select geographical screening area
regional = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
].copy()

print("REGIONAL DATA SHAPE:", regional.shape)

# Pressure availability
pressure_columns = [
    "WMO_PRES",
    "NEWDELHI_PRES",
    "USA_PRES"
]

print("\nREGIONAL PRESSURE AVAILABILITY")

for col in pressure_columns:
    count = regional[col].notna().sum()
    percentage = count / len(regional) * 100

    print(
        f"{col}: {count} records "
        f"({percentage:.2f}%)"
    )

# Regional wind availability
wind_columns = [
    "WMO_WIND",
    "NEWDELHI_WIND",
    "USA_WIND"
]

print("\nREGIONAL WIND AVAILABILITY")

for col in wind_columns:
    count = regional[col].notna().sum()
    percentage = count / len(regional) * 100

    print(
        f"{col}: {count} records "
        f"({percentage:.2f}%)"
    )

# Year-wise New Delhi wind coverage
print("\nNEW DELHI WIND BY YEAR IN ODISHA AREA")

yearly = (
    regional.groupby("SEASON")["NEWDELHI_WIND"]
    .agg(["count", "mean", "max"])
)

print(yearly.tail(20).to_string())

# Unique cyclone IDs with available New Delhi wind
print("\nCYCLONES WITH NEW DELHI WIND DATA:")

print(
    regional.loc[
        regional["NEWDELHI_WIND"].notna(),
        "SID"
    ].nunique()
)

print("\nREGIONAL VALIDATION COMPLETED!")
