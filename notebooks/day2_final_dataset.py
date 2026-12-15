
import pandas as pd
import os

# File paths
input_file = "data/raw/ibtracs_ni.csv"
output_file = "data/processed/odisha_cyclone_final.csv"

print("Loading IBTrACS dataset...")

df = pd.read_csv(
    input_file,
    skiprows=[1],
    low_memory=False
)

# Select required columns
columns = [
    "SID",
    "SEASON",
    "NAME",
    "ISO_TIME",
    "LAT",
    "LON",
    "NEWDELHI_WIND",
    "NEWDELHI_PRES",
    "NEWDELHI_GRADE",
    "NATURE",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

df = df[columns].copy()

# Convert date
df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    errors="coerce",
    utc=True
)

# Convert numeric columns
numeric_columns = [
    "SEASON",
    "LAT",
    "LON",
    "NEWDELHI_WIND",
    "NEWDELHI_PRES",
    "DIST2LAND",
    "LANDFALL",
    "STORM_SPEED",
    "STORM_DIR"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records without essential track information
df = df.dropna(
    subset=["SID", "ISO_TIME", "LAT", "LON"]
)

# Remove invalid coordinates
df = df[
    df["LAT"].between(-90, 90) &
    df["LON"].between(-180, 180)
]

# Remove duplicate storm observations
df = df.drop_duplicates(
    subset=["SID", "ISO_TIME"]
)

# Sort records
df = df.sort_values(
    ["SID", "ISO_TIME"]
).reset_index(drop=True)

# Select storms entering the Odisha-area screening rectangle
regional = df[
    df["LAT"].between(15, 23) &
    df["LON"].between(80, 90)
]

regional_sids = regional["SID"].unique()

# Retain complete tracks for those storms
odisha_tracks = df[
    df["SID"].isin(regional_sids)
].copy()

# Convert wind from knots to km/h for easier interpretation
odisha_tracks["NEWDELHI_WIND_KMH"] = (
    odisha_tracks["NEWDELHI_WIND"] * 1.852
)

# Save dataset
os.makedirs("data/processed", exist_ok=True)

odisha_tracks.to_csv(
    output_file,
    index=False
)

print("\nDAY 2 FINAL DATASET COMPLETED!")
print("Dataset shape:", odisha_tracks.shape)
print("Unique cyclones:", odisha_tracks["SID"].nunique())

print(
    "Year range:",
    odisha_tracks["SEASON"].min(),
    "-",
    odisha_tracks["SEASON"].max()
)

print(
    "\nNew Delhi wind available:",
    odisha_tracks["NEWDELHI_WIND"].notna().sum()
)

print(
    "New Delhi pressure available:",
    odisha_tracks["NEWDELHI_PRES"].notna().sum()
)

print(
    "\nMissing wind percentage:",
    round(
        odisha_tracks["NEWDELHI_WIND"].isna().mean() * 100,
        2
    ),
    "%"
)

print("\nSample records:")
print(
    odisha_tracks[
        ["SID", "NAME", "ISO_TIME",
         "LAT", "LON", "NEWDELHI_WIND",
         "NEWDELHI_WIND_KMH"]
    ].head(10)
)

print("\nSaved to:", output_file)
