import pandas as pd

# Load cyclone dataset
file_path = "data/raw/ibtracs_ni.csv"

df = pd.read_csv(
    file_path,
    skiprows=[1],
    low_memory=False
)

# Dataset information
print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

# Save a summary
print("\nUNIQUE CYCLONES")
print(df["NAME"].nunique())

# Additional dataset analysis

print("\nTOTAL UNIQUE CYCLONES:")
print(df["SID"].nunique())

print("\nCYCLONE NAMES:")
print(df["NAME"].nunique())

print("\nYEAR RANGE:")
print(df["SEASON"].min(), "-", df["SEASON"].max())

print("\nCYCLONE NAME COUNTS:")
print(df["NAME"].value_counts().head(15))

print("\nMISSING WIND SPEED:")
print(df["WMO_WIND"].isnull().sum())

print("\nMISSING PRESSURE:")
print(df["WMO_PRES"].isnull().sum())

print("\nDATA TYPES:")
print(df[["SID", "NAME", "SEASON",
          "ISO_TIME", "LAT", "LON",
          "WMO_WIND", "WMO_PRES"]].dtypes)