
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "odisha_ml_dataset.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

# Load original ML dataset
df = pd.read_csv(DATA_PATH)

# Three cyclones with the largest prediction errors
problem_cyclones = [
    "1991113N10091",
    "1987030N06089",
    "2013324N07103"
]

print("\n========== CYCLONE INVESTIGATION ==========")

for sid in problem_cyclones:

    cyclone = df[df["SID"] == sid].copy()

    cyclone["ISO_TIME"] = pd.to_datetime(
        cyclone["ISO_TIME"],
        errors="coerce"
    )

    cyclone = cyclone.sort_values("ISO_TIME")

    print("\n------------------------------------")
    print("CYCLONE SID:", sid)
    print("Total observations:", len(cyclone))

    columns = [
        "SID",
        "ISO_TIME",
        "wind_speed_kt",
        "target_wind_12h",
        "wind_change_3h",
        "wind_change_6h"
    ]

    print("\nWind speed history:")

    print(
        cyclone[columns]
        .to_string(index=False)
    )

    output_path = REPORT_DIR / f"investigation_{sid}.csv"

    cyclone[columns].to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)

print("\n========== INVESTIGATION COMPLETED ==========")
