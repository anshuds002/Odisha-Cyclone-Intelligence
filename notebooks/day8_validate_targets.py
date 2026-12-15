
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR /
    "data" / "processed" /
    "odisha_ml_dataset.csv"
)

df = pd.read_csv(DATA_PATH)

df["ISO_TIME"] = pd.to_datetime(
    df["ISO_TIME"],
    utc=True,
    errors="coerce"
)

problem_cyclones = [
    "1991113N10091",
    "1987030N06089",
    "2013324N07103"
]

print("\n========== TARGET ALIGNMENT VALIDATION ==========")

for sid in problem_cyclones:

    cyclone = df[df["SID"] == sid].copy()

    cyclone = cyclone.sort_values("ISO_TIME").reset_index(drop=True)

    # Find the actual observation approximately 12 hours later
    cyclone["future_wind_12h_check"] = (
        cyclone["wind_speed_kt"].shift(-4)
    )

    cyclone["time_12h_check"] = (
        cyclone["ISO_TIME"].shift(-4)
    )

    cyclone["time_difference_hours"] = (
        cyclone["time_12h_check"] -
        cyclone["ISO_TIME"]
    ).dt.total_seconds() / 3600

    cyclone["target_difference"] = (
        cyclone["target_wind_12h"] -
        cyclone["future_wind_12h_check"]
    )

    print("\n------------------------------------")
    print("CYCLONE:", sid)

    print(
        cyclone[
            [
                "ISO_TIME",
                "wind_speed_kt",
                "target_wind_12h",
                "time_12h_check",
                "time_difference_hours",
                "future_wind_12h_check",
                "target_difference"
            ]
        ].tail(12).to_string(index=False)
    )

    valid = cyclone[
        cyclone["time_difference_hours"] == 12
    ]

    if len(valid) > 0:

        matches = (
            valid["target_difference"].abs() < 0.001
        ).sum()

        print("\nValid 12-hour alignments:", len(valid))
        print("Matching target values:", matches)

print("\n========== VALIDATION COMPLETED ==========")
