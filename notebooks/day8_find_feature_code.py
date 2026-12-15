
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

search_terms = [
    "previous_wind_3h",
    "previous_wind_6h",
    "previous_pressure_3h",
    "previous_pressure_6h",
    "wind_change_3h",
    "wind_change_6h",
    "target_wind_12h"
]

print("\n========== SEARCHING FEATURE GENERATION CODE ==========")

extensions = {".py", ".ipynb"}

found_files = 0

for file_path in ROOT.rglob("*"):

    if not file_path.is_file():
        continue

    if file_path.suffix not in extensions:
        continue

    if "venv" in file_path.parts:
        continue

    try:
        content = file_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )
    except Exception:
        continue

    matched_terms = [
        term for term in search_terms
        if term in content
    ]

    if matched_terms:
        found_files += 1

        print("\n" + "=" * 65)
        print("FILE:", file_path.relative_to(ROOT))
        print("MATCHED TERMS:", matched_terms)

        lines = content.splitlines()

        for index, line in enumerate(lines):

            if any(term in line for term in search_terms):

                start = max(0, index - 3)
                end = min(len(lines), index + 5)

                print(f"\n--- Lines {start + 1} to {end} ---")

                for line_number in range(start, end):
                    print(
                        f"{line_number + 1}: "
                        f"{lines[line_number]}"
                    )

print("\n========== SEARCH COMPLETED ==========")
print("Files containing feature-generation terms:", found_files)
