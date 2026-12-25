
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CHECKS = {
    "studentInfo.csv": ["imd_band"],
    "studentAssessment.csv": ["score"],
    "studentRegistration.csv": [
        "date_registration",
        "date_unregistration"
    ],
    "vle.csv": ["week_from", "week_to"],
    "assessments.csv": ["date"],
}


def inspect_column(filename, column):
    path = RAW_DATA_DIR / filename

    df = pd.read_csv(path, usecols=[column], dtype=str)
    values = df[column]

    print("\n" + "=" * 60)
    print(f"FILE: {filename} | COLUMN: {column}")
    print("=" * 60)

    print(f"Total rows: {len(values):,}")
    print(f"'?' values: {(values == '?').sum():,}")
    print(f"Empty strings: {(values == '').sum():,}")
    print("Unique values (first 20):")
    print(values.dropna().unique()[:20])

    # Check whether values can be converted to numbers
    numeric = pd.to_numeric(values.replace("?", pd.NA), errors="coerce")
    invalid = values.notna() & values.ne("?") & numeric.isna()

    print(f"Non-numeric values (excluding '?'): {invalid.sum():,}")


def main():
    for filename, columns in CHECKS.items():
        for column in columns:
            inspect_column(filename, column)

    print("\nValue inspection completed!")


if __name__ == "__main__":
    main()
