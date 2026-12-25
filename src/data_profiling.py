
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset files
DATASETS = [
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
]


def profile_dataset(filename):
    file_path = RAW_DATA_DIR / filename

    print("\n" + "=" * 65)
    print(f"DATASET: {filename}")
    print("=" * 65)

    # Read large studentVle file in chunks
    if filename == "studentVle.csv":
        total_rows = 0
        missing_counts = None
        duplicate_count = 0
        data_types = None

        for chunk in pd.read_csv(file_path, chunksize=500_000):
            total_rows += len(chunk)

            if missing_counts is None:
                missing_counts = chunk.isna().sum()
                data_types = chunk.dtypes.astype(str)
            else:
                missing_counts += chunk.isna().sum()

            duplicate_count += chunk.duplicated().sum()

        print(f"Rows: {total_rows:,}")
        print(f"Columns: {len(missing_counts)}")
        print(f"Duplicate rows within chunks: {duplicate_count:,}")
        print("\nMissing values:")
        print(missing_counts)
        print("\nData types:")
        print(data_types)

    else:
        df = pd.read_csv(file_path)

        print(f"Rows: {df.shape[0]:,}")
        print(f"Columns: {df.shape[1]}")
        print(f"Duplicate rows: {df.duplicated().sum():,}")

        print("\nMissing values:")
        print(df.isna().sum())

        print("\nData types:")
        print(df.dtypes)

    print("\nProfiling completed.")


def main():
    for filename in DATASETS:
        profile_dataset(filename)

    print("\nAll dataset profiling completed!")


if __name__ == "__main__":
    main()
