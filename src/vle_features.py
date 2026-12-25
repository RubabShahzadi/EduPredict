
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

INPUT_FILE = RAW / "studentVle.csv"
OUTPUT_FILE = PROCESSED / "vle_day30_features.csv"

KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]

CHUNK_SIZE = 250_000


def main():

    # One accumulator per student-course presentation
    aggregates = {}

    total_rows = 0
    included_rows = 0
    chunk_number = 0

    print("=" * 65)
    print("EDUPREDICT — VLE DAY 30 FEATURE ENGINEERING")
    print("=" * 65)

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=KEYS + [
            "id_site",
            "date",
            "sum_click"
        ],
        chunksize=CHUNK_SIZE
    )

    for chunk in reader:

        chunk_number += 1
        total_rows += len(chunk)

        chunk["date"] = pd.to_numeric(
            chunk["date"],
            errors="coerce"
        )

        chunk["sum_click"] = pd.to_numeric(
            chunk["sum_click"],
            errors="coerce"
        )

        # Retain only activity between Day 0 and Day 30
        chunk = chunk[
            chunk["date"].between(0, 30)
        ].copy()

        if chunk.empty:
            print(
                f"Processed chunk {chunk_number} | "
                f"Rows scanned: {total_rows:,}"
            )
            continue

        included_rows += len(chunk)

        # Separate early and recent activity
        chunk["early_clicks"] = (
            chunk["sum_click"].where(
                chunk["date"].between(0, 14), 0
            )
        )

        chunk["recent_clicks"] = (
            chunk["sum_click"].where(
                chunk["date"].between(15, 30), 0
            )
        )

        # Aggregate each chunk by student and presentation
        grouped = chunk.groupby(KEYS).agg(
            total_clicks=("sum_click", "sum"),
            early_activity=("early_clicks", "sum"),
            recent_activity=("recent_clicks", "sum"),
            active_days=("date", lambda x: set(x)),
            unique_sites=("id_site", lambda x: set(x))
        )

        # Combine chunk-level results without double-counting
        for key, row in grouped.iterrows():

            key = tuple(key)

            if key not in aggregates:
                aggregates[key] = {
                    "total_clicks": 0,
                    "early_activity": 0,
                    "recent_activity": 0,
                    "active_days": set(),
                    "unique_sites": set()
                }

            record = aggregates[key]

            record["total_clicks"] += int(
                row["total_clicks"]
            )

            record["early_activity"] += int(
                row["early_activity"]
            )

            record["recent_activity"] += int(
                row["recent_activity"]
            )

            record["active_days"].update(
                row["active_days"]
            )

            record["unique_sites"].update(
                row["unique_sites"]
            )

        print(
            f"Processed chunk {chunk_number} | "
            f"Rows scanned: {total_rows:,} | "
            f"Day 0-30 rows: {included_rows:,}"
        )

    # Convert accumulated features into a DataFrame
    records = []

    for key, values in aggregates.items():

        active_days = len(values["active_days"])

        records.append({
            "code_module": key[0],
            "code_presentation": key[1],
            "id_student": key[2],
            "total_clicks": values["total_clicks"],
            "active_days": active_days,
            "unique_sites": len(values["unique_sites"]),
            "average_daily_clicks": (
                round(
                    values["total_clicks"] / active_days,
                    2
                )
                if active_days > 0 else 0
            ),
            "early_activity": values["early_activity"],
            "recent_activity": values["recent_activity"]
        })

    result = pd.DataFrame(records)

    result = result.sort_values(KEYS).reset_index(drop=True)

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("VLE FEATURE ENGINEERING COMPLETE")
    print("=" * 65)

    print("Total raw rows scanned:", f"{total_rows:,}")
    print("Day 0-30 interaction rows:", f"{included_rows:,}")
    print("Unique student-course records:", f"{len(result):,}")

    print("\nFeature summary:")
    print(
        result[
            [
                "total_clicks",
                "active_days",
                "unique_sites",
                "average_daily_clicks",
                "early_activity",
                "recent_activity"
            ]
        ].describe().round(2)
    )

    print("\nMissing values:")
    print(result.isna().sum())

    print("\nDuplicate enrollment keys:",
          result.duplicated(KEYS).sum())

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
