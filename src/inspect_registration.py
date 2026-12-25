
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]


def main():

    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    cohort = pd.read_csv(
        PROCESSED / "day30_vle_cohort.csv"
    )

    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"],
        errors="coerce"
    )

    # Attach registration dates to the clean Day 30 cohort
    data = cohort.merge(
        registration[KEYS + ["date_registration"]],
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    dates = data["date_registration"]

    print("=" * 65)
    print("EDUPREDICT — DAY 30 REGISTRATION DATE INVESTIGATION")
    print("=" * 65)

    print("\nClean Day 30 cohort:", len(data))

    print("\nRegistration date summary:")
    print(dates.describe().round(2))

    print("\nMissing registration dates:", dates.isna().sum())

    print("\nRegistration date categories:")
    print("Before course start (< 0):", (dates < 0).sum())
    print("On course start (Day 0):", (dates == 0).sum())
    print("Day 1 to Day 30:", dates.between(1, 30).sum())
    print("After Day 30:", (dates > 30).sum())

    print("\nRegistration date availability:")
    print(
        dates.apply(
            lambda x:
                "Missing" if pd.isna(x)
                else "After Day 30" if x > 30
                else "On/before Day 30"
        ).value_counts()
    )

    print("\nRegistration dates after Day 30 by target:")
    print(
        data.loc[
            dates > 30
        ].groupby("withdrawal_target").size()
    )

    print("\nDuplicate enrollment keys:", data.duplicated(KEYS).sum())

    print("\nInvestigation complete.")


if __name__ == "__main__":
    main()
