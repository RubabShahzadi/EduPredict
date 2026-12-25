
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"

KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]


def main():

    df = pd.read_csv(DATA)

    print("=" * 65)
    print("EDUPREDICT — DAY 30 DATA QUALITY & LEAKAGE AUDIT")
    print("=" * 65)

    print("\n1. Dataset dimensions")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\n2. Column names")
    for column in df.columns:
        print("-", column)

    print("\n3. Potential leakage columns")
    forbidden = [
        "final_result",
        "date_unregistration",
        "withdrawal_date",
        "is_withdrawn"
    ]

    found = [c for c in forbidden if c in df.columns]

    print("Forbidden outcome columns found:", found)
    print("Leakage column check:", "FAIL" if found else "PASS")

    print("\n4. Target validation")
    print(df["withdrawal_target"].value_counts(dropna=False))
    print(
        "Valid binary target:",
        set(df["withdrawal_target"].dropna().unique()).issubset({0, 1})
    )

    print("\n5. Duplicate enrollment keys")
    print(df.duplicated(KEYS).sum())

    print("\n6. VLE feature validation")

    vle_columns = [
        "total_clicks",
        "active_days",
        "unique_sites",
        "average_daily_clicks",
        "early_activity",
        "recent_activity"
    ]

    print(df[vle_columns].describe().round(3))

    print(
        "\nNegative VLE values:",
        (df[vle_columns] < 0).any().any()
    )

    print(
        "Active days above 31:",
        (df["active_days"] > 31).sum()
    )

    print(
        "Click totals consistent:",
        (
            df["early_activity"] + df["recent_activity"]
            == df["total_clicks"]
        ).all()
    )

    print("\n7. Assessment feature validation")

    assessment_columns = [
        "assessments_due",
        "assessments_submitted",
        "average_score",
        "scored_assessments",
        "submission_rate"
    ]

    print(df[assessment_columns].describe().round(3))

    print(
        "\nSubmitted assessments greater than due:",
        (
            df["assessments_submitted"] > df["assessments_due"]
        ).sum()
    )

    print(
        "Scored assessments greater than submitted:",
        (
            df["scored_assessments"] > df["assessments_submitted"]
        ).sum()
    )

    print(
        "Scores outside 0-100:",
        (
            (df["average_score"] < 0) |
            (df["average_score"] > 100)
        ).sum()
    )

    print(
        "Submission rates outside 0-1:",
        (
            (df["submission_rate"] < 0) |
            (df["submission_rate"] > 1)
        ).sum()
    )

    print("\n8. Registration date validation")

    print(
        "Registration after Day 30:",
        (df["date_registration"] > 30).sum()
    )

    print(
        "Missing registration dates:",
        df["date_registration"].isna().sum()
    )

    print(
        "Missing registration indicator consistent:",
        (
            df["registration_date_missing"]
            == df["date_registration"].isna().astype(int)
        ).all()
    )

    print("\n9. Missing-value summary")
    print(df.isna().sum())

    print("\n10. Identifier columns — do not use as predictors")
    print(KEYS)

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
