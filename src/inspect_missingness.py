
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"


def main():

    df = pd.read_csv(DATA)

    print("=" * 65)
    print("EDUPREDICT — MISSINGNESS INVESTIGATION")
    print("=" * 65)

    columns = [
        "average_score",
        "submission_rate",
        "date_registration"
    ]

    for column in columns:

        print("\n" + "=" * 50)
        print("FEATURE:", column)
        print("=" * 50)

        missing = df[column].isna()

        summary = pd.DataFrame({
            "missing_records": missing.groupby(
                df["withdrawal_target"]
            ).sum(),

            "total_records": df.groupby(
                "withdrawal_target"
            ).size()
        })

        summary["missing_percentage"] = (
            summary["missing_records"]
            / summary["total_records"]
            * 100
        )

        print("\nMissingness by withdrawal target:")
        print(summary.round(2))

        print("\nTarget distribution by missingness:")

        print(
            pd.crosstab(
                missing,
                df["withdrawal_target"],
                normalize="index"
            ).mul(100).round(2)
        )

    print("\nInvestigation complete.")


if __name__ == "__main__":
    main()
