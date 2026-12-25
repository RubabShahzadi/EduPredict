
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

def main():
    info = pd.read_csv(RAW / "studentInfo.csv")

    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    keys = [
        "code_module",
        "code_presentation",
        "id_student"
    ]

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    # Verify enrollment key uniqueness
    print("\nREGISTRATION KEY VALIDATION")
    print("Duplicate enrollment keys:",
          registration.duplicated(keys).sum())

    # Join student outcomes with registration dates
    merged = info.merge(
        registration[keys + ["date_unregistration"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    merged["has_unregistration_date"] = (
        merged["date_unregistration"].notna()
    )

    merged["is_withdrawn"] = (
        merged["final_result"] == "Withdrawn"
    )

    print("\n" + "=" * 60)
    print("WITHDRAWAL CROSS-VALIDATION")
    print("=" * 60)

    print("\nCounts:")
    print(pd.crosstab(
        merged["is_withdrawn"],
        merged["has_unregistration_date"],
        margins=True
    ))

    print("\nRow percentages:")
    print(
        pd.crosstab(
            merged["is_withdrawn"],
            merged["has_unregistration_date"],
            normalize="index"
        ).mul(100).round(2)
    )

    # Investigate disagreements
    mismatches = merged[
        merged["is_withdrawn"] !=
        merged["has_unregistration_date"]
    ]

    print("\nMismatch records:", len(mismatches))

    print("\nMismatch outcome distribution:")
    print(mismatches["final_result"].value_counts())

    print("\nSample mismatch records:")
    print(
        mismatches[
            keys + [
                "final_result",
                "date_unregistration"
            ]
        ].head(20).to_string(index=False)
    )

    mismatches.to_csv(
        REPORTS / "withdrawal_mismatches.csv",
        index=False
    )

    print("\nValidation completed!")


if __name__ == "__main__":
    main()
