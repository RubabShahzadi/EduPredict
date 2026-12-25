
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

VLE_FEATURES = [
    "total_clicks",
    "active_days",
    "unique_sites",
    "average_daily_clicks",
    "early_activity",
    "recent_activity"
]


def main():

    info = pd.read_csv(RAW / "studentInfo.csv")

    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    data = info.merge(
        registration[KEYS + ["date_unregistration"]],
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    date = data["date_unregistration"]

    is_withdrawn = data["final_result"].eq("Withdrawn")

    # Clean Day 30 eligibility rules
    eligible = (
        (is_withdrawn & date.notna() & (date > 30))
        |
        (~is_withdrawn & date.isna())
    )

    cohort = data.loc[eligible, KEYS].copy()

    cohort["withdrawal_target"] = (
        is_withdrawn.loc[eligible].astype(int).values
    )

    vle = pd.read_csv(
        PROCESSED / "vle_day30_features.csv"
    )

    # Check VLE feature integrity
    print("=" * 65)
    print("VLE FEATURE VALIDATION")
    print("=" * 65)

    print("VLE records:", len(vle))
    print("Duplicate VLE keys:", vle.duplicated(KEYS).sum())

    print(
        "Maximum active days:",
        vle["active_days"].max()
    )

    click_check = (
        vle["total_clicks"]
        ==
        vle["early_activity"] + vle["recent_activity"]
    )

    print("Click totals consistent:", click_check.all())

    print(
        "VLE records with invalid active days:",
        (
            (vle["active_days"] < 1)
            | (vle["active_days"] > 31)
        ).sum()
    )

    # Keep only eligible students and preserve those with no VLE activity
    merged = cohort.merge(
        vle[KEYS + VLE_FEATURES],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    matched = int((merged["_merge"] == "both").sum())
    unmatched = int((merged["_merge"] == "left_only").sum())

    merged[VLE_FEATURES] = merged[VLE_FEATURES].fillna(0)

    merged = merged.drop(columns=["_merge"])

    output = PROCESSED / "day30_vle_cohort.csv"

    merged.to_csv(output, index=False)

    print("\n" + "=" * 65)
    print("DAY 30 COHORT MERGE")
    print("=" * 65)

    print("Eligible cohort records:", len(cohort))
    print("Matched VLE records:", matched)
    print("No VLE activity records:", unmatched)

    print(
        "Target distribution:\n",
        merged["withdrawal_target"].value_counts().sort_index()
    )

    print("\nMissing values:")
    print(merged.isna().sum())

    print("\nDuplicate cohort keys:", merged.duplicated(KEYS).sum())

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
