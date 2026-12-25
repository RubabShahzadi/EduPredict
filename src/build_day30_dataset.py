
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

OUTPUT = PROCESSED / "day30_model_dataset.csv"


def main():

    cohort = pd.read_csv(
        PROCESSED / "day30_vle_cohort.csv"
    )

    assessment = pd.read_csv(
        PROCESSED / "assessment_day30_features.csv"
    )

    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    student_info = pd.read_csv(
        RAW / "studentInfo.csv",
        na_values=["?"]
    )

    # Convert registration date to numeric
    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"],
        errors="coerce"
    )

    # Attach registration information
    data = cohort.merge(
        registration[KEYS + ["date_registration"]],
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # Exclude students registering after Day 30
    late_registration = data["date_registration"] > 30
    excluded_late = int(late_registration.sum())

    data = data.loc[~late_registration].copy()

    # Missing registration indicator
    data["registration_date_missing"] = (
        data["date_registration"].isna().astype(int)
    )

    # Attach demographic and academic background features
    student_columns = [
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability"
    ]

    data = data.merge(
        student_info[KEYS + student_columns],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator="student_info_merge"
    )

    unmatched_student_info = int(
        (data["student_info_merge"] != "both").sum()
    )

    data = data.drop(columns=["student_info_merge"])

    # Merge assessment features
    assessment_columns = [
        "assessments_due",
        "assessments_submitted",
        "average_score",
        "scored_assessments",
        "submission_rate"
    ]

    data = data.merge(
        assessment[KEYS + assessment_columns],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator="assessment_merge"
    )

    unmatched_assessment = int(
        (data["assessment_merge"] != "both").sum()
    )

    data = data.drop(columns=["assessment_merge"])

    # Validation
    print("=" * 65)
    print("EDUPREDICT — UPDATED DAY 30 DATASET")
    print("=" * 65)

    print("\nOriginal clean cohort:", len(cohort))
    print("Late registrations excluded:", excluded_late)
    print("Final cohort records:", len(data))

    print("\nStudent information unmatched:",
          unmatched_student_info)

    print("Assessment information unmatched:",
          unmatched_assessment)

    print("\nTarget distribution:")
    print(data["withdrawal_target"].value_counts())

    print("\nMissing values:")
    print(data.isna().sum())

    print("\nDuplicate enrollment keys:",
          data.duplicated(KEYS).sum())

    print("\nDataset shape:", data.shape)

    # Assertions
    assert len(data) == 27356
    assert data.duplicated(KEYS).sum() == 0
    assert unmatched_student_info == 0
    assert unmatched_assessment == 0

    # Save updated dataset
    data.to_csv(OUTPUT, index=False)

    print("\nAll validation checks passed.")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
