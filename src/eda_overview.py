
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)


def main():
    info = pd.read_csv(RAW / "studentInfo.csv")
    registration = pd.read_csv(RAW / "studentRegistration.csv")

    # 1. Student records and repeated enrollment
    print("\n" + "=" * 60)
    print("STUDENT ENROLLMENT ANALYSIS")
    print("=" * 60)

    records_per_student = info.groupby("id_student").size()

    print("Total student-course records:", len(info))
    print("Unique students:", info["id_student"].nunique())
    print("Students with multiple records:",
          (records_per_student > 1).sum())
    print("\nRecords per student:")
    print(records_per_student.value_counts().sort_index())

    # 2. Outcome distribution by course
    print("\n" + "=" * 60)
    print("OUTCOME DISTRIBUTION BY COURSE")
    print("=" * 60)

    course_outcomes = pd.crosstab(
        info["code_module"],
        info["final_result"],
        normalize="index"
    ).mul(100).round(2)

    print(course_outcomes)

    course_outcomes.to_csv(
        REPORTS / "outcome_by_course.csv"
    )

    # 3. Outcome distribution by presentation
    print("\n" + "=" * 60)
    print("OUTCOME BY COURSE PRESENTATION")
    print("=" * 60)

    presentation_outcomes = pd.crosstab(
        info["code_presentation"],
        info["final_result"],
        normalize="index"
    ).mul(100).round(2)

    print(presentation_outcomes)

    presentation_outcomes.to_csv(
        REPORTS / "outcome_by_presentation.csv"
    )

    # 4. Binary withdrawal target
    info["withdrawal_target"] = (
        info["final_result"] == "Withdrawn"
    ).astype(int)

    print("\n" + "=" * 60)
    print("BINARY WITHDRAWAL TARGET")
    print("=" * 60)

    print(info["withdrawal_target"].value_counts())
    print(
        info["withdrawal_target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    # 5. Registration dates
    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"],
        errors="coerce"
    )

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    print("\n" + "=" * 60)
    print("REGISTRATION DATE ANALYSIS")
    print("=" * 60)

    print("Missing registration dates:",
          registration["date_registration"].isna().sum())

    print("Missing unregistration dates:",
          registration["date_unregistration"].isna().sum())

    print("\nRegistration date summary:")
    print(registration["date_registration"].describe())

    print("\nUnregistration date summary:")
    print(registration["date_unregistration"].describe())

    # 6. Check multi-column enrollment matching
    keys = [
        "code_module",
        "code_presentation",
        "id_student"
    ]

    info_keys = info[keys].drop_duplicates()
    registration_keys = registration[keys].drop_duplicates()

    check = info_keys.merge(
        registration_keys,
        on=keys,
        how="left",
        indicator=True
    )

    print("\n" + "=" * 60)
    print("COMPOSITE KEY MATCHING")
    print("=" * 60)

    print(check["_merge"].value_counts())

    print("\nEDA overview completed!")

    
if __name__ == "__main__":
    main()
