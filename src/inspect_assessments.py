
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def main():

    assessments = pd.read_csv(
        RAW / "assessments.csv",
        na_values=["?"]
    )

    student_assessments = pd.read_csv(
        RAW / "studentAssessment.csv",
        na_values=["?"]
    )

    assessments["date"] = pd.to_numeric(
        assessments["date"],
        errors="coerce"
    )

    student_assessments["date_submitted"] = pd.to_numeric(
        student_assessments["date_submitted"],
        errors="coerce"
    )

    student_assessments["score"] = pd.to_numeric(
        student_assessments["score"],
        errors="coerce"
    )

    print("=" * 65)
    print("ASSESSMENT DATA INVESTIGATION")
    print("=" * 65)

    print("\n1. ASSESSMENT DEADLINES")
    print("-" * 65)

    print("Total assessments:", len(assessments))
    print("Missing deadlines:", assessments["date"].isna().sum())

    print("\nAssessments due by Day 30:")
    print(
        assessments[
            assessments["date"].between(0, 30)
        ].to_string(index=False)
    )

    print("\nAssessment deadlines summary:")
    print(assessments["date"].describe())

    print("\n2. STUDENT ASSESSMENT SUBMISSIONS")
    print("-" * 65)

    print("Total submission records:", len(student_assessments))
    print("Missing submission dates:",
          student_assessments["date_submitted"].isna().sum())
    print("Missing scores:",
          student_assessments["score"].isna().sum())

    print("\nSubmission date summary:")
    print(student_assessments["date_submitted"].describe())

    print("\nSubmissions by Day 30:",
          student_assessments["date_submitted"].between(0, 30).sum())

    print("\nSubmissions before course start:",
          (student_assessments["date_submitted"] < 0).sum())

    print("\nSubmissions after Day 30:",
          (student_assessments["date_submitted"] > 30).sum())

    print("\n3. BANKED ASSESSMENTS")
    print("-" * 65)

    print(
        student_assessments["is_banked"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nBanked submissions by Day 30:")
    print(
        student_assessments[
            (student_assessments["is_banked"] == 1) &
            student_assessments["date_submitted"].between(0, 30)
        ].shape[0]
    )

    print("\n4. ASSESSMENT TYPES")
    print("-" * 65)

    print(
        assessments["assessment_type"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n5. ASSESSMENT ID MATCHING")
    print("-" * 65)

    merged = student_assessments.merge(
        assessments[["id_assessment"]],
        on="id_assessment",
        how="left",
        indicator=True
    )

    print(merged["_merge"].value_counts().to_string())

    print("\n6. DUPLICATE SUBMISSION KEYS")
    print("-" * 65)

    print(
        "Duplicate student-assessment pairs:",
        student_assessments.duplicated(
            ["id_assessment", "id_student"]
        ).sum()
    )

    print("\nAssessment investigation completed!")


if __name__ == "__main__":
    main()
