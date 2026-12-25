
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]

OUTPUT = PROCESSED / "assessment_day30_features.csv"


def main():

    assessments = pd.read_csv(
        RAW / "assessments.csv",
        na_values=["?"]
    )

    submissions = pd.read_csv(
        RAW / "studentAssessment.csv",
        na_values=["?"]
    )

    assessments["date"] = pd.to_numeric(
        assessments["date"],
        errors="coerce"
    )

    submissions["date_submitted"] = pd.to_numeric(
        submissions["date_submitted"],
        errors="coerce"
    )

    submissions["score"] = pd.to_numeric(
        submissions["score"],
        errors="coerce"
    )

    print("=" * 65)
    print("EDUPREDICT — ASSESSMENT FEATURE ENGINEERING")
    print("=" * 65)

    # Assessments with deadlines between Day 0 and Day 30
    due = assessments[
        assessments["date"].between(0, 30)
    ].copy()

    # Attach course presentation metadata to submissions
    assessment_metadata = assessments[
        [
            "id_assessment",
            "code_module",
            "code_presentation",
            "date"
        ]
    ]

    valid_submissions = submissions.merge(
        assessment_metadata,
        on="id_assessment",
        how="inner",
        validate="many_to_one"
    )

    # Keep only assessments due by Day 30
    valid_submissions = valid_submissions[
        valid_submissions["date"].between(0, 30)
    ].copy()

    # Keep only submissions made during Day 0 to Day 30
    valid_submissions = valid_submissions[
        valid_submissions["date_submitted"].between(0, 30)
    ].copy()

    # Aggregate at student-course-presentation level
    submitted_features = (
        valid_submissions
        .groupby(KEYS)
        .agg(
            assessments_submitted=("id_assessment", "nunique"),
            average_score=("score", "mean"),
            scored_assessments=("score", "count")
        )
        .reset_index()
    )

    # Count assessments due by Day 30 for each presentation
    due_features = (
        due.groupby(
            ["code_module", "code_presentation"]
        )
        .agg(
            assessments_due=("id_assessment", "nunique")
        )
        .reset_index()
    )

    # Create one row per student-course record
    student_info = pd.read_csv(
        RAW / "studentInfo.csv"
    )

    result = student_info[KEYS].merge(
        due_features,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one"
    )

    result = result.merge(
        submitted_features,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    result["assessments_due"] = (
        result["assessments_due"]
        .fillna(0)
        .astype(int)
    )

    count_columns = [
        "assessments_submitted",
        "scored_assessments"
    ]

    result[count_columns] = (
        result[count_columns]
        .fillna(0)
        .astype(int)
    )

    # No observed score remains missing; it is not treated as zero.
    result["submission_rate"] = (
        result["assessments_submitted"]
        .div(
            result["assessments_due"].where(
                result["assessments_due"] > 0
            )
        )
    )

    result.to_csv(OUTPUT, index=False)

    print("\nAssessments due by Day 30:", len(due))
    print(
        "Unique due assessment IDs:",
        due["id_assessment"].nunique()
    )

    print(
        "Submissions for due assessments by Day 30:",
        len(valid_submissions)
    )

    print(
        "Student-course records:",
        len(result)
    )

    print("\nFeature summary:")
    print(
        result[
            [
                "assessments_due",
                "assessments_submitted",
                "average_score",
                "scored_assessments",
                "submission_rate"
            ]
        ].describe().round(3)
    )

    print("\nMissing values:")
    print(result.isna().sum())

    print(
        "\nDuplicate enrollment keys:",
        result.duplicated(KEYS).sum()
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
