
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def main():
    info = pd.read_csv(RAW / "studentInfo.csv")
    registration = pd.read_csv(RAW / "studentRegistration.csv")
    assessment = pd.read_csv(RAW / "studentAssessment.csv")
    assessments = pd.read_csv(RAW / "assessments.csv")
    vle = pd.read_csv(RAW / "vle.csv")

    print("\n" + "=" * 60)
    print("STUDENT INFORMATION")
    print("=" * 60)

    print("Unique students:", info["id_student"].nunique())
    print("Course presentations:",
          info.groupby(["code_module", "code_presentation"]).ngroups)

    print("\nFinal result distribution:")
    print(info["final_result"].value_counts(dropna=False))

    print("\nFinal result percentages:")
    print(
        info["final_result"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n" + "=" * 60)
    print("RELATIONSHIP CHECKS")
    print("=" * 60)

    print(
        "Student registration matching:",
        info["id_student"].isin(registration["id_student"]).mean() * 100,
        "%"
    )

    print(
        "Assessment ID matching:",
        assessment["id_assessment"].isin(
            assessments["id_assessment"]
        ).mean() * 100,
        "%"
    )

    print(
        "VLE site ID matching:",
        pd.read_csv(
            RAW / "studentVle.csv",
            usecols=["id_site"]
        )["id_site"].isin(vle["id_site"]).mean() * 100,
        "%"
    )

    print("\n" + "=" * 60)
    print("ASSESSMENT TYPES")
    print("=" * 60)
    print(assessments["assessment_type"].value_counts())

    print("\n" + "=" * 60)
    print("COURSE PRESENTATIONS")
    print("=" * 60)
    print(
        info.groupby(
            ["code_module", "code_presentation"]
        ).size()
    )

    print("\nRelationship inspection completed!")


if __name__ == "__main__":
    main()
