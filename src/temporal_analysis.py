
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def main():
    courses = pd.read_csv(RAW / "courses.csv")
    assessments = pd.read_csv(RAW / "assessments.csv", na_values=["?"])
    vle = pd.read_csv(RAW / "studentVle.csv", usecols=["date"])
    student_assessment = pd.read_csv(
        RAW / "studentAssessment.csv",
        usecols=["date_submitted", "score"],
        na_values=["?"]
    )
    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    print("\n" + "=" * 60)
    print("COURSE PRESENTATION LENGTH")
    print("=" * 60)
    print(courses["module_presentation_length"].describe())

    print("\n" + "=" * 60)
    print("ASSESSMENT DEADLINES")
    print("=" * 60)
    print(assessments["date"].describe())
    print("\nAssessments due by candidate cutoff:")
    for day in [14, 30, 45]:
        print(
            f"Day {day}:",
            (assessments["date"] <= day).sum(),
            "assessments"
        )

    print("\n" + "=" * 60)
    print("VLE ENGAGEMENT TIMING")
    print("=" * 60)
    print(vle["date"].describe())

    for day in [14, 30, 45]:
        print(
            f"VLE records on or before Day {day}:",
            (vle["date"] <= day).sum()
        )

    print("\n" + "=" * 60)
    print("ASSESSMENT SUBMISSION TIMING")
    print("=" * 60)
    print(student_assessment["date_submitted"].describe())

    for day in [14, 30, 45]:
        print(
            f"Submissions on or before Day {day}:",
            (student_assessment["date_submitted"] <= day).sum()
        )

    print("\n" + "=" * 60)
    print("WITHDRAWAL TIMING")
    print("=" * 60)

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    dates = registration["date_unregistration"].dropna()

    print(dates.describe())

    for day in [14, 30, 45]:
        print(
            f"Unregistrations on or before Day {day}:",
            (dates <= day).sum()
        )

    print("\nTemporal analysis completed!")


if __name__ == "__main__":
    main()
