
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"


def main():

    df = pd.read_csv(DATA)

    print("=" * 65)
    print("EDUPREDICT — STUDENT OVERLAP INVESTIGATION")
    print("=" * 65)

    records_per_student = df.groupby(
        "id_student"
    ).size()

    print("\nTotal student-course records:", len(df))
    print("Unique students:", df["id_student"].nunique())

    print("\nRecords per student:")
    print(records_per_student.value_counts().sort_index())

    print("\nStudents with multiple course records:")
    print((records_per_student > 1).sum())

    print("\nMaximum records per student:")
    print(records_per_student.max())

    print("\nTarget distribution by record:")
    print(df["withdrawal_target"].value_counts())

    student_target_counts = (
        df.groupby("id_student")["withdrawal_target"]
        .nunique()
    )

    print(
        "\nStudents with different outcomes across records:",
        (student_target_counts > 1).sum()
    )

    print("\nCourse presentation distribution:")
    print(
        df.groupby(
            ["code_module", "code_presentation"]
        ).size().sort_values(ascending=False)
    )

    print("\nInvestigation complete.")


if __name__ == "__main__":
    main()
