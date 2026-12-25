
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"


def main():

    df = pd.read_csv(DATA)

    X = df.drop(columns=["withdrawal_target"])
    y = df["withdrawal_target"]
    groups = df["id_student"]

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    print("=" * 65)
    print("EDUPREDICT — STRATIFIED GROUP SPLIT VALIDATION")
    print("=" * 65)

    print("\nOverall dataset:")
    print("Records:", len(df))
    print("Unique students:", groups.nunique())
    print(
        "Withdrawal rate:",
        round(y.mean() * 100, 2), "%"
    )

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1
    ):

        train = df.iloc[train_idx]
        test = df.iloc[test_idx]

        train_students = set(train["id_student"])
        test_students = set(test["id_student"])

        overlap = train_students.intersection(test_students)

        print(f"\n{'=' * 25} FOLD {fold} {'=' * 25}")

        print("\nTraining:")
        print("Records:", len(train))
        print("Unique students:", train["id_student"].nunique())
        print(
            "Withdrawal rate:",
            round(train["withdrawal_target"].mean() * 100, 2),
            "%"
        )

        print("\nTesting:")
        print("Records:", len(test))
        print("Unique students:", test["id_student"].nunique())
        print(
            "Withdrawal rate:",
            round(test["withdrawal_target"].mean() * 100, 2),
            "%"
        )

        print("\nStudent overlap:", len(overlap))
        print("Group separation:", "PASS" if not overlap else "FAIL")

        print("\nTest target counts:")
        print(test["withdrawal_target"].value_counts().sort_index())

    print("\nAll folds inspected.")


if __name__ == "__main__":
    main()
