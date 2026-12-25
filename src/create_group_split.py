
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"
PROCESSED = ROOT / "data" / "processed"

TRAIN_OUTPUT = PROCESSED / "day30_train.csv"
TEST_OUTPUT = PROCESSED / "day30_test.csv"

TARGET = "withdrawal_target"
GROUP = "id_student"


def main():

    df = pd.read_csv(DATA)

    print("=" * 65)
    print("EDUPREDICT — STUDENT-LEVEL TRAIN/TEST SPLIT")
    print("=" * 65)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # First fold is reserved as the untouched test set.
    train_idx, test_idx = next(
        splitter.split(
            X=df,
            y=df[TARGET],
            groups=df[GROUP]
        )
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    # Verify student-level separation.
    train_students = set(train[GROUP])
    test_students = set(test[GROUP])

    overlap = train_students.intersection(test_students)

    assert len(overlap) == 0, "Student overlap detected!"

    # Verify both partitions contain both target classes.
    assert train[TARGET].nunique() == 2
    assert test[TARGET].nunique() == 2

    # Save datasets.
    train.to_csv(TRAIN_OUTPUT, index=False)
    test.to_csv(TEST_OUTPUT, index=False)

    print("\nTRAINING SET")
    print("Records:", len(train))
    print("Unique students:", train[GROUP].nunique())
    print(
        "Withdrawal rate:",
        round(train[TARGET].mean() * 100, 2), "%"
    )

    print("\nTEST SET — KEEP UNTOUCHED")
    print("Records:", len(test))
    print("Unique students:", test[GROUP].nunique())
    print(
        "Withdrawal rate:",
        round(test[TARGET].mean() * 100, 2), "%"
    )

    print("\nSPLIT VALIDATION")
    print("Student overlap:", len(overlap))
    print("Group separation:", "PASS" if not overlap else "FAIL")

    print(
        "Train percentage:",
        round(len(train) / len(df) * 100, 2), "%"
    )

    print(
        "Test percentage:",
        round(len(test) / len(df) * 100, 2), "%"
    )

    print("\nTarget distribution in training:")
    print(train[TARGET].value_counts())

    print("\nTarget distribution in testing:")
    print(test[TARGET].value_counts())

    print("\nSaved training data:", TRAIN_OUTPUT)
    print("Saved test data:", TEST_OUTPUT)


if __name__ == "__main__":
    main()
