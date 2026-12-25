
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

TRAIN_FILE = DATA / "day30_train.csv"
TEST_FILE = DATA / "day30_test.csv"

TARGET = "withdrawal_target"
GROUP = "id_student"

NUMERIC_FEATURES = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "total_clicks",
    "active_days",
    "unique_sites",
    "early_activity",
    "recent_activity",
    "assessments_due",
    "assessments_submitted",
    "average_score",
    "submission_rate",
]

CATEGORICAL_FEATURES = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "code_module",
    "code_presentation",
]

MISSING_COLUMNS = [
    "date_registration",
    "average_score",
    "submission_rate",
    "imd_band",
]

BINARY_FEATURES = [
    "registration_date_missing",
    "date_registration_missing",
    "average_score_missing",
    "submission_rate_missing",
    "imd_band_missing",
]


def add_missing_indicators(df):

    df = df.copy()

    for col in MISSING_COLUMNS:
        indicator = f"{col}_missing"
        df[indicator] = df[col].isna().astype(int)

    return df


def build_model():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    return model


def main():

    print("=" * 65)
    print("EDUPREDICT - LOGISTIC REGRESSION BASELINE")
    print("=" * 65)

    # Load datasets
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    # Create missingness indicators
    train = add_missing_indicators(train)
    test = add_missing_indicators(test)

    FEATURES = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + BINARY_FEATURES
    )

    # Validate required columns
    for name, df in [("Training", train), ("Test", test)]:

        missing = [
            col for col in FEATURES + [TARGET, GROUP]
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} dataset missing columns: {missing}"
            )

    # Prepare data
    X_train = train[FEATURES].copy()
    y_train = train[TARGET].copy()

    X_test = test[FEATURES].copy()
    y_test = test[TARGET].copy()

    # Verify student separation
    overlap = set(train[GROUP]) & set(test[GROUP])

    if overlap:
        raise ValueError(
            f"Student overlap detected: {len(overlap)}"
        )

    print("\nDATASET")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Predictor count:", len(FEATURES))
    print("Student overlap:", len(overlap))

    print("\nTraining withdrawal rate:",
          round(y_train.mean() * 100, 2), "%")

    print("Testing withdrawal rate:",
          round(y_test.mean() * 100, 2), "%")

    # Build and train model
    model = build_model()

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    # Test predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Evaluation
    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        ),
    }

    print("\n" + "=" * 65)
    print("TEST SET PERFORMANCE")
    print("=" * 65)

    for metric, value in results.items():
        print(f"{metric:12s}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        predictions,
        target_names=["Not Withdrawn", "Withdrawn"],
        zero_division=0,
    ))

    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    # Save model
    output = ROOT / "reports" / "logistic_regression_baseline.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output)

    # Save evaluation metrics
    metrics_file = ROOT / "reports" / "baseline_metrics.csv"

    pd.DataFrame(
        [results]
    ).to_csv(metrics_file, index=False)

    print("\nSAVED FILES")
    print("Model:", output)
    print("Metrics:", metrics_file)

    print("\nLogistic Regression baseline completed.")


if __name__ == "__main__":
    main()
