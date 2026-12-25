
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

TRAIN_FILE = DATA / "day30_train.csv"
TEST_FILE = DATA / "day30_test.csv"

TARGET = "withdrawal_target"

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
        df[f"{col}_missing"] = df[col].isna().astype(int)

    return df


def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ])


def evaluate_model(name, model, X_train, y_train, X_test, y_test):

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Model": name,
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
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric:12s}: {value:.4f}")

    model_path = REPORTS / f"{name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_path)

    print("Saved:", model_path)

    return results


def main():

    REPORTS.mkdir(parents=True, exist_ok=True)

    train = add_missing_indicators(pd.read_csv(TRAIN_FILE))
    test = add_missing_indicators(pd.read_csv(TEST_FILE))

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + BINARY_FEATURES
    )

    X_train = train[features]
    y_train = train[TARGET]

    X_test = test[features]
    y_test = test[TARGET]

    # Verify group separation
    overlap = set(train["id_student"]) & set(test["id_student"])

    if overlap:
        raise ValueError("Student overlap detected!")

    print("=" * 65)
    print("EDUPREDICT - TREE-BASED MODEL TRAINING")
    print("=" * 65)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Student overlap:", len(overlap))

    results = []

    # Random Forest
    rf = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    results.append(
        evaluate_model(
            "Random Forest",
            rf,
            X_train, y_train,
            X_test, y_test,
        )
    )

    # XGBoost
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())

    xgb = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative / positive,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    results.append(
        evaluate_model(
            "XGBoost",
            xgb,
            X_train, y_train,
            X_test, y_test,
        )
    )

    # Save comparison results
    comparison = pd.DataFrame(results)

    comparison_file = REPORTS / "tree_model_metrics.csv"
    comparison.to_csv(comparison_file, index=False)

    print("\n" + "=" * 65)
    print("TREE MODEL COMPARISON")
    print("=" * 65)

    print(comparison.to_string(index=False))

    print("\nSaved comparison:", comparison_file)
    print("\nTree model training completed.")


if __name__ == "__main__":
    main()
