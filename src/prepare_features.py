
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_train.csv"

TARGET = "withdrawal_target"
GROUP = "id_student"

# Numerical predictors
NUMERIC_FEATURES = [
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "registration_date_missing",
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

# Categorical predictors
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

# Explicit missingness indicators
MISSING_INDICATORS = [
    "date_registration",
    "average_score",
    "submission_rate",
    "imd_band",
]


def main():

    df = pd.read_csv(DATA)

    print("=" * 65)
    print("EDUPREDICT - FEATURE PREPARATION INSPECTION")
    print("=" * 65)

    # 1. Verify required columns
    required = (
        [TARGET, GROUP]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    missing_columns = [
        col for col in required
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # 2. Verify target and group
    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1.")

    if df[GROUP].isna().any():
        raise ValueError("Student IDs contain missing values.")

    # 3. Construct predictors
    selected_features = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    X = df[selected_features].copy()
    y = df[TARGET].copy()
    groups = df[GROUP].copy()

    # 4. Create explicit missingness indicators
    for col in MISSING_INDICATORS:
        indicator = f"{col}_missing"
        X[indicator] = X[col].isna().astype(int)

    # 5. Check numeric and categorical missingness
    numeric_missing = (
        X[NUMERIC_FEATURES].isna().sum()
    )

    categorical_missing = (
        X[CATEGORICAL_FEATURES].isna().sum()
    )

    print("\nDATASET")
    print("Training records:", len(df))
    print("Predictor columns:", X.shape[1])
    print("Unique student groups:", groups.nunique())
    print("Target distribution:")
    print(y.value_counts().sort_index())

    print("\nNUMERICAL MISSING VALUES")
    print(numeric_missing[numeric_missing > 0])

    print("\nCATEGORICAL MISSING VALUES")
    print(categorical_missing[categorical_missing > 0])

    print("\nMISSINGNESS INDICATORS")
    for col in MISSING_INDICATORS:
        indicator = f"{col}_missing"
        print(indicator, ":", int(X[indicator].sum()))

    # 6. Validate selected features
    assert TARGET not in X.columns
    assert GROUP not in X.columns
    assert X.columns.is_unique

    # Identifier columns must not be predictors
    forbidden_predictors = [
        "id_student",
        "final_result",
        "date_unregistration",
    ]

    found_forbidden = [
        col for col in forbidden_predictors
        if col in X.columns
    ]

    assert not found_forbidden, (
        f"Forbidden predictors found: {found_forbidden}"
    )

    # Verify missingness indicators
    for col in MISSING_INDICATORS:
        indicator = f"{col}_missing"
        assert X[indicator].isin([0, 1]).all()

    # Verify existing registration indicator
    assert X["registration_date_missing"].isin([0, 1]).all()

    # Verify no redundant predictors
    assert "average_daily_clicks" not in X.columns
    assert "scored_assessments" not in X.columns

    print("\nVALIDATION")
    print("Target validation: PASS")
    print("Student ID exclusion: PASS")
    print("Forbidden outcome columns: PASS")
    print("Missingness indicators: PASS")
    print("Redundant feature exclusion: PASS")
    print("Feature column uniqueness: PASS")

    print("\nSelected numerical features:", len(NUMERIC_FEATURES))
    print("Selected categorical features:", len(CATEGORICAL_FEATURES))
    print("Total predictors including indicators:", X.shape[1])

    print("\nFeature preparation inspection complete.")
    print("No imputation or encoding performed yet.")
    print("No original dataset has been modified.")


if __name__ == "__main__":
    main()
