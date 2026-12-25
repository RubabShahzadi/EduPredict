
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"


def main():

    df = pd.read_csv(DATA)

    features = [
        "total_clicks",
        "active_days",
        "unique_sites",
        "average_daily_clicks",
        "early_activity",
        "recent_activity",
        "assessments_due",
        "assessments_submitted",
        "average_score",
        "scored_assessments",
        "submission_rate",
        "date_registration"
    ]

    print("=" * 65)
    print("EDUPREDICT — FEATURE CORRELATION INVESTIGATION")
    print("=" * 65)

    correlation = df[features].corr(method="spearman")

    print("\nSpearman correlation matrix:")
    print(correlation.round(3).to_string())

    print("\nHighly correlated feature pairs (|rho| >= 0.85):")

    for i in range(len(features)):
        for j in range(i + 1, len(features)):

            value = correlation.iloc[i, j]

            if pd.notna(value) and abs(value) >= 0.85:

                print(
                    f"{features[i]} <-> {features[j]}: "
                    f"{value:.3f}"
                )

    print("\nInvestigation complete.")


if __name__ == "__main__":
    main()
