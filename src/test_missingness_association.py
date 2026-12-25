
from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "day30_model_dataset.csv"


def cramers_v(table):

    chi2 = chi2_contingency(table, correction=False)[0]

    n = table.to_numpy().sum()
    rows, cols = table.shape

    denominator = n * min(rows - 1, cols - 1)

    return np.sqrt(chi2 / denominator)


def main():

    df = pd.read_csv(DATA)

    features = [
        "average_score",
        "submission_rate",
        "date_registration"
    ]

    print("=" * 65)
    print("EDUPREDICT — MISSINGNESS ASSOCIATION TESTS")
    print("=" * 65)

    for feature in features:

        print("\n" + "=" * 50)
        print("FEATURE:", feature)
        print("=" * 50)

        missing = df[feature].isna()

        table = pd.crosstab(
            missing,
            df["withdrawal_target"]
        )

        chi2, p_value, dof, expected = chi2_contingency(
            table,
            correction=False
        )

        effect_size = cramers_v(table)

        print("\nContingency table:")
        print(table)

        print("\nChi-square:", round(chi2, 4))
        print("Degrees of freedom:", dof)
        print("P-value:", f"{p_value:.8g}")
        print("Cramer's V:", round(effect_size, 4))

        print(
            "Minimum expected cell frequency:",
            round(expected.min(), 3)
        )

    print("\nInterpretation guide:")
    print("Cramer's V near 0 = weak association.")
    print("P-value below 0.05 = evidence of association.")

    print("\nTests completed.")


if __name__ == "__main__":
    main()
