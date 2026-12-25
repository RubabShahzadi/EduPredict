
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

# Load Logistic Regression results
baseline = pd.read_csv(REPORTS / "baseline_metrics.csv")
baseline.insert(0, "Model", "Logistic Regression")

# Load Random Forest and XGBoost results
tree_models = pd.read_csv(REPORTS / "tree_model_metrics.csv")

# Combine all three models
comparison = pd.concat(
    [baseline, tree_models],
    ignore_index=True
)

# Sort by F1-score
comparison = comparison.sort_values(
    by="F1-score",
    ascending=False
).reset_index(drop=True)

# Save final comparison
output = REPORTS / "model_comparison.csv"
comparison.to_csv(output, index=False)

print("=" * 70)
print("EDUPREDICT - FINAL MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False, float_format="%.4f"))

print("\nBest model by F1-score:")
print(comparison.iloc[0]["Model"])

print(f"\nSaved comparison: {output}")
