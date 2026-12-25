
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

# Load trained XGBoost model
model = joblib.load(REPORTS / "xgboost.joblib")

# Correct pipeline step names
preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

# Extract feature names and importance
feature_names = preprocessor.get_feature_names_out()
importance = classifier.feature_importances_

results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

results = results.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# Save CSV
results.to_csv(
    REPORTS / "xgboost_feature_importance.csv",
    index=False
)

print("=" * 65)
print("TOP 15 IMPORTANT FEATURES - XGBOOST")
print("=" * 65)

print(results.head(15).to_string(index=False))

# Plot top 15
top_features = results.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.title("XGBoost - Top 15 Important Features")
plt.tight_layout()

plt.savefig(
    REPORTS / "feature_importance.png",
    dpi=300
)

plt.show()

print("\nSaved:")
print(REPORTS / "xgboost_feature_importance.csv")
print(REPORTS / "feature_importance.png")
