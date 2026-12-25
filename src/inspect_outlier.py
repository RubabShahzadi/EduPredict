from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

info = pd.read_csv(RAW / "studentInfo.csv")

registration = pd.read_csv(
    RAW / "studentRegistration.csv",
    na_values=["?"]
)

courses = pd.read_csv(RAW / "courses.csv")

keys = ["code_module", "code_presentation", "id_student"]

registration["date_unregistration"] = pd.to_numeric(
    registration["date_unregistration"],
    errors="coerce"
)

data = info.merge(
    registration[keys + ["date_unregistration"]],
    on=keys,
    how="left"
)

data = data.merge(
    courses,
    on=["code_module", "code_presentation"],
    how="left"
)

outlier = data[
    data["date_unregistration"] >
    data["module_presentation_length"]
]

print("\nOUT-OF-RANGE WITHDRAWAL RECORD")
print("=" * 60)

print(outlier.to_string(index=False))