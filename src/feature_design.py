
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

features = [
    # Student demographics
    ("gender", "studentInfo", "Categorical", "Student gender"),
    ("region", "studentInfo", "Categorical", "Geographical region"),
    ("highest_education", "studentInfo", "Categorical", "Prior education"),
    ("imd_band", "studentInfo", "Categorical", "Socioeconomic indicator"),
    ("age_band", "studentInfo", "Categorical", "Age category"),
    ("num_of_prev_attempts", "studentInfo", "Numeric", "Previous attempts"),
    ("studied_credits", "studentInfo", "Numeric", "Registered study credits"),
    ("disability", "studentInfo", "Categorical", "Disability indicator"),

    # Registration
    ("registration_timing", "studentRegistration", "Numeric",
     "Days relative to course start"),

    # VLE activity up to Day 30
    ("total_clicks", "studentVle", "Numeric", "Total VLE clicks"),
    ("active_days", "studentVle", "Numeric", "Distinct days with activity"),
    ("unique_sites", "studentVle", "Numeric", "Distinct learning sites"),
    ("average_daily_clicks", "studentVle", "Numeric", "Average clicks per active day"),
    ("early_activity", "studentVle", "Numeric", "Clicks during Days 0-14"),
    ("recent_activity", "studentVle", "Numeric", "Clicks during Days 15-30"),

    # Assessment activity
    ("assessments_available", "assessments", "Numeric",
     "Assessments due by Day 30"),
    ("assessments_submitted", "studentAssessment", "Numeric",
     "Assessments submitted by Day 30"),
    ("average_score", "studentAssessment", "Numeric",
     "Mean observed assessment score by Day 30"),
    ("submission_rate", "studentAssessment", "Numeric",
     "Submitted assessments / assessments due by Day 30"),
]

df = pd.DataFrame(
    features,
    columns=[
        "feature",
        "source_dataset",
        "data_type",
        "description"
    ]
)

df["cutoff_day"] = 30
df["leakage_rule"] = "Use only information available on or before Day 30"

df.to_csv(
    REPORTS / "feature_dictionary.csv",
    index=False
)

print("=" * 65)
print("EDUPREDICT FEATURE DESIGN")
print("=" * 65)

print(df.to_string(index=False))

print("\nTotal proposed features:", len(df))

print("\nExcluded from predictors:")
print("- final_result")
print("- date_unregistration")
print("- Any information recorded after Day 30")

print("\nSaved: reports/feature_dictionary.csv")
