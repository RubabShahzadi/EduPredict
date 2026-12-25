from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)


def main():
    info = pd.read_csv(RAW / "studentInfo.csv")

    registration = pd.read_csv(
        RAW / "studentRegistration.csv",
        na_values=["?"]
    )

    courses = pd.read_csv(RAW / "courses.csv")

    keys = [
        "code_module",
        "code_presentation",
        "id_student"
    ]

    registration["date_unregistration"] = pd.to_numeric(
        registration["date_unregistration"],
        errors="coerce"
    )

    data = info.merge(
        registration[keys + ["date_unregistration"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    data = data.merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one"
    )

    data["is_withdrawn"] = (
        data["final_result"] == "Withdrawn"
    )

    date = data["date_unregistration"]

    unknown_timing = (
        data["is_withdrawn"] & date.isna()
    )

    contradictory = (
        ~data["is_withdrawn"] & date.notna()
    )

    pre_course_withdrawal = (
        data["is_withdrawn"] &
        date.notna() &
        (date < 0)
    )

    out_of_range = (
        date.notna() &
        (date > data["module_presentation_length"])
    )

    print("\n" + "=" * 65)
    print("DATA QUALITY SUMMARY")
    print("=" * 65)

    print("Unknown withdrawal timing:", int(unknown_timing.sum()))
    print("Contradictory records:", int(contradictory.sum()))
    print("Pre-course withdrawals:", int(pre_course_withdrawal.sum()))
    print("Dates beyond course length:", int(out_of_range.sum()))

    results = []

    for cutoff in [14, 30, 45]:

        withdrawn_by_cutoff = (
            data["is_withdrawn"] &
            date.notna() &
            (date >= 0) &
            (date <= cutoff)
        )

        pre_course = (
            data["is_withdrawn"] &
            date.notna() &
            (date < 0)
        )

        eligible = (
            (
                data["is_withdrawn"] &
                date.notna() &
                (date > cutoff)
            )
            |
            (
                ~data["is_withdrawn"] &
                date.isna()
            )
        )

        eligible_data = data.loc[eligible]

        positive = int(eligible_data["is_withdrawn"].sum())
        negative = len(eligible_data) - positive

        row = {
            "cutoff_day": cutoff,
            "eligible_records": len(eligible_data),
            "eligible_withdrawn": positive,
            "eligible_non_withdrawn": negative,
            "withdrawal_rate_pct": round(
                positive / len(eligible_data) * 100, 2
            ),
            "withdrawn_after_cutoff": positive,
            "withdrawn_on_or_before_cutoff": int(
                withdrawn_by_cutoff.sum()
            ),
            "pre_course_withdrawals": int(pre_course.sum()),
            "unknown_timing_excluded": int(unknown_timing.sum()),
            "contradictory_records_excluded": int(
                contradictory.sum()
            )
        }

        results.append(row)

        print("\n" + "=" * 65)
        print(f"DAY {cutoff} — CLEAN ELIGIBILITY COHORT")
        print("=" * 65)

        for key, value in row.items():
            print(f"{key}: {value}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS / "cutoff_eligibility_clean.csv",
        index=False
    )

    print("\nSaved: reports/cutoff_eligibility_clean.csv")
    print("\nClean cutoff analysis completed!")


if __name__ == "__main__":
    main()