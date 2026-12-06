"""Run the pipeline on NHANES: real people, real labs, and a measurement answer key.

Run:  python run_nhanes.py        (needs data/external/nhanes - see README.md)

NHANES asks people what a doctor has told them AND measures them. The questionnaire goes
into the Diagnoses field the pipeline reads; the labs and blood pressures never touch the
pipeline and become the answer key. So this measures something no other run in the project
can: how many real cases a cohort built from diagnosis codes alone would MISS.
"""

import pandas as pd

from cleancohort.load_nhanes import main as load_nhanes
from cleancohort.pipeline import run_pipeline

# Standard clinical cut-offs. Asthma and COPD have no NHANES measurement in this cycle -
# that needs spirometry - so they are scored by the questionnaire only.
MEASURED = {
    "type2_diabetes": lambda g: (g.hba1c >= 6.5) | (g.glucose_mg_dl >= 126),
    "hypertension": lambda g: (g.sbp >= 140) | (g.dbp >= 90),
    "depression": lambda g: g.phq9 >= 10,
}
HAS_MEASUREMENT = {
    "type2_diabetes": lambda g: g.hba1c.notna() | g.glucose_mg_dl.notna(),
    "hypertension": lambda g: g.sbp.notna(),
    "depression": lambda g: g.phq9.notna(),
}


def agreement_table(dataset: pd.DataFrame, gold: pd.DataFrame, crosswalk: pd.DataFrame):
    coded = dataset.merge(crosswalk, on="study_id").merge(gold, left_on="mrn", right_on="MRN")
    rows = []
    for concept, rule in MEASURED.items():
        sub = coded[HAS_MEASUREMENT[concept](coded)]
        measured = rule(sub).fillna(False)
        flagged = sub[f"has_{concept}"].astype(bool)
        both = int((measured & flagged).sum())
        rows.append({
            "condition": concept,
            "people_measured": len(sub),
            "measurement_positive": int(measured.sum()),
            "also_in_coded_cohort": both,
            "sensitivity_of_codes": round(both / max(int(measured.sum()), 1), 2),
            "undiagnosed_missed": int((measured & ~flagged).sum()),
            "coded_but_normal_now": int((~measured & flagged).sum()),
        })
    return pd.DataFrame(rows)


def borderline_check(raw_dir, dataset, crosswalk) -> str:
    ehr = pd.read_csv(f"{raw_dir}/ehr_export.csv", dtype=str)
    borderline = set(ehr.loc[ehr["Diagnoses"].str.contains("borderline", na=False), "MRN"])
    coded = dataset.merge(crosswalk, on="study_id")
    hit = coded[coded["mrn"].isin(borderline) & coded["has_type2_diabetes"].astype(bool)]
    return f"{len(borderline)} people told 'borderline diabetes'; {len(hit)} wrongly coded diabetic"


def main():
    raw_dir, gold = load_nhanes()
    result = run_pipeline(raw_dir=raw_dir, out_dir="data/output_nhanes",
                          secure_dir="data/secure_nhanes", method="rules")
    dataset = result["dataset"]
    crosswalk = pd.read_csv("data/secure_nhanes/crosswalk_KEEP_PRIVATE.csv", dtype=str)

    pd.set_option("display.width", 200, "display.max_columns", 15)
    print("\n=== What happened ===")
    for k, v in result["stats"].items():
        print(f"  {k:<22} {v}")

    print("\n=== Coded cohort vs the measurements (the answer key the pipeline never saw) ===")
    print(agreement_table(dataset, gold, crosswalk).to_string(index=False))

    print("\n=== Lookalike trap, on real people ===")
    print(" ", borderline_check(raw_dir, dataset, crosswalk))

    # NHANES includes children; published prevalence for these conditions is for adults,
    # so an age-20 floor is what makes these numbers comparable to the literature.
    adults = dataset[dataset["age_at_index"] >= 20]
    print(f"\n=== Prevalence from the diagnosis field, adults 20+ (n={len(adults)}) ===")
    for c in ["type2_diabetes", "hypertension", "asthma", "copd", "depression"]:
        n = int(adults[f"has_{c}"].sum())
        print(f"  {c:<16} {n:>5} / {len(adults)}  ({n / len(adults):.1%})")

    print("\n=== Top unmapped terms ===")
    print("  none" if result["unmapped"].empty
          else result["unmapped"].head(8).to_string(index=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# KEY POINTS
# - Run: python run_nhanes.py   (after downloading the NHANES files, see README.md)
# - 9,254 real people. The point of this run is the agreement table: the questionnaire
#   answers go INTO the pipeline, the labs and blood pressures stay OUT and judge it, so
#   for the first time the project can count cases a cohort would miss rather than guess.
# - What it says: a cohort built from diagnosis codes alone finds 69% of people whose
#   HbA1c or fasting glucose is diabetic, 63% of those measuring hypertensive, and NONE of
#   the 459 who score 10+ on the PHQ-9, because NHANES never asks "were you told you have
#   depression". That is the argument for reading notes and surveys in one sentence.
# - "coded_but_normal_now" is NOT an error: 1,152 people were told they have hypertension
#   and measure below 140/90 today. That is usually treatment working, and a study that
#   calls them false positives would be measuring medication, not disease.
# - Asthma and COPD have no row: NHANES measures them with spirometry, which this cycle
#   does not include. Scoring them against nothing would be worse than leaving them out.
# - Prevalence is reported for adults 20+ because that is the denominator the published
#   NHANES figures use. The numbers land where the literature does (diagnosed diabetes
#   13.4%, hypertension 32.3%, lifetime asthma 15.5%), which is the check that the loader
#   reads the files correctly.
# - It found a real bug on the first run: 1,426 weights were deleted as impossible because
#   PLAUSIBLE_RANGES started at 25 kg and NHANES includes children. Now 2 kg.
# ---------------------------------------------------------------------------
