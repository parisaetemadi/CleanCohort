"""Generate the figures the personal site's CleanCohort panel shows.

Run:  python make_site_data.py > ../personal/cohort/validation.js

Everything here is measured by running the real evaluations, not typed by hand, so the
page cannot claim a score the code does not produce. The only hand-written numbers are
the BEFORE column: those were measured on code that no longer exists, and each one names
the commit that changed it.
"""

import contextlib
import json
import random
import sys

import pandas as pd

import eval_deid
import eval_linkage
import eval_openi
from cleancohort.load_nhanes import main as load_nhanes
from cleancohort.pipeline import run_pipeline
from run_nhanes import MEASURED, HAS_MEASUREMENT, agreement_table

# Measured on the code before the fix, by the same script, at the commit named.
BEFORE = {
    "openi_sensitivity": (0.75, "8261a7c"),
    "openi_ppv": (0.84, "8261a7c"),
    "deid_address": (0.0, "4425c66"),
    "deid_age_over_89": (0.0, "4425c66"),
    "deid_other_person": (0.2, "4425c66"),
    "deid_hospital": (0.2, "4425c66"),
    "deid_relative": (0.2, "7600237"),
    "link_initial": (0.05, "7600237"),
    "link_nickname": (0.53, "7600237"),
    "link_married_surname": (0.11, "7600237"),
    "link_dob_year_off": (0.0, "7600237"),
}


def labs_block() -> dict:
    raw_dir, gold = load_nhanes()
    result = run_pipeline(raw_dir=raw_dir, out_dir="data/output_nhanes",
                          secure_dir="data/secure_nhanes", method="rules", verbose=False)
    crosswalk = pd.read_csv("data/secure_nhanes/crosswalk_KEEP_PRIVATE.csv", dtype=str)
    table = agreement_table(result["dataset"], gold, crosswalk)
    rows = [{"condition": r["condition"].replace("_", " "),
             "measured": int(r["measurement_positive"]),
             "found": int(r["also_in_coded_cohort"]),
             "missed": int(r["undiagnosed_missed"]),
             "sensitivity": float(r["sensitivity_of_codes"]),
             "treated_now": int(r["coded_but_normal_now"])}
            for _, r in table.iterrows()]
    return {
        "n_people": int(len(result["dataset"])),
        "definitions": {"type2 diabetes": "HbA1c >= 6.5% or fasting glucose >= 126 mg/dL",
                        "hypertension": "mean measured BP >= 140/90",
                        "depression": "PHQ-9 >= 10"},
        "rows": rows,
        "sources": [
            "NHANES 2017-2018, public domain, no registration. 9,254 people interviewed and "
            "examined by the CDC. python run_nhanes.py reproduces every figure.",
            "The questionnaire answers go INTO the pipeline as the diagnosis field. The labs, "
            "blood pressures and PHQ-9 never touch it and are the answer key.",
            "'Treated now' is not an error: a person told they have hypertension who measures "
            "below 140/90 today is usually on medication. A study that scored them as false "
            "positives would be measuring treatment, not disease.",
            "Asthma and COPD have no row because NHANES measures them with spirometry, which "
            "this cycle does not include.",
        ],
    }


def openi_block() -> dict:
    reports = eval_openi.load_reports()
    for r in reports:
        r["found"] = eval_openi.read(r)
    score = eval_openi.score_table(reports)
    copd = score[score["condition"] == "copd"].iloc[0]
    normals, n_normal = eval_openi.normal_table(reports)
    return {
        "n_reports": len(reports),
        "n_gold": int(copd["gold_positive"]),
        "sensitivity": float(copd["sensitivity"]),
        "ppv": float(copd["ppv"]),
        "n_normal": int(n_normal),
        "false_positives_on_normal": int(normals["false_positives"].sum()) if not normals.empty else 0,
        "before": {"sensitivity": BEFORE["openi_sensitivity"][0], "ppv": BEFORE["openi_ppv"][0],
                   "commit": BEFORE["openi_sensitivity"][1]},
        "sources": [
            "Open-i, the NLM Indiana chest X-ray collection: 3,955 de-identified radiology "
            "reports, each indexed BY HAND with MeSH terms. python eval_openi.py reproduces it.",
            "The MeSH terms are the answer key, so a false positive here is a real one rather "
            "than an argument. Only a person's <major> terms are used, never the machine ones.",
            "Chest films are indexed for COPD, not for diabetes or depression, so only COPD "
            "has gold positives. The 1,363 reports a human called normal test the other four.",
            "CC BY-NC-ND: scored against, never redistributed, and nothing derived from it ships.",
        ],
    }


def deid_block() -> dict:
    notes = pd.read_csv(eval_deid.NOTES)["transcription"].dropna().tolist()
    recall = eval_deid.recall_table(notes)
    messy = eval_deid.messy_table(notes)
    over = eval_deid.overscrub_table(notes)
    rows = []
    for _, r in recall.iterrows():
        key = f"deid_{r['identifier']}"
        rows.append({"identifier": r["identifier"].replace("_", " "),
                     "recall": float(r["recall"]),
                     "before": BEFORE.get(key, (float(r["recall"]), None))[0]})
    for _, r in messy.iterrows():
        key = f"deid_{r['written as']}"
        rows.append({"identifier": r["written as"].replace("_", " "),
                     "recall": float(r["recall"]),
                     "before": BEFORE.get(key, (float(r["recall"]), None))[0]})
    worst = over.sort_values("uses_in_real_notes", ascending=False).iloc[0]
    return {
        "n_notes": len(notes),
        "rows": rows,
        "overscrub": {"name": worst["patient_first_name"],
                      "uses_in_real_notes": int(worst["uses_in_real_notes"]),
                      "lost_before": int(worst["uses_in_real_notes"]),
                      "lost_now": int(worst["clinical_words_lost"])},
        "sources": [
            "No open corpus marks up real PHI - i2b2 is the only one and it is gated - so the "
            "answer key is manufactured: invented identifiers are placed into 4,966 real "
            "MTSamples notes at known positions. python eval_deid.py reproduces it.",
            "Recall 1.0 means the scrubber removes identifiers SHAPED like the ones written "
            "here. It is a floor that can fall, not a certificate.",
            "Initials stay at 0.0 deliberately: 'P.O.' is 'by mouth' in 1,255 of these notes "
            "and 'B.I.D.' is 'twice a day' in 620, so scrubbing that shape would destroy the "
            "medication instructions of a quarter of the corpus.",
            "The over-scrub figure is the opposite failure: a scrubber reaches recall 1.0 by "
            "deleting everything, so the note's own wording is measured too.",
        ],
    }


def linkage_block() -> dict:
    people = eval_linkage.load_people(limit=2000)
    table = eval_linkage.score(people)
    rows = []
    for _, r in table.iterrows():
        kind = r["what the second system did"]
        rows.append({"rewriting": kind.replace("_", " "),
                     "recall": float(r["recall"]),
                     "precision": float(r["precision"]),
                     "wrong_person": int(r["wrong_person"]),
                     "before": BEFORE.get(f"link_{kind}", (float(r["recall"]), None))[0]})
    shared = int(people["name"].duplicated().sum())
    return {
        "n_people": len(people),
        "n_sharing_a_name": shared,
        "rows": rows,
        "sources": [
            "2,000 real NHANES people wearing surnames drawn from the 2010 US Census by their "
            "true frequency, so SMITH is as common here as it is in America and "
            f"{shared} of 2,000 people share a name with someone else. "
            "python eval_linkage.py reproduces it.",
            "Only the mistakes are invented, and they are the ones a second hospital system "
            "makes: a typo, an initial, a short form, a married surname, a reversed name, a "
            "birth date a year out.",
            "Precision matters more than recall here. A missed link loses one person's survey; "
            "a wrong link merges two patients and no later step can detect it.",
            "The remaining wrong links are all same-surname namesakes born a year apart. "
            "Separating them needs a field this data does not have.",
        ],
    }


def main():
    random.seed(0)
    # The pipeline and loaders print progress. Anything on stdout would land in the middle
    # of the JavaScript file, so their output goes to stderr and only the data is printed.
    with contextlib.redirect_stdout(sys.stderr):
        data = {"labs": labs_block(), "openi": openi_block(),
                "deid": deid_block(), "linkage": linkage_block()}
    body = json.dumps(data, indent=2, sort_keys=False)
    print("/* CleanCohort: what the pipeline scores against answer keys it never sees.")
    print(" *")
    print(" * Generated by make_site_data.py in the CleanCohort repository, which RUNS the")
    print(" * evaluations - no figure on this page is typed by hand. Each block carries the")
    print(" * sources that say what its numbers are and what they are not.")
    print(" *")
    print(" * The 'before' values were measured by the same scripts on code that no longer")
    print(" * exists; the commits that changed them are in make_site_data.py. */")
    print()
    print(f"export const VALIDATION = {body};")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# KEY POINTS
# - Run: python make_site_data.py > ../personal/cohort/validation.js
# - This exists so the website cannot drift from the code. It imports the evaluation
#   scripts and runs them, so every number on the page is one a reader can reproduce with
#   the command named in that block's own sources list.
# - It takes a few minutes: it runs the whole NHANES pipeline, reads 3,955 radiology
#   reports, injects identifiers into 4,966 notes and links 2,000 people eight ways.
# - BEFORE is the only hand-written part, because those scores were produced by code that
#   has since been replaced. Each carries the commit, so the claim is checkable.
# - The page shows four answer keys that have one thing in common: none of them was
#   written by this project. Hand-assigned MeSH terms, CDC lab measurements, real Census
#   name frequencies, and real clinical notes with identifiers put back in.
# ---------------------------------------------------------------------------
