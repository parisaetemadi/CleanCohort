"""Score the note reader against real radiology reports that carry a human answer key.

Run:  python eval_openi.py     (needs data/external/openi/ - see README.md)

Open-i (NLM Indiana chest X-ray collection) is 3,955 de-identified radiology reports, each
indexed BY HAND with MeSH terms. That answer key is what MTSamples lacks, so this is the
first place in the project where a false positive can be counted instead of guessed:

  SENSITIVITY  of the reports a human indexed as COPD/emphysema, how many the rules find.
  PPV          of the reports the rules call COPD, how many the human agreed with.
  TRAPS        reports indexed as subcutaneous/mediastinal emphysema or pulmonary
               hypertension. A human says these are NOT our conditions; each one the rules
               code is a miscoding, exactly counted.
  NORMALS      1,391 reports a human indexed as "normal". Any affirmed mention here is a
               false positive with no argument available.
"""

import glob
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from cleancohort.step4_read_notes import extract_with_rules

REPORTS = Path("data/external/openi/ecgen-radiology")

GOLD_SECTIONS = ("FINDINGS", "IMPRESSION")

# MeSH heads (the part before the first "/") that a human indexer used for our conditions.
GOLD_LABELS = {
    "copd": {"emphysema", "pulmonary emphysema", "bullous emphysema",
             "centrilobular emphysema", "panlobular emphysema",
             "pulmonary disease, chronic obstructive", "chronic obstructive lung disease",
             "obstructive lung disease", "lung diseases, obstructive",
             "pulmonary disease, obstructive",
             "pulmonary disease, chronic obstructive, severe early-onset"},
    "hypertension": {"hypertension"},
}

# Indexed by a human as a DIFFERENT disease whose name contains one of ours.
TRAP_LABELS = {
    "copd": {"subcutaneous emphysema", "mediastinal emphysema"},
    "hypertension": {"hypertension, pulmonary", "pulmonary hypertension",
                     "pulmonary arterial hypertension"},
}


def load_reports() -> list[dict]:
    paths = sorted(glob.glob(str(REPORTS / "*.xml")))
    if not paths:
        sys.exit(f"{REPORTS} not found - see 'Free health data' in README.md for the download")
    out = []
    for path in paths:
        root = ET.parse(path).getroot()
        text = " ".join(
            (node.text or "").strip()
            for node in root.iter("AbstractText")
            if node.get("Label") in GOLD_SECTIONS
        ).strip()
        heads = {(m.text or "").split("/")[0].strip().lower()
                 for m in root.iter("major") if m.text}
        if text:
            out.append({"text": text, "heads": heads})
    return out


def read(report: dict) -> set[str]:
    mentions, _ = extract_with_rules(report["text"])
    return {m["concept"] for m in mentions if m["status"] == "affirmed"}


def score_table(reports) -> pd.DataFrame:
    rows = []
    for concept, labels in GOLD_LABELS.items():
        tp = fn = fp = 0
        for r in reports:
            gold = bool(labels & r["heads"])
            got = concept in r["found"]
            tp += gold and got
            fn += gold and not got
            fp += got and not gold
        rows.append({"condition": concept, "gold_positive": tp + fn, "found": tp,
                     "sensitivity": round(tp / (tp + fn), 2) if tp + fn else float("nan"),
                     "false_positive": fp,
                     "ppv": round(tp / (tp + fp), 2) if tp + fp else float("nan")})
    return pd.DataFrame(rows)


def trap_table(reports) -> pd.DataFrame:
    rows = []
    for concept, labels in TRAP_LABELS.items():
        traps = [r for r in reports if labels & r["heads"]]
        miscoded = sum(concept in r["found"] for r in traps)
        rows.append({"condition": concept, "trap_reports": len(traps), "miscoded": miscoded})
    return pd.DataFrame(rows)


def normal_table(reports) -> tuple[pd.DataFrame, int]:
    normals = [r for r in reports if "normal" in r["heads"]]
    counts = {}
    for r in normals:
        for concept in r["found"]:
            counts[concept] = counts.get(concept, 0) + 1
    df = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]),
                      columns=["condition", "false_positives"])
    return df, len(normals)


def main():
    reports = load_reports()
    for r in reports:
        r["found"] = read(r)
    print(f"{len(reports):,} real radiology reports, MeSH-indexed by hand (Open-i)\n")

    print("=== Against the human answer key ===")
    print(score_table(reports).to_string(index=False))

    print("\n=== Lookalike traps a human says are a different disease ===")
    print(trap_table(reports).to_string(index=False))

    fp, n_normal = normal_table(reports)
    print(f"\n=== False positives on {n_normal:,} reports indexed 'normal' ===")
    print("none" if fp.empty else fp.to_string(index=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# KEY POINTS
# - This is the only score in the project with a HUMAN answer key on text nobody wrote for
#   us. MTSamples gives recall floors (no labels, so a miss may be the measuring
#   instrument); Open-i reports are indexed by hand with MeSH, so a false positive here is
#   a real one and PPV is a real number.
# - Gold labels come from <major> MeSH terms only. Those are assigned by a person; the
#   <automatic> terms in the same files are machine-generated and would make this circular.
# - Only FINDINGS and IMPRESSION are read. The MeSH terms describe the image, so scoring
#   the reader on INDICATION ("XXXX yr old with COPD") would credit it for history the
#   indexer was not labelling.
# - Chest X-rays mean only COPD has gold positives; diabetes, asthma and depression are
#   not what a chest film is indexed for. That is why the other two tables matter more:
#   the traps and the 1,363 "normal" reports measure precision for every condition.
# - Finding this corpus changed the code twice: "emphysematous" was missing from the
#   vocabulary (sensitivity 0.75 -> 0.93) and hedges were being read as facts
#   (PPV 0.84 -> 0.99). Both were invisible on MTSamples, which has no answer key.
# - The one remaining false positive is "pneumonia superimposed on changes of emphysema",
#   where the report asserts emphysema and the indexer labelled only the pneumonia. Left
#   alone on purpose: the reader is right and the gold is thin.
# - Licence: CC BY-NC-ND. Fine to score against, so the files are gitignored and never
#   vendored, and nothing derived from them ships in the repo.
# ---------------------------------------------------------------------------
