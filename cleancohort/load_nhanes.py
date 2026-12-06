"""Turn NHANES public files into the messy export shape the pipeline expects."""

from pathlib import Path

import pandas as pd

CYCLE_DATE = "2018-06-30"

# Questionnaire answer -> the wording an EHR problem list would carry.
DIAGNOSIS_QUESTIONS = [
    ("DIQ010", {1: "diabetes", 3: "borderline diabetes"}),
    ("BPQ020", {1: "hypertension"}),
    ("MCQ010", {1: "asthma"}),
    ("MCQ160O", {1: "COPD"}),
    ("MCQ160G", {1: "emphysema"}),
]

HEALTH_WORDS = {1: "excellent", 2: "very good", 3: "good", 4: "fair", 5: "poor"}

FILES = {"DEMO_J": ["SEQN", "RIAGENDR", "RIDAGEYR"], "DIQ_J": ["SEQN", "DIQ010"],
         "BPQ_J": ["SEQN", "BPQ020"], "MCQ_J": ["SEQN", "MCQ010", "MCQ160O", "MCQ160G"],
         "DPQ_J": ["SEQN"] + [f"DPQ{n:03d}" for n in range(10, 100, 10)],
         "GHB_J": ["SEQN", "LBXGH"], "GLU_J": ["SEQN", "LBXGLU"], "BMX_J": ["SEQN", "BMXWT"],
         "BPX_J": ["SEQN"] + [f"BPX{s}{n}" for s in ("SY", "DI") for n in (1, 2, 3, 4)],
         "SMQ_J": ["SEQN", "SMQ020", "SMQ040"], "HUQ_J": ["SEQN", "HUQ010"]}


def read(xpt_dir: Path, name: str) -> pd.DataFrame:
    df = pd.read_sas(xpt_dir / f"{name}.xpt", format="xport")
    keep = [c for c in FILES[name] if c in df.columns]
    df = df[keep].copy()
    # A stored zero comes back from the XPT reader as 5.4e-79, not 0. Left alone, every
    # PHQ-9 "not at all" is a non-zero number and no depression score is ever 0.
    df = df.mask(df.abs() < 1e-70, 0.0)
    df["SEQN"] = df["SEQN"].astype(int)
    return df.set_index("SEQN")


def load_all(xpt_dir: Path, limit: int | None) -> pd.DataFrame:
    demo = read(xpt_dir, "DEMO_J")
    if limit:
        demo = demo.head(limit)
    wide = demo
    for name in FILES:
        if name != "DEMO_J":
            wide = wide.join(read(xpt_dir, name), how="left")
    return wide


def diagnosis_text(row) -> str:
    terms = [text for column, answers in DIAGNOSIS_QUESTIONS
             for code, text in answers.items() if row.get(column) == code]
    return "; ".join(terms)


def mean_bp(row) -> str:
    sbp = [row.get(f"BPXSY{n}") for n in (1, 2, 3, 4)]
    dbp = [row.get(f"BPXDI{n}") for n in (1, 2, 3, 4)]
    sbp = [v for v in sbp if pd.notna(v)]
    # A diastolic of 0 is NHANES' way of recording an unreadable sound, not a blood pressure.
    dbp = [v for v in dbp if pd.notna(v) and v > 0]
    if not sbp or not dbp:
        return ""
    return f"{round(sum(sbp) / len(sbp))}/{round(sum(dbp) / len(dbp))}"


def phq9(row):
    """PHQ-9 total. 7 and 9 are refused/don't know, not severity scores."""
    answers = [row.get(f"DPQ{n:03d}") for n in range(10, 100, 10)]
    answers = [a for a in answers if pd.notna(a) and a <= 3]
    return sum(answers) if len(answers) == 9 else None


def build_ehr_export(wide: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "MRN": [str(i) for i in wide.index],
        "Patient Name": [f"NHANES {i}" for i in wide.index],
        "DOB": [f"{2018 - int(a)}-07-01" if pd.notna(a) else "" for a in wide["RIDAGEYR"]],
        "Sex": wide["RIAGENDR"].map({1: "M", 2: "F"}).fillna(""),
        "Visit Date": CYCLE_DATE,
        "Diagnoses": [diagnosis_text(r) for _, r in wide.iterrows()],
        "Weight": [f"{w:.1f} kg" if pd.notna(w) else "" for w in wide["BMXWT"]],
        "Glucose": [f"{g:.0f} mg/dL" if pd.notna(g) else "" for g in wide["LBXGLU"]],
        "BP": [mean_bp(r) for _, r in wide.iterrows()],
    })


def build_survey(wide: pd.DataFrame) -> pd.DataFrame:
    smoke = []
    for _, r in wide.iterrows():
        if r.get("SMQ020") == 2:
            smoke.append("no")
        elif r.get("SMQ040") in (1, 2):
            smoke.append("yes")
        elif r.get("SMQ040") == 3:
            smoke.append("used to")
        else:
            smoke.append("")
    return pd.DataFrame({
        "full_name": [f"NHANES {i}" for i in wide.index],
        "birth_date": [f"{2018 - int(a)}-07-01" if pd.notna(a) else "" for a in wide["RIDAGEYR"]],
        "q1_general_health": wide["HUQ010"].map(HEALTH_WORDS).fillna(""),
        "q2_do_you_smoke": smoke,
        "q3_days_active_per_week": "",
    })


def build_gold(wide: pd.DataFrame) -> pd.DataFrame:
    """Who has each condition BY MEASUREMENT, which is a different source from the
    questionnaire the pipeline reads. Thresholds are the standard clinical cut-offs."""
    sbp_dbp = [mean_bp(r) for _, r in wide.iterrows()]
    sbp = [int(v.split("/")[0]) if v else None for v in sbp_dbp]
    dbp = [int(v.split("/")[1]) if v else None for v in sbp_dbp]
    return pd.DataFrame({
        "MRN": [str(i) for i in wide.index],
        "hba1c": wide["LBXGH"].values,
        "glucose_mg_dl": wide["LBXGLU"].values,
        "sbp": sbp,
        "dbp": dbp,
        "phq9": [phq9(r) for _, r in wide.iterrows()],
    })


def main(xpt_dir="data/external/nhanes", raw_dir="data/raw_nhanes",
         limit: int | None = None) -> tuple[Path, pd.DataFrame]:
    xpt_dir, raw_dir = Path(xpt_dir), Path(raw_dir)
    if not (xpt_dir / "DEMO_J.xpt").exists():
        raise SystemExit(f"{xpt_dir} not found - see 'Free health data' in README.md")
    raw_dir.mkdir(parents=True, exist_ok=True)

    wide = load_all(xpt_dir, limit)
    build_ehr_export(wide).to_csv(raw_dir / "ehr_export.csv", index=False)
    build_survey(wide).to_csv(raw_dir / "survey_responses.csv", index=False)

    # NHANES 2017-18 has no notes and no wearable. Empty files keep the pipeline honest.
    pd.DataFrame(columns=["note_id", "mrn", "note_date", "note_text"]).to_csv(
        raw_dir / "clinical_notes.csv", index=False)
    pd.DataFrame(columns=["device_id", "patient_mrn", "consent"]).to_csv(
        raw_dir / "device_links.csv", index=False)
    (raw_dir / "wearable_daily.json").write_text("[]", encoding="utf-8")

    print(f"NHANES -> {raw_dir}/  {len(wide)} people")
    return raw_dir, build_gold(wide)


# ---------------------------------------------------------------------------
# KEY POINTS
# - Zero is not zero in these files: the XPT reader returns 5.397605346934028e-79 for a
#   stored 0, an artifact of the old IBM floating-point format NHANES still ships. Every
#   number is snapped to 0 below that, because otherwise a PHQ-9 of 0 looks like 4.9e-78
#   and an unreadable diastolic of 0 passes a "> 0" test.
# - NHANES is the first input where the condition answers and the measurements come from
#   DIFFERENT sources for the same person: the questionnaire goes into the Diagnoses field
#   the pipeline reads, the labs and blood pressures become the answer key in run_nhanes.py.
#   Nothing is circular, which is what the fake data cannot offer.
# - No names are invented. NHANES ships no name and no date of birth, so the linking key is
#   the public sequence number written as "NHANES 93703", and the date of birth is derived
#   from the reported age at 1 July. Both are stated here because an age-derived birth date
#   is a real epidemiological compromise, not a fact about a person.
# - "borderline diabetes" (DIQ010 = 3, 184 people) is written out deliberately: it is a
#   LOOKALIKE, so these people must NOT land in the diabetes cohort. Real data, real trap.
# - A diastolic reading of 0 means the sound was unreadable. Averaging it in would invent
#   hypotension, so those readings are dropped and the rest of the readings are averaged,
#   which is how NHANES blood pressure is normally summarised.
# - PHQ-9 is scored only when all nine items are answered; 7 and 9 are "refused" and
#   "don't know" codes, and adding them as severity would score a non-answer as misery.
# - No notes and no wearable in this cycle: those files are written empty rather than faked.
#   The 2011-2014 cycles do have wearable accelerometer data, which is the next step.
# ---------------------------------------------------------------------------
