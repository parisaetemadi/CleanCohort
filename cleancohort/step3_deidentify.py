"""Step 3 - De-identify: remove who the patient is, keep what we need to study."""

import hashlib
import re
from datetime import date

import pandas as pd

STEP = "3_deidentify"
INDEX_DATE = date(2026, 1, 1)

PHONE = re.compile(r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
FULL_DATE = re.compile(r"\b(\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}-[A-Za-z]{3}-\d{4})\b")
MRN_LIKE = re.compile(r"\bMRN[-\s]?\d+\b", re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
STREET = re.compile(r"\b\d{1,5}\s+([A-Z][a-z]+\s){1,3}"
                    r"(Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Boulevard|Blvd|Lane|Ln|Court|Ct|Way|Place|Pl)\b")
# HIPAA treats any age above 89 as identifying, because so few people are that old.
AGE_90_PLUS = re.compile(r"\b(9\d|1\d\d)[\s-]*(?:year|yr)s?[\s-]*old\b", re.IGNORECASE)
PROVIDER = re.compile(r"\b(?:Dr|Doctor|Mr|Mrs|Ms|Miss|Prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")
# "her daughter Siobhan" is PHI about someone who never consented to anything.
RELATIVE = re.compile(r"\b(?:daughter|son|wife|husband|mother|father|sister|brother|"
                      r"partner|spouse|niece|nephew|grandson|granddaughter|caregiver|"
                      r"guardian|neighbor|neighbour)\s+(?:named\s+)?[A-Z][a-z]+")
FACILITY = re.compile(r"\b([A-Z][a-z]+\s){1,3}(Hospital|Medical Center|Medical Centre|Clinic|Health System|Nursing Home)\b")

# First names that are also ordinary clinical words, with how often each appears in 4,966
# MTSamples notes. Scrubbing the bare word would delete the note's own meaning: a patient
# called May must not take 1,212 uses of "may be" with her. The full name is still removed.
COMMON_WORD_NAMES = {
    "will": 4064, "may": 1212, "white": 1106, "ray": 851, "long": 713, "short": 406,
    "field": 363, "major": 232, "stone": 221, "cross": 197, "young": 155, "june": 131,
    "minor": 122, "august": 114, "brown": 72, "gray": 59, "green": 59, "mark": 50,
    "don": 33, "nick": 33, "frank": 32, "summer": 27, "miles": 20, "art": 0, "dawn": 0,
    "hope": 0, "faith": 0, "grace": 0, "bill": 0, "rose": 0, "reed": 0, "park": 0,
    "king": 0, "penny": 0, "chase": 0, "drew": 0, "mason": 0, "winter": 0, "van": 0,
}


def make_study_id(mrn, secret_salt: str) -> str:
    digest = hashlib.sha256(f"{secret_salt}:{mrn}".encode()).hexdigest()
    return "P" + digest[:8].upper()


def age_on(dob, on_date=INDEX_DATE):
    if dob is None or pd.isna(dob):
        return None
    return on_date.year - dob.year - ((on_date.month, on_date.day) < (dob.month, dob.day))


def scrub_note(text: str, patient_name: str):
    count = 0
    # Patterns run BEFORE names: scrubbing the name first turns an address like
    # priya.okonkwo@example.com into [NAME].[NAME]@example.com, and the domain survives.
    for pattern, tag in [(EMAIL, "[EMAIL]"), (PHONE, "[PHONE]"), (FULL_DATE, "[DATE]"),
                         (MRN_LIKE, "[ID]"), (STREET, "[ADDRESS]"), (AGE_90_PLUS, "[AGE 90+]"),
                         (PROVIDER, "[NAME]"), (RELATIVE, "[RELATIVE]"),
                         (FACILITY, "[PLACE]")]:
        text, n = pattern.subn(tag, text)
        count += n
    if patient_name:
        pieces = [p for p in patient_name.split()
                  if len(p) > 2 and p.lower() not in COMMON_WORD_NAMES]
        for piece in [patient_name] + pieces:
            text, n = re.subn(rf"\b{re.escape(piece)}\b", "[NAME]", text, flags=re.IGNORECASE)
            count += n
    text = re.sub(r"\[NAME\](\s*\[NAME\])+", "[NAME]", text)
    return text, count


def deidentify_all(linked: dict, audit, secret_salt: str = "change-me-and-keep-secret") -> dict:
    index = linked["index"].copy()
    index["study_id"] = index["mrn"].map(lambda m: make_study_id(m, secret_salt))
    crosswalk = index[["mrn", "study_id"]]
    to_id = dict(zip(index["mrn"], index["study_id"]))
    names = dict(zip(index["mrn"], index["name"]))

    person = pd.DataFrame({
        "study_id": index["study_id"],
        "sex": index["sex"],
        "age_at_index": index["dob"].map(age_on),
    })

    ehr = linked["ehr"].copy()
    ehr["study_id"] = ehr["mrn"].map(to_id)
    ehr = ehr.drop(columns=["mrn", "name", "dob"])

    notes = linked["notes"].copy()
    scrubbed = []
    for _, n in notes.iterrows():
        text, c = scrub_note(n["note_text"], names.get(n["mrn"]))
        scrubbed.append(text)
        if c:
            audit.log(STEP, "notes", n["note_id"], "note_text", f"{c} identifiers", "[removed]",
                      "scrubbed names/phones/dates/IDs from note")
    notes["note_text"] = scrubbed
    notes["study_id"] = notes["mrn"].map(to_id)
    notes = notes.drop(columns=["mrn"])

    wear = linked["wearable_daily"].copy()
    wear["study_id"] = wear["mrn"].map(to_id)
    wear = wear.drop(columns=["mrn", "device_id"])

    survey = linked["survey"].copy()
    survey["study_id"] = survey["mrn"].map(to_id)
    survey = survey.drop(columns=["mrn", "name", "dob"])

    audit.log(STEP, "all", "-", "mrn/name/dob", "identifiers", "study_id + age",
              f"replaced identifiers for {len(index)} patients")
    return {"person": person, "ehr": ehr, "notes": notes, "wearable_daily": wear,
            "survey": survey, "crosswalk": crosswalk}


# ---------------------------------------------------------------------------
# KEY POINTS
# - Researchers should almost never see names, MRNs, phone numbers or exact birth dates.
# - Each MRN becomes a STUDY ID (e.g. P3F9A21C0) made with a one-way hash + a secret
#   "salt". Same MRN + same salt -> same ID every time, but you can't reverse it.
# - The crosswalk (MRN <-> study ID) is saved separately in data/secure/. Only the data
#   custodian keeps it.
# - Birth date -> age at a fixed index date (2026-01-01).
# - Notes are scrubbed: names -> [NAME], phones -> [PHONE], full dates -> [DATE],
#   MRNs -> [ID], emails, street addresses, facilities and any age above 89. Years like
#   "quit 2015" are kept (useful, low risk).
# - Four of those were added after eval_deid.py measured the scrubber instead of trusting
#   it: addresses and ages over 89 were never removed at all, and other people's names
#   (doctors, relatives) and hospital names were removed only when they happened to share
#   the patient's surname - recall 0.2.
# - A name piece is only scrubbed on its own if it is not an ordinary clinical word. The
#   first version removed every "may", "will" and "white" when the patient was called that,
#   which destroyed 1,212 uses of "may" in 4,966 real notes while protecting nobody. The
#   full name is always removed, so "May Thistlewood" still goes.
# - A relative is named in a note more often than a patient is, so RELATIVE catches
#   "her daughter Siobhan" - recall on that was 0.2 before, because it only came out when
#   the relative happened to share the patient's surname.
# - Initials are deliberately NOT scrubbed, and that is a leak we accept with our eyes
#   open. "P.O." is "by mouth" and appears in 1,255 of 4,966 real notes, "B.I.D." is
#   "twice a day" in 620, and the two-capitals-with-dots shape appears 1,402 times. A
#   patient written as "P.O." would be removed at the cost of shredding the medication
#   instructions in a quarter of the corpus, so eval_deid.py reports this at recall 0.0
#   rather than pretending otherwise.
# - This happens BEFORE any AI reads the notes, so private info never leaves the hospital.
# - This is a teaching version. Real tools use stronger, tested de-identification
#   (e.g. Philter, Presidio) and expert review.
# ---------------------------------------------------------------------------
