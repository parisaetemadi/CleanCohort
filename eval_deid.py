"""Score the note scrubber by putting identifiers we invented into notes we did not.

Run:  python eval_deid.py        (needs data/external/mtsamples/mtsamples.csv)

No open corpus marks up real PHI - i2b2 is the only one and it is gated. So the ground
truth is made instead of found: known fake identifiers go into 4,966 real clinical notes at
known places, and whatever the scrubber leaves behind is a miss, exactly counted.

Two numbers, because a scrubber can fail in both directions:
  RECALL        of the identifiers put in, how many came out. A miss is a leak.
  OVER-SCRUB    clinical words destroyed because they look like a name. A scrubber that
                removes "Rose" from "rose-colored rash" protects nobody and ruins the data.
"""

import random
import re
import sys
from pathlib import Path

import pandas as pd

from cleancohort.step3_deidentify import scrub_note

NOTES = Path("data/external/mtsamples/mtsamples.csv")

# Identifiers of each kind HIPAA asks to be removed. All invented.
FIRST = ["Marcus", "Priya", "Dolores", "Ahmed", "Siobhan"]
LAST = ["Okonkwo", "Vasquez", "Lindqvist", "Abara", "Thistlewood"]

# Names that are also ordinary clinical words. A scrubber must still remove the identifier
# without deleting the word everywhere else.
COLLIDING = ["Rose", "Mark", "Grace", "May", "Bill"]


def phi_items(rng) -> list[tuple[str, str]]:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return [
        ("patient_name", f"{first} {last}"),
        ("other_person", f"Dr. {rng.choice(LAST)}"),
        ("phone", f"({rng.randint(200, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"),
        ("date", f"{rng.randint(1, 12)}/{rng.randint(1, 28)}/{rng.randint(1950, 2024)}"),
        ("mrn", f"MRN {rng.randint(100000, 999999)}"),
        ("address", f"{rng.randint(10, 9999)} Pinecrest Avenue"),
        ("hospital", f"{rng.choice(LAST)} Memorial Hospital"),
        ("age_over_89", f"{rng.randint(90, 104)} years old"),
        ("email", f"{first.lower()}.{last.lower()}@example.com"),
    ]


def inject(text: str, items, rng) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for kind, value in items:
        at = rng.randrange(len(sentences) + 1)
        sentences.insert(at, f"Noted: {value}.")
    return " ".join(sentences)


def recall_table(notes, seed=7) -> pd.DataFrame:
    rng = random.Random(seed)
    found = {}
    total = {}
    for text in notes:
        items = phi_items(rng)
        patient_name = dict(items)["patient_name"]
        scrubbed, _ = scrub_note(inject(text, items, rng), patient_name)
        for kind, value in items:
            total[kind] = total.get(kind, 0) + 1
            found[kind] = found.get(kind, 0) + (value not in scrubbed)
    rows = [{"identifier": k, "injected": total[k], "removed": found[k],
             "recall": round(found[k] / total[k], 2)} for k in total]
    return pd.DataFrame(rows).sort_values("recall")


def overscrub_table(notes, seed=7) -> pd.DataFrame:
    """The patient is called Rose. How much of the note's own wording dies with her?"""
    rng = random.Random(seed)
    rows = []
    for word in COLLIDING:
        before = after = 0
        for text in notes:
            name = f"{word} {rng.choice(LAST)}"
            scrubbed, _ = scrub_note(text, name)
            rx = re.compile(rf"\b{word}\b", re.IGNORECASE)
            before += len(rx.findall(text))
            after += len(rx.findall(scrubbed))
        rows.append({"patient_first_name": word, "uses_in_real_notes": before,
                     "clinical_words_lost": before - after})
    return pd.DataFrame(rows).sort_values("clinical_words_lost", ascending=False)


MESSY = ["nickname", "misspelled_surname", "lowercase", "relative", "initials"]


def messy_items(name: str, rng) -> list[tuple[str, str]]:
    """The same patient, written the way a human actually writes them."""
    first, last = name.split(" ", 1)
    short = {"James": "Jim", "Robert": "Bob", "William": "Bill", "Priya": "Pri",
             "Marcus": "Marc", "Dolores": "Dot", "Ahmed": "Ali", "Siobhan": "Shiv"}
    i = rng.randrange(1, len(last))
    return [
        ("nickname", f"{short.get(first, first[:3])} {last}"),
        ("misspelled_surname", f"{first} {last[:i]}{last[i:i + 1].upper()}{last[i:]}"),
        ("lowercase", f"{first.lower()} {last.lower()}"),
        ("relative", f"her daughter {rng.choice(FIRST)}"),
        ("initials", f"{first[0]}.{last[0]}."),
    ]


def messy_table(notes, seed=7) -> pd.DataFrame:
    rng = random.Random(seed)
    found = {k: 0 for k in MESSY}
    for text in notes:
        first, last = rng.choice(FIRST), rng.choice(LAST)
        name = f"{first} {last}"
        items = messy_items(name, rng)
        scrubbed, _ = scrub_note(inject(text, items, rng), name)
        for kind, value in items:
            found[kind] += value not in scrubbed
    return pd.DataFrame([{"written as": k, "injected": len(notes), "removed": found[k],
                          "recall": round(found[k] / len(notes), 2)} for k in MESSY])


def main():
    if not NOTES.exists():
        sys.exit(f"{NOTES} not found - see 'Free health data' in README.md for the download")
    notes = pd.read_csv(NOTES)["transcription"].dropna().tolist()
    print(f"{len(notes):,} real notes, each given 9 invented identifiers\n")

    print("=== Recall: of the identifiers put in, how many were removed ===")
    print(recall_table(notes).to_string(index=False))

    print("\n=== The same patient, written the way humans write ===")
    print(messy_table(notes).to_string(index=False))

    print("\n=== Over-scrubbing: the patient's name is also a clinical word ===")
    print(overscrub_table(notes).to_string(index=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# KEY POINTS
# - Run: python eval_deid.py   (needs the MTSamples download)
# - The ground truth is manufactured on purpose. No open corpus marks up real PHI, so the
#   only honest alternative is to put identifiers we invented into text we did not write
#   and count what survives. The notes are real; the identifiers are ours; the positions
#   are known, so recall is exact rather than estimated.
# - What it caught the first time it ran: street addresses and ages over 89 were never
#   removed (recall 0.0), and other people's names and hospital names only when they shared
#   the patient's surname (0.2). Adding four patterns took all nine kinds to 1.0.
# - The second table is the half a recall score hides. A scrubber can reach 1.0 by deleting
#   everything, so it also measures the note's own wording: with the patient called May,
#   the old scrubber destroyed 1,212 uses of "may". Now 0, and the full name still goes.
# - The third table is that messiness, measured rather than admitted: the same patient
#   written as a short form, a misspelling, in lower case, and a relative named in passing.
#   "her daughter Siobhan" came out only 20% of the time until a pattern was added for it.
# - Short forms and misspellings pass for a reason worth knowing: the surname survives both,
#   and the surname is what the scrubber matches. A note that gives only a short FIRST name
#   would still leak, and nothing here tests that, because the record always has the name.
# - Initials stay at 0.0 on purpose. "P.O." is "by mouth" in 1,255 of these 4,966 notes and
#   "B.I.D." is "twice a day" in 620; the two-capitals shape appears 1,402 times. Scrubbing
#   it would shred the medication instructions of a quarter of the corpus to catch a form
#   of identifier that is rare in practice. The table reports the leak instead of hiding it.
# - This is not a certificate. Recall 1.0 means the scrubber removes identifiers SHAPED
#   like the ones we wrote. Treat it as a floor that can fall, not a pass.
# ---------------------------------------------------------------------------
