"""Step 2 - Link: figure out which records belong to the same person."""

from difflib import SequenceMatcher

import pandas as pd

STEP = "2_link"
NAME_SIMILARITY_CUTOFF = 0.85

# Short forms people actually write on forms. Measured on 2,000 real NHANES people given
# real Census surnames (eval_linkage.py): without this, "Bob Smith" found "Robert Smith"
# only 53% of the time.
NICKNAMES = {
    "jim": "james", "jimmy": "james", "bob": "robert", "bobby": "robert", "rob": "robert",
    "bill": "william", "billy": "william", "will": "william", "rick": "richard",
    "dick": "richard", "rich": "richard", "joe": "joseph", "tom": "thomas",
    "tommy": "thomas", "chuck": "charles", "charlie": "charles", "mike": "michael",
    "pat": "patricia", "patty": "patricia", "beth": "elizabeth", "liz": "elizabeth",
    "betty": "elizabeth", "jen": "jennifer", "jenny": "jennifer", "sue": "susan",
    "susie": "susan", "barb": "barbara", "jess": "jessica", "kate": "katherine",
    "kathy": "katherine", "cathy": "catherine", "dave": "david", "steve": "stephen",
    "peggy": "margaret", "meg": "margaret", "greg": "gregory", "ed": "edward",
    "tony": "anthony", "nick": "nicholas", "chris": "christopher", "matt": "matthew",
    "dan": "daniel", "danny": "daniel", "ben": "benjamin", "sam": "samuel",
    "andy": "andrew", "drew": "andrew",
}


def build_patient_index(ehr: pd.DataFrame) -> pd.DataFrame:
    def most_common(values):
        values = values.dropna()
        return values.mode().iloc[0] if len(values) else None

    return (ehr.groupby("mrn")
               .agg(name=("name", most_common), dob=("dob", most_common), sex=("sex", most_common))
               .reset_index())


def name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def name_parts(name: str) -> tuple[str, str]:
    """(first, last), after undoing the ways a second system rewrites a name."""
    name = str(name or "").strip()
    if "," in name:
        last, _, first = name.partition(",")
        name = f"{first.strip()} {last.strip()}"
    words = [w.strip(".").lower() for w in name.split() if w.strip(".")]
    if not words:
        return "", ""
    # Only the ends matter, so middle names and initials fall away on their own. A
    # hyphenated surname keeps the part that was there before the marriage. A single word
    # is a surname: "Smith" must not be read as someone whose first name is Smith.
    if len(words) == 1:
        return "", words[0].split("-")[0]
    first, last = words[0], words[-1].split("-")[0]
    return NICKNAMES.get(first, first), last


def one_edit_apart(a: str, b: str) -> bool:
    """True when one insertion, deletion or substitution turns a into b. A ratio cannot do
    this job for short surnames: "Le" to "Lee" is one typo but scores only 0.80, below the
    cutoff, so the match was being thrown away."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def surname_agreement(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if min(len(a), len(b)) <= 5 and one_edit_apart(a, b):
        return 0.9
    return name_similarity(a, b)


def names_agree(a: str, b: str) -> float:
    """How much two names agree, 0 to 1. Surnames must match; a first name may be an
    initial or a short form, because on a form it usually is."""
    (fa, la), (fb, lb) = name_parts(a), name_parts(b)
    if not la or not lb:
        return 0.0
    surname = surname_agreement(la, lb)
    if surname < NAME_SIMILARITY_CUTOFF:
        return 0.0
    if fa == fb or not fa or not fb:
        return surname
    if fa[0] == fb[0] and min(len(fa), len(fb)) == 1:
        return surname * 0.95
    return surname * name_similarity(fa, fb)


def nearby_dobs(dob: str) -> set[str]:
    """A birth date a year out, or with day and month swapped, is the same person often
    enough to be worth a look - but only ever as a candidate, never as proof."""
    out = {dob}
    try:
        year, month, day = str(dob).split("-")
        out |= {f"{int(year) + off:04d}-{month}-{day}" for off in (-1, 1)}
        if int(day) <= 12:
            out.add(f"{year}-{int(day):02d}-{int(month):02d}")
    except (ValueError, AttributeError):
        pass
    return out


def link_surveys(survey: pd.DataFrame, index: pd.DataFrame, audit) -> pd.DataFrame:
    survey = survey.copy()
    survey["mrn"] = None
    survey["link_method"] = "unlinked"
    for i, s in survey.iterrows():
        exact = index[(index["name"] == s["name"]) & (index["dob"] == s["dob"])]
        if len(exact) == 1:
            survey.at[i, "mrn"] = exact.iloc[0]["mrn"]
            survey.at[i, "link_method"] = "exact name + DOB"
            continue
        candidates = index[index["dob"].isin(nearby_dobs(s["dob"]))].copy()
        if len(candidates) and s["name"]:
            candidates["score"] = candidates["name"].map(lambda n: names_agree(n, s["name"]))
            # The same birth date beats a nearby one, so a real match is never outranked
            # by a namesake born a year earlier.
            candidates["score"] *= candidates["dob"].eq(s["dob"]).map({True: 1.0, False: 0.9})
            ranked = candidates.sort_values("score", ascending=False)
            best = ranked.iloc[0]
            runner_up = ranked.iloc[1]["score"] if len(ranked) > 1 else 0.0
            if best["score"] >= NAME_SIMILARITY_CUTOFF and best["score"] - runner_up >= 0.05:
                survey.at[i, "mrn"] = best["mrn"]
                survey.at[i, "link_method"] = f"fuzzy name ({best['score']:.2f}) + DOB"
                audit.log(STEP, "survey", s["survey_id"], "name", s["name"], best["name"],
                          f"fuzzy-linked by name similarity {best['score']:.2f} + same DOB (review)")
                continue
            if best["score"] >= NAME_SIMILARITY_CUTOFF:
                tied = int((ranked["score"] >= NAME_SIMILARITY_CUTOFF).sum())
                audit.log(STEP, "survey", s["survey_id"], "(whole record)", s["name"], None,
                          f"{tied} patients match equally well - left unlinked for review")
                continue
        audit.log(STEP, "survey", s["survey_id"], "(whole record)", s["name"], None,
                  "could not link to any patient - excluded")
    return survey


def link_wearables(daily: pd.DataFrame, links: pd.DataFrame, index: pd.DataFrame, audit) -> pd.DataFrame:
    linked = daily.merge(links, on="device_id", how="left")
    unlinked = linked["mrn"].isna() | ~linked["mrn"].isin(index["mrn"])
    for dev in linked.loc[unlinked, "device_id"].unique():
        audit.log(STEP, "wearable", dev, "device_id", dev, None, "no consent link to a patient - excluded")
    return linked[~unlinked].copy()


def check_notes(notes: pd.DataFrame, index: pd.DataFrame, audit) -> pd.DataFrame:
    ok = notes["mrn"].isin(index["mrn"])
    for nid in notes.loc[~ok, "note_id"]:
        audit.log(STEP, "notes", nid, "mrn", None, None, "MRN not found in EHR - excluded")
    return notes[ok].copy()


def link_all(clean: dict, audit) -> dict:
    index = build_patient_index(clean["ehr"])
    survey = link_surveys(clean["survey"], index, audit)
    return {
        "index": index,
        "ehr": clean["ehr"],
        "notes": check_notes(clean["notes"], index, audit),
        "wearable_daily": link_wearables(clean["wearable_daily"], clean["device_links"], index, audit),
        "survey": survey[survey["mrn"].notna()].copy(),
        "survey_unlinked": survey[survey["mrn"].isna()].copy(),
    }


# ---------------------------------------------------------------------------
# KEY POINTS
# - Each source identifies people differently:
#     EHR + notes -> MRN (medical record number)
#     Wearables   -> device ID, plus a consent file mapping device ID -> MRN
#     Surveys     -> no ID at all, only the name + birth date the patient typed
# - The "master patient index" = one row per person, built from the EHR.
# - Survey linking ("record linkage"):
#     1. exact name + birth date
#     2. a candidate whose birth date is the same or NEARBY, scored on surname and first
#        name separately, taken only if it is clearly ahead of the runner-up
#     3. two people matching equally well -> UNLINKED, with the count in the audit log
#     4. otherwise leave it UNLINKED and report it - never guess
# - Every rule above exists because eval_linkage.py measured the old one on 2,000 real
#   people with real Census surnames. Scoring the whole name as one string made 16
#   wrong-person links on clean data, found "Bob Smith" for "Robert Smith" 53% of the time,
#   "J. Smith" 5% and a married "Smith-Jones" 11%, and when the birth date was a year out
#   it made 49 links of which every one was the wrong person.
# - Requiring the surname to match first is what removed the wrong links: a ratio over the
#   whole name lets two different people with the same first name and birth date win.
# - A nearby birth date is only ever a CANDIDATE, and it is scored 10% below an exact one,
#   so a namesake born a year earlier can never outrank the real person.
# - Refusing to choose is a feature. A wrong link merges two patients and nothing
#   downstream can detect it; an unlinked record is visible and fixable.
# - NAME_SIMILARITY_CUTOFF = 0.85: higher = stricter (fewer wrong links, more missed links).
# - Epidemiology link: wrong links cause misclassification bias; missed links can cause
#   selection bias. That's why every fuzzy link is flagged for review.
# - Only consented wearable devices are linked.
# ---------------------------------------------------------------------------
