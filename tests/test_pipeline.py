import json

import pandas as pd

from cleancohort.audit import AuditLog
from cleancohort.pipeline import run_pipeline
from cleancohort.step0_make_fake_data import main as make_fake_data
from cleancohort.step1_clean import (parse_date, normalize_mrn, parse_weight_kg, parse_glucose_mmol,
                                    parse_smoking_answer, parse_health_word)
from cleancohort.step3_deidentify import scrub_note
from cleancohort.step4_read_notes import (extract_with_rules, extract_with_llm,
                                          mention_status, negation_trigger)
from cleancohort.step5_map_codes import map_term


def test_dates_in_many_formats_become_one():
    for text in ["1985-03-12", "03/12/1985", "12-Mar-1985", "1985.03.12"]:
        assert str(parse_date(text)) == "1985-03-12"


def test_ids_and_units():
    assert normalize_mrn(" mrn00012 ") == 12
    assert parse_weight_kg("180 lb")[0] == 81.6
    assert parse_glucose_mmol("110 mg/dL")[0] == 6.1


def test_survey_text():
    assert parse_smoking_answer("never smoked") == "never"
    assert parse_smoking_answer("used to") == "former"
    assert parse_smoking_answer("Yes, daily") == "current"
    assert parse_health_word("V. good") == 4


def test_note_status_affirmed_negated_family():
    mentions, smoking = extract_with_rules("PMH significant for HTN. Denies COPD. Mother has asthma. Ex-smoker.")
    status = {m["concept"]: m["status"] for m in mentions}
    assert status == {"hypertension": "affirmed", "copd": "negated", "asthma": "family"}
    assert smoking["status"] == "former"


def test_code_mapping_exact_fuzzy_unmapped():
    assert map_term("HTN") == ("hypertension", "exact")
    assert map_term("Hypertensn")[0] == "hypertension"
    assert map_term("low mood disorder") == (None, "unmapped")


def test_deidentification_removes_name_and_phone():
    text, n = scrub_note("Ava Smith is 57. Contact: (403) 555-1234. Smith agrees.", "Ava Smith")
    assert "Ava" not in text and "Smith" not in text and "555" not in text
    assert n >= 3


def test_llm_guardrails_reject_made_up_evidence():
    note = "PMH significant for HTN. Never smoker."
    fake_answer = json.dumps({
        "conditions": [
            {"concept": "hypertension", "evidence": "HTN", "status": "affirmed"},
            {"concept": "type2_diabetes", "evidence": "diabetes", "status": "affirmed"},
            {"concept": "cancer", "evidence": "HTN", "status": "affirmed"},
        ],
        "smoking": {"status": "never", "evidence": "Never smoker"},
    })
    audit = AuditLog()
    mentions, smoking = extract_with_llm(note, lambda prompt: fake_answer, audit, "N1")
    assert [m["concept"] for m in mentions] == ["hypertension"]
    assert smoking["status"] == "never"
    assert audit.count("failed guardrail") == 2


def test_full_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_fake_data(n_patients=40)
    result = run_pipeline(verbose=False)
    data = result["dataset"]
    assert len(data) == 40
    assert data["study_id"].is_unique
    assert not {"name", "mrn", "dob"} & set(data.columns)
    notes = pd.read_csv(tmp_path / "data/output/notes_deidentified.csv")
    assert not notes["note_text"].str.contains(r"\(403\)").any()
    v = result["validation"]
    assert (v["conditions"]["FP"] == 0).all()
    with_notes = v["conditions"][v["conditions"]["method"] == "EHR + notes"]["sensitivity"].mean()
    ehr_only = v["conditions"][v["conditions"]["method"] == "EHR codes only"]["sensitivity"].mean()
    assert with_notes > ehr_only
    assert v["summary"]["wearable_link_rate"] == 1.0
    assert (tmp_path / "data/secure/quality_report.html").exists()


def test_pipeline_survives_llm_finding_no_smoking(tmp_path, monkeypatch):
    """A reader that finds no smoking status anywhere must not crash step 6."""
    monkeypatch.chdir(tmp_path)
    make_fake_data(n_patients=40)
    silent_llm = lambda prompt: '{"conditions": [], "smoking": null}'
    result = run_pipeline(method="llm", call_llm=silent_llm, verbose=False)
    data = result["dataset"]
    assert len(data) == 40
    assert data["smoking_conflict"].sum() == 0
    assert data["smoking_status"].notna().any()


def test_hybrid_only_pays_for_notes_rules_cannot_read(tmp_path, monkeypatch):
    """Hybrid must call the paid model only when the rules come up empty."""
    monkeypatch.chdir(tmp_path)
    make_fake_data(n_patients=40)
    calls = []
    def counting_llm(prompt):
        calls.append(prompt)
        return '{"conditions": [], "smoking": null}'

    hybrid = run_pipeline(method="hybrid", call_llm=counting_llm, verbose=False)
    rules = run_pipeline(method="rules", out_dir="data/o2", secure_dir="data/s2", verbose=False)

    notes = pd.read_csv(tmp_path / "data/output/notes_deidentified.csv")
    assert len(calls) < len(notes)
    escalations = int(hybrid["audit"]["rule"].str.contains("escalated", na=False).sum())
    assert escalations == len(calls)
    h = hybrid["validation"]["conditions"].query("method == 'EHR + notes'")["sensitivity"]
    r = rules["validation"]["conditions"].query("method == 'EHR + notes'")["sensitivity"]
    assert h.mean() >= r.mean()


def test_mapper_finds_condition_inside_real_diagnosis_text():
    """Real EHR text wraps the condition name; whole-string matching missed all of it."""
    assert map_term("Childhood asthma")[0] == "asthma"
    assert map_term("Pulmonary emphysema (disorder)")[0] == "copd"
    assert map_term("Major depression disorder")[0] == "depression"


def test_mapper_refuses_clinical_lookalikes():
    """Substring matching must not miscode a different disease that shares the word."""
    for term in ["Pulmonary hypertension", "Ocular hypertension", "Diabetes insipidus",
                 "Gestational diabetes", "Pre-diabetes", "Prediabetes",
                 "Family history of diabetes", "Chronic venous hypertension",
                 "Subcutaneous emphysema", "Drug-induced diabetes",
                 "Type 1 diabetes", "Type I diabetes"]:
        assert map_term(term)[0] is None, term


def test_diabetes_complications_count_as_cases():
    """A deliberate case-definition choice, not an accident.

    "Diabetic retinopathy" and "Diabetic renal disease" are complications OF diabetes, so
    a patient carrying one has the disease. Counting them widens the definition and is the
    reason "diabetic" is a synonym; the type 1 and gestational forms are still refused, so
    the widening does not pull in the other diabetes types."""
    for term in ["Diabetic renal disease (disorder)", "Diabetic retinopathy",
                 "Diabetic gastroparesis"]:
        assert map_term(term)[0] == "type2_diabetes", term
    assert map_term("Type 1 diabetic")[0] is None


def test_bare_diabetes_maps_but_typo_tier_cannot_bypass_the_guard():
    """"Type 1 diabetes" is one character from "type 2 diabetes", so the fuzzy tier will
    match it. The lookalike guard must apply to every tier, not just substring matching."""
    assert map_term("Diabetes")[0] == "type2_diabetes"
    assert map_term("Type 1 diabetes")[0] is None
    assert map_term("Hypertensn")[0] == "hypertension"


def _status(sentence, term):
    at = sentence.lower().find(term.lower())
    return mention_status(sentence, at, at + len(term))


def test_negation_respects_scope_and_pseudo_negations():
    """The three things seven hand-written words could not do."""
    # a conjunction ends the trigger's reach, so the second finding survives
    assert _status("Denies chest pain but has asthma.", "asthma") == "affirmed"
    # a pseudo-negation is not a negation
    assert _status("No change in his asthma since last visit.", "asthma") == "affirmed"
    # the trigger can follow the finding
    assert _status("Asthma was ruled out.", "Asthma") == "negated"
    # and the plain cases still work
    assert _status("Denies asthma.", "asthma") == "negated"
    assert _status("PMH significant for asthma.", "asthma") == "affirmed"


def test_hedged_findings_are_uncertain_not_affirmed():
    """Every case here came from a real Open-i report the human indexer refused to label."""
    assert _status("Hyperexpanded lungs, suggestive of emphysema.", "emphysema") == "uncertain"
    assert _status("Chronic interstitial pattern, may reflect COPD.", "COPD") == "uncertain"
    assert _status("Possible COPD but no acute disease.", "COPD") == "uncertain"
    # "consistent with" asserts in radiology - 31 confirmed reports say so
    assert _status("Flattened diaphragms consistent with emphysema.", "emphysema") == "affirmed"
    # negation still wins over hedging
    assert _status("No evidence of emphysema.", "emphysema") == "negated"


def test_uncertain_mentions_do_not_enter_the_dataset():
    """A hedge must not become a diagnosis: step 5 keeps affirmed mentions only."""
    mentions, _ = extract_with_rules("Findings suggestive of emphysema. Patient has HTN.")
    by_concept = {m["concept"]: m["status"] for m in mentions}
    assert by_concept["copd"] == "uncertain"
    assert by_concept["hypertension"] == "affirmed"


def test_negation_trigger_is_reported_for_the_audit_log():
    """A dropped mention has to be explainable, so the phrase itself comes back."""
    s = "The patient does not have asthma."
    assert negation_trigger(s, s.find("asthma"), s.find("asthma") + 6) == "does not"
    assert negation_trigger("He has asthma.", 7, 13) is None


def test_a_lookalike_inside_the_matched_term_does_not_block_it():
    """NIDDM is type 2 diabetes, and its full name contains the name of type 1's.

    "non-insulin-dependent diabetes mellitus" holds "insulin-dependent diabetes mellitus"
    as a substring while meaning the opposite, so a lookalike sitting inside the matched
    term has to be ignored or the guard refuses the very thing it should accept."""
    assert map_term("non-insulin-dependent diabetes mellitus")[0] == "type2_diabetes"
    assert map_term("NIDDM")[0] == "type2_diabetes"
    assert map_term("insulin-dependent diabetes mellitus")[0] is None
    found = {m["concept"] for m in extract_with_rules(
        "History of non-insulin-dependent diabetes mellitus.")[0]}
    assert found == {"type2_diabetes"}


def test_nhanes_phq9_ignores_refusals_and_counts_real_zeros():
    """NHANES codes 7 and 9 as refused/don't know, and a real 0 means "not at all"."""
    import pandas as pd

    from cleancohort.load_nhanes import phq9

    all_zero = pd.Series({f"DPQ{n:03d}": 0.0 for n in range(10, 100, 10)})
    assert phq9(all_zero) == 0

    moderate = pd.Series({f"DPQ{n:03d}": 2.0 for n in range(10, 100, 10)})
    assert phq9(moderate) == 18

    refused = moderate.copy()
    refused["DPQ050"] = 9.0
    assert phq9(refused) is None


def test_nhanes_blood_pressure_drops_unreadable_zeros():
    """A diastolic of 0 is an unreadable sound. Averaging it in would invent hypotension."""
    import pandas as pd

    from cleancohort.load_nhanes import mean_bp

    assert mean_bp(pd.Series({"BPXSY1": 120.0, "BPXDI1": 80.0,
                              "BPXSY2": 130.0, "BPXDI2": 0.0})) == "125/80"
    assert mean_bp(pd.Series({"BPXSY1": 120.0, "BPXDI1": 0.0})) == ""


def test_nhanes_borderline_diabetes_is_written_out_not_hidden():
    """It must reach the pipeline as text, so the lookalike guard is what refuses it."""
    import pandas as pd

    from cleancohort.load_nhanes import diagnosis_text

    assert diagnosis_text(pd.Series({"DIQ010": 3.0})) == "borderline diabetes"
    assert diagnosis_text(pd.Series({"DIQ010": 1.0, "BPQ020": 1.0})) == "diabetes; hypertension"
    assert diagnosis_text(pd.Series({"DIQ010": 9.0})) == ""
    assert map_term("borderline diabetes")[0] is None


def test_scrubber_removes_every_kind_of_identifier():
    """Each line here was a leak eval_deid.py found on 4,966 real notes."""
    note = ("Seen with Dr. Lindqvist at Abara Memorial Hospital. Lives at 42 Pinecrest "
            "Avenue. Reach at priya.okonkwo@example.com or (403) 555-1234. She is 94 "
            "years old. MRN 884412, seen 3/14/2021.")
    out, _ = scrub_note(note, "Priya Okonkwo")
    for leaked in ["Lindqvist", "Memorial Hospital", "Pinecrest", "@example.com",
                   "555-1234", "94 years old", "884412", "3/14/2021"]:
        assert leaked not in out, leaked


def test_scrubber_keeps_clinical_words_that_are_also_names():
    """A patient called May must not take "may be" with her - 1,212 uses in real notes."""
    out, _ = scrub_note("May Thistlewood reports pain that may be worse at night.",
                        "May Thistlewood")
    assert "May Thistlewood" not in out
    assert "may be worse at night" in out


def test_linking_handles_the_ways_a_name_gets_rewritten():
    """Each form here was measured on 2,000 real people in eval_linkage.py."""
    from cleancohort.step2_link import names_agree

    for written_as in ["Robert Smith", "Bob Smith", "R. Smith", "Robert J. Smith",
                       "Smith, Robert", "Robert Smith-Jones", "Robert Smit"]:
        assert names_agree("Robert Smith", written_as) >= 0.85, written_as
    # A different person with the same first name must NOT agree.
    assert names_agree("Robert Smith", "Robert Johnson") == 0.0


def test_linking_refuses_to_choose_between_two_equal_matches():
    """A wrong link merges two patients and nothing downstream can detect it."""
    from cleancohort.audit import AuditLog
    from cleancohort.step2_link import link_surveys

    index = pd.DataFrame([{"mrn": "1", "name": "John Smith", "dob": "1970-07-01", "sex": "M"},
                          {"mrn": "2", "name": "John Smith", "dob": "1970-07-01", "sex": "M"}])
    survey = pd.DataFrame([{"survey_id": "s1", "name": "Jon Smith", "dob": "1970-07-01"}])
    audit = AuditLog()
    assert link_surveys(survey, index, audit).iloc[0]["mrn"] is None
    assert "match equally well" in audit.to_frame().iloc[-1]["rule"]


def test_relatives_named_in_a_note_are_scrubbed_too():
    """A relative never consented to anything - recall on this was 0.2."""
    out, _ = scrub_note("Lives with her daughter Siobhan.", "Priya Okonkwo")
    assert "Siobhan" not in out

