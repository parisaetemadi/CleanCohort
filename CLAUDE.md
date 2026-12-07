# CLAUDE.md: context for Claude Code

## About the user
- Parisa: BSc Neuroscience, applying to MSc Epidemiology / MPH. Knows some Python and R.
- **Goal: learn while building.** Explain what you change and why, in simple words.
- Keep answers brief and concise. Use tables and visuals (diagrams) when explaining.
- Don't ask permission before web searches; just search.

## Code style rules
- **Never comment line by line, or chunk by chunk.** Do not narrate the code as you write
  it. A comment inside the code earns its place only where the code cannot say the thing
  itself: a non-obvious reason, a trap, a decision someone would otherwise undo.
- **Instead, every file ends with a `KEY POINTS` bullet list** describing what the code in
  that file does and why (see any `cleancohort/step*.py` for the format). This is where the
  explaining goes. Update it whenever the file changes.
- This applies to every file, not just Python: scripts, tests and config too.
- Simple pandas, one small function per job, readable names. Avoid clever abstractions.
- Every change to data must go through `AuditLog` (`cleancohort/audit.py`).

## What this project is
CleanCohort is a
prototype of a startup idea inspired by the YC company Sutrix: turn messy health data (EHR, doctor
notes, wearables, surveys) into de-identified, study-ready datasets with an audit trail.

Why not just an LLM: privacy (no PHI to chatbots), scale, consistency, audit trail, linking,
and validation. The LLM is one part (note reading), wrapped in guardrails.

## How it works
`run_demo.py` → `cleancohort/pipeline.py` runs these steps:
0 fake data + answer key → 1 clean → 2 link → 3 de-identify → 4 read notes → 5 map codes →
6 one-row-per-patient dataset → 7 HTML quality report → 8 validate (sensitivity/PPV).

Order matters: link before de-identifying (needs names/DOB), and de-identify before reading notes
(no AI sees identifiers). `data/secure/` holds identifiable files (crosswalk, audit log, report).

## Commands
- `python run_demo.py` (rules) / `python run_demo.py --use-llm` (needs `anthropic` + `ANTHROPIC_API_KEY`)
- `python eval_openi.py` (sensitivity + PPV against a human answer key)
- `python run_nhanes.py` (9,254 real people; labs judge the coded cohort)
- `python eval_deid.py` (PHI injected into real notes; is the scrubber leaking)
- `python eval_linkage.py` (real people, real Census surnames, known duplicate records)
- `python -m pytest -q` (8 tests, all passing)

## Status
- Works end to end on 40 fake patients. EHR + notes sensitivity is 1.0 for all 5 conditions;
  false positives are 0. Treat that as a ceiling, not a score: step0 writes the notes from
  the same synonym list vocab.py searches, so the rules cannot miss.
- Also runs on real-shaped data: `run_synthea.py` (300 Synthea patients, real SNOMED/LOINC)
  and 4,966 real clinical notes from MTSamples, where the mean recall floor is 0.95.
- NHANES (9,254 real people) is the first run where the answer key is a LAB, not a label:
  codes alone find 69% of measured diabetes, 63% of measured hypertension and 0% of the 459
  PHQ-9-positive people. It found two bugs: weights under 25 kg (children) were deleted as
  impossible, and a stored 0 in an .xpt file reads as 5.4e-79.
- Open-i (3,955 hand-MeSH-indexed radiology reports) is the first HUMAN answer key in the
  project: COPD sensitivity 0.93, PPV 0.99, zero false positives on 1,363 normal reports.
  It found two bugs MTSamples could not - a missing synonym and hedges read as facts.
- Record linkage is now measured too (`eval_linkage.py`): 2,000 real NHANES people given
  real Census surnames, then re-written the way a second hospital system would. Initials
  scored 0.05, short forms 0.53, married surnames 0.11, and a birth date one year out made
  49 links of which EVERY ONE was the wrong person. Now 0.78-0.98 with 0 wrong links
  except 20 same-surname namesakes born a year apart, which need a field this data lacks.
- De-identification is now measured, not assumed (`eval_deid.py`): 9 kinds of identifier
  injected into 4,966 real notes. Address and age-over-89 recall were 0.0 and other
  people's names 0.2; all nine are 1.0 now, with 0 clinical words lost. A floor, not a
  certificate - real PHI has nicknames, initials and misspellings.
- The LLM note reader has been tested only with a fake LLM; it still needs a real API run.
  `--hybrid` calls it only for notes the rules cannot read, so the bill stays near zero.

## Free data on disk (gitignored, see README for the download commands)
- `data/external/mtsamples/` - 4,966 real clinical notes, CC0. The only open free text found.
- `data/external/icd10cm/` - official FY2027 ICD-10-CM, 74,879 codes. Source of LOOKALIKES.
- `data/external/synthea/` - ~1k synthetic patients with real code systems.
- `data/external/mimic4demo/` - 100 real patients, structured only, no notes.
- `data/external/names/` - 162,253 US surnames with real frequencies (2010 Census, public
  domain). Gives record linkage the collision rate America actually has.
- `data/external/nhanes/` - NHANES 2017-2018 questionnaire, labs, BP, smoking. Public
  domain, no sign-up. Its labs are an answer key the pipeline never sees.
- `data/external/openi/` - 3,955 real radiology reports, each indexed by hand with MeSH.
  LABELLED, CC BY-NC-ND: score against it, never vendor it or ship anything derived.
- `data/external/negex/` - 2,376 hand-labelled affirmed/negated assertions on 116 real
  discharge summaries. The only LABELLED data in the project. Not vendored into the repo:
  the source has no stated licence and says research use only, so our trigger lists in
  step4 are written ourselves and merely scored against it.
- `data/external/bioscope/` - negation + scope annotations, but the clinical half ships
  anonymised to `*` and needs the 2007 CMC corpus to reconstruct. Abstracts only, so far.
- `data/external/bc5cdr/`, `data/external/ncbi_disease/` - 12,850 disease mentions
  annotated by hand. Used to check the vocabulary against wording we did not choose.
- `data/external/casi/` - 440 clinical abbreviations and their senses, from 604,944 real
  dictated notes. Tells us which abbreviations are ambiguous before we adopt one.

## Searched for and NOT usable (don't re-search these)
- MIMIC-IV-Note, n2c2/i2b2, MIMIC-III-Ext-Notes: credentialing or a data use agreement.
- All of Us: public tier is aggregates only; participant data needs an institutional DUA.
- Open PHI-annotated de-identification corpora: none found. i2b2 2014 is still the only
  real benchmark and it is gated; the open options are tools (Philter, PyDeID), not data.
- SNOMED CT, OHDSI Athena: licence or registration. ICD-10-CM is the open substitute.
- BioScope clinical half: anonymised to `*`, needs the 2007 CMC corpus.
- CMS DE-SynPUF: free but ~60 GB over 159 files, and claims rather than notes. Worth it
  only for a scale test of steps 1/5/6, not for note reading.

## Scores worth keeping straight
- Fake data (`run_demo.py`): sensitivity 1.0 - a ceiling, not a score. Circular by design.
- Real notes (`eval_real_notes.py`): mean recall floor 0.95 over 4,966 MTSamples notes,
  and 138 miscodings stopped by the lookalike guard.
- Negation (`train_negation.py`): accuracy 0.985 on held-out labelled reports, which beat
  both NegEx's own 271 triggers and a trained classifier.
- Annotated corpora (`eval_real_notes.py`, third section): 86% of hand-annotated disease
  mentions map; all 19 that don't are deliberate refusals, not gaps.
- Human answer key (`eval_openi.py`): COPD sensitivity 0.93 and PPV 0.99 on 3,955
  hand-indexed reports. The only PPV in the project that is not self-graded.
- De-identification (`eval_deid.py`): recall 1.0 on all 9 identifier kinds over 4,966 real
  notes, 0 clinical words lost, and 1.0 on messy forms too (short names, misspellings,
  relatives). Initials stay 0.0 deliberately: "P.O." is "by mouth" in 1,255 of those notes.
- Record linkage (`eval_linkage.py`): 0.78-0.98 recall with precision 1.00 on every
  rewriting except a year-wrong birth date (0.99). Real names, real surname collisions.
- Real labs (`run_nhanes.py`): diagnosis codes catch 0.69 of measured diabetes, 0.63 of
  measured hypertension, 0.00 of PHQ-9 depression. Adult prevalence matches published
  NHANES (13.4% / 32.3% / 15.5%), which is the check that the loader reads the files right.

## Next steps (ideas, in rough order)
1. Do the exercises in README.md together (learning).
2. Run the LLM note reader for real and compare it with the rules (agreement table).
   MTSamples is the right test set: real text, and the rules already have a score on it.
3. ~~Synthea~~ done. Next real data is MIMIC-IV-Note, which needs PhysioNet credentialing
   plus the CITI course - worth starting early, the approval takes weeks. MIPA (CC-BY)
   ships expert phenotype labels for 1,388 of those notes, so credentialing now buys a
   second human answer key, not just more text.
4. ~~NHANES~~ done (`run_nhanes.py`). Still missing: the wearable arm. NHANES 2011-2014
   has real accelerometer data (PhysioNet, open access), which would need the 2011-2014
   cycle loaded instead of 2017-2018, and it is minute-level, so expect GBs.
5. LOINC + RxNorm (free, one registration): step 5 maps diagnoses only, so labs and
   medications cannot be coded yet.
6. Output to the standard OMOP CDM format.
7. Stronger de-identification: `eval_deid.py` now scores it, so compare against Presidio
   or Philter on the same injected notes. ~~Fuzzy name linking~~ now measured too
   (`eval_linkage.py`). Still self-graded: the wearable arm, and duplicate ROW detection
   (NHANES is one row per person, so the dedupe path never fires on it).
8. A simple web demo for pitching (upload CSV → see report).

## Working agreements

Standing instructions from the owner. Read this first; don't re-confirm them in chat.

## Git
- **Commit straight to `main` and push.** No branches, no pull requests, no merges — the owner is the only committer here.
- **Never watch a PR.** Don't call `subscribe_pr_activity`; every wake event replays the whole conversation.
- **One commit per session**, not per fix. Batch related work.
- Risky change you want a record of? Say so in one line and ask — don't open a PR unprompted.

## Test before you commit
- **Run the thing yourself**, read the real output, fix what's broken. Find the bug before the owner does.
- Never report "it works" without having run it.
- For anything with judgement in it (search, scoring, matching), use a harness measuring real results against what a right answer looks like — not one hand-picked case.

## Saving tokens
- Bullets, not prose. Tables over paragraphs. No preamble, no recap, no "I'm about to…".
- Read only the files the task names. Don't survey the repo.
- `grep` and `sed -n` ranges over whole-file reads; targeted edits over rewrites.
- Batch independent tool calls into one turn.
- Don't re-read a file you just edited; don't re-verify what a tool already confirmed.
- **Don't ask permission** for deploys, settings, schema changes, or deleting what's been replaced. Decide, do it, report in one line. Ask only about decisions only the owner can make.

## Comments in code
- **No comment per chunk of code.** Don't narrate the code as you write it — it costs tokens and goes stale.
- Instead: **one short bullet list at the top of each file or section** saying what it does and why. Update it when the code changes.
- Inline comments only where the code can't say it itself: a non-obvious reason, a trap, a decision someone would otherwise undo.
- Delete dead code; never comment it out.

## This repo
- `python -m pytest -q` before pushing. Also `python run_demo.py` if the pipeline changed.
- Comment style here is the `KEY POINTS` bullet list at the end of each file — that is where the explaining goes. See the Code style rules above.

## Tool output discipline
- Pipe noisy commands: `cmd 2>&1 | tail -5`. Never let a stack trace print twice.
- A command that fails the same way twice: stop and change approach, don't retry a third time.
- Don't `cat` a data file to inspect it — query one field (`python3 -c`, `jq -r`).
- One scratch script, re-run with an argument. Never `try2.js` … `try8.js`.

## What is cheap here and what is not
- `python -m pytest -q` is cheap and is the default check. The `eval_*.py` and `run_*.py`
  scripts are not: they load corpora and models. Run one eval, on one corpus, and only when
  the change touches that path.
- Never print notes or a whole frame. Print `df.shape`, three rows, or the metric alone —
  a note dump is both enormous and PHI-shaped.
- Judge a de-identification or linkage change by the harness's own numbers (precision,
  recall, counts), never by one note that looks right.

## Answering style

- **Max 2-3 sentences. Direct, on point, no fluff.** No preamble, no recap, no restating
  the question, no listing what you did not do. Cut every sentence that is not the answer.
- **Show it as a visual, not more text.** When something is worth showing, draw it: a small
  bar chart, a diagram. Never a wall of prose or a stack of tables.
- **A visual only when it helps** - a number that moved, a before/after, a comparison.
  Nothing to show: give the answer and stop.
