# Bilingual calibration of the LLM judge

The baseline asks for independent bilingual decisions on held-out items, compared with the LLM judge
by Cohen's kappa. The 100 calibration IDs were frozen before any model output
(`data/flores200/calibration_ids.jsonl`; policy in `calibration_manifest.jsonl`).

| File | What it is |
| --- | --- |
| `build_review_sheet.py` | builds the blind review sheet from the calibration IDs and the round-1 judge packets |
| `calibration_review_azj_tur.xlsx` | the sheet: Azerbaijani source and Turkish candidates A/B in round-1 order; no system names, reference, English pivot or judge answers |
| `kappa.py` | Cohen's kappa between each reviewer and judge round 1 (and between two reviewers), with coverage and a disagreement list |

## Steps

1. **Before** looking at any judge answer, each reviewer copies the sheet as
   `review_<NAME>.xlsx`, fills *Reviewer name* and *Date*, and chooses `A`, `B`, `tie` or `review`
   with a short reason for all 100 rows, alone. Team members are native Turkish speakers and read
   Azerbaijani; the sheet's instructions say what to compare.
2. The judge team records round-1 answers as JSONL `{"id", "round": 1, "choice", "reason"}`.
3. `python data/calibration/kappa.py --human data/calibration/review_<NAME>.xlsx --judge <round1 answers>`
   writes `results/p4/calibration/kappa.json`, `KAPPA.md` and `disagreements.jsonl`.
   With two reviewers, pass both sheets: human–human agreement is reported as well.
4. Read every disagreement before reporting the score (the announcement asks for this).

Policy, as frozen: decisions are compared in round-1 A/B space; `tie` is a category; an item where
either side says `review` is unresolved and excluded from the kappa denominator, with the coverage
reported. Agreement between two AI judges is reported separately and is not a human calibration.
