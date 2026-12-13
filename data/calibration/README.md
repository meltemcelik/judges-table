# Bilingual calibration of the LLM judge

The baseline asks for independent bilingual decisions on held-out items, compared with the LLM judge
by Cohen's kappa. The 100 calibration IDs were frozen before any model output
(`data/flores200/calibration_ids.jsonl`; policy in `calibration_manifest.jsonl`).

| File | What it is |
| --- | --- |
| `build_review_sheet.py` | builds direction-specific blind review sheets (`--direction azj_tur` or `--direction tur_azj`) from the calibration IDs and round-1 judge packets |
| `calibration_review_azj_tur.xlsx` | forward sheet: Azerbaijani source and Turkish candidates A/B in round-1 order; no system names, reference, English pivot or judge answers |
| `calibration_review_tur_azj.xlsx` | reverse sheet: Turkish source and Azerbaijani candidates A/B in reverse round-1 order; no system names, reference, English pivot or judge answers |
| `kappa.py` | Cohen's kappa between each reviewer and judge round 1 (and between two reviewers), with coverage and a disagreement list |

## Steps

1. **Before** looking at any judge answer, each reviewer copies the sheet for the target direction as
   `review_<DIRECTION>_<NAME>.xlsx`, fills *Reviewer name* and *Date*, and chooses `A`, `B`, `tie` or `review`
   with a short reason for all 100 rows, alone. Team members are native Turkish speakers and read
   Azerbaijani; the sheet's instructions say what to compare.
2. The judge team records round-1 answers as JSONL `{"id", "round": 1, "choice", "reason"}`.
3. Run `kappa.py` for the matching direction:
   - Forward (`azj_tur`, defaults to `--round1 results/p4/overnight_2026-12-13/full/judge/round1.jsonl` and `--out results/p4/calibration/azj_tur`):
     ```sh
     .venv/bin/python data/calibration/kappa.py --direction azj_tur \
       --human data/calibration/review_azj_tur_<NAME>.xlsx \
       --judge <forward round1 answers>
     ```
   - Reverse (`tur_azj`, defaults to `--round1 results/p4/reverse_tur_azj/judge/round1.jsonl` and `--out results/p4/calibration/tur_azj`):
     ```sh
     .venv/bin/python data/calibration/kappa.py --direction tur_azj \
       --human data/calibration/review_tur_azj_<NAME>.xlsx \
       --judge <reverse round1 answers>
     ```
   This writes `kappa.json`, `confusion_matrix.csv`, `disagreements.jsonl`, and `KAPPA.md`. With two or more independent human reviewers, pass all sheets to `--human`: each reviewer vs judge and every human–human pair are reported separately.
4. Read every disagreement before reporting the score (the announcement asks for this).

To regenerate a blank review sheet (e.g. for another direction):

```sh
.venv/bin/python data/calibration/build_review_sheet.py --direction tur_azj
```

### Metric Policy & Validation

- **Primary result (frozen policy in `data/flores200/calibration_manifest.jsonl`):** resolved three-category agreement and Cohen's κ over `("A", "B", "tie")` in Round-1 A/B candidate space (no private route key required). `tie` is a category; `review` is unresolved and excluded from the κ denominator, with coverage (`resolved / items`) reported.
- **Supplementary results (reported explicitly with sample coverage; never replace primary result):**
  - `four_category_supplementary`: all items over `("A", "B", "tie", "review")`.
  - `decisive_ab_only`: items where both raters chose `A` or `B`.
- **Undefined / degenerate κ:** Empty samples or zero-variance cases (`p_e == 1.0`) return `null` (`undefined`) with an explicit `kappa_undefined_reason`; numerical κ values are never fabricated.
- **Integrity guards:** `kappa.py` rejects duplicate IDs, missing/extra calibration IDs, Round-1 text/order mismatches, direction mismatches, duplicate reviewer identities, synthetic/mock judge outputs (unless `--allow-synthetic` is explicitly passed for offline testing), and AI-labeled reviewer identities. Agreement between two AI judges must be reported separately and is never human calibration.

## Recorded preliminary reviews

The archived `team_review/main_upload_calibration_review_*.xlsx` records contain automated, reference-visible suggestions. The forward report has Nila's report-level confirmation as reported by Beyza; confirmation of the reverse suggestions is pending. These records do not establish independent human judgments.
