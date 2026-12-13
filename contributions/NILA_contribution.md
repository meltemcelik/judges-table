# Individual Contribution — Nila

- **Student name:** Nila `<SURNAME>`
- **Student ID:** `<STUDENT_ID>`
- **GitHub account:** `xyzta`
- **Project role:** Calibration, Error Audit, Demo & Delivery (Step C, P4-06, P4-07, P4-08)

---

## 1. Scope

I took over from Asya's handoff (`contributions/NILA_HANDOFF.md`) after the frozen datasets, NLLB runs,
beyond-BLEU scores, LoRA adapter (Meltem, Berk, Beyza) and the judge infrastructure with 52/60 real
Gemma judgments (Asya) were complete. Frozen templates, translations and score files were left unchanged
(SHA-256 checked before every commit).

## 2. Step C — Judge calibration

- Our team filled both 100-item review sheets (AZ→TR and TR→AZ). The review was **non-blind**: route
  labels (direct/pivot) and the reference were visible. It is stored and reported as such
  (`data/calibration/team_review/`), separate from a blind independent calibration.
- Found that `kappa.py` reported four-category κ as the primary result, contradicting the frozen policy in
  `data/flores200/calibration_manifest.jsonl` (`review` excluded from the κ denominator, coverage reported).
  Changed the primary result to resolved three-category κ; four-category and decisive A/B-only κ are
  supplementary. Added a test with a hand-computed value.
- Results on the matched Round-1 items (`results/p4/reduced_eval/calibration_team_review/`):
  primary κ = 0.449 (AZ→TR, 9/10 resolved), 0.070 (TR→AZ, 8/9 resolved). In AZ→TR every disagreement is the
  judge forcing a decision where the team said `tie`; where both were decisive they agree 6/6.

## 3. P4-06 — Error audit (`src/eval/error_audit.py`, `results/p4/error_audit/`)

- Decoded every judge round and the team review from A/B slots to direct/pivot after all judgments were
  recorded. AZ→TR: the judge prefers direct 8/10 in both R1 and R2. TR→AZ: direct 7/9 in R1 but pivot 5/9 after
  the A/B swap — the route verdict flips with slot order.
- Conflict dossier for the four judge self-conflicts with source, both routes, the English pivot string,
  the reference and the judge's reasons (post-hoc rationalisation such as `Tongan hakimiyyətinin`
  "unnatural" in R1, "more idiomatic" in R2). The team rated all four `tie`.
- Lost-number screen over all 1,012 items per direction, reusing the `beyond_bleu` definition and
  attributing each pivot loss to step 1 (→ English) or step 2 (English →): AZ→TR direct 9 vs pivot 18
  (11 already lost in English), TR→AZ 16 vs 22. Dropped an English-leak heuristic after checking that it
  mostly flagged legitimate loanwords and names.

## 4. P4-07 — Demo & presentation assets

- `demo/README.md`: zero-API walkthrough (mock judge + cache replay with 0 provider calls, three-round
  analysis, a real position-bias conflict, error audit and κ recompute). Every command was run verbatim.
- Chart `04_route_preference_and_number_loss.png` generated from the error-audit outputs.
- `FINAL_REPORT.md`: Step C and error-audit sections; limitations updated.

## 5. P4-08 — Repository QA

- `tests/test_seq2seq.py` now skips cleanly when `torch` is absent, so `pytest tests` runs in the
  lightweight `.venv` (67 passed, 1 skipped).
- README status updated to what was actually done; handoff discrepancies fixed (real `kappa.py` flags are
  `--round1 / --ids / --out`).

## 6. Open items

- A blind, independent bilingual review of the 19 matched items (AZ→TR 10, TR→AZ 9), which the
  baseline requires for calibration.
- Independent adjudication of the four blind conflict workbooks (`results/p4/reduced_eval/analysis/*/conflict_review_all_available.xlsx`).

## 7. Tools

Implementation, analysis and documentation were done with AI coding assistance (Claude Code); all
results come from the scripts and data in this repository.
