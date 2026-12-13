# P4-04 — Reduced-Scope Proof-of-Concept Execution & Analysis Plan

Due to Free Tier `HTTP 503 UNAVAILABLE` contention observed during the full run (`43.36%` 503 rate across `113` attempts), the 6,072-judgment full-scale LLM judge run has been discontinued in favor of a reproducible **60-judgment academic proof-of-concept** (`10` frozen calibration IDs × `3` rounds × `2` directions) paired with **full-dataset (`1,012` items/direction) automatic metrics** (`results/p4/beyond_bleu/SCORES.md`) and **mathematical scalability projections** ([`SCALABILITY_PROJECTIONS.md`](SCALABILITY_PROJECTIONS.md)).

## 1. Frozen 10-ID Subset (Outcome-Independent)

- **File:** [`subset_ids_10.jsonl`](subset_ids_10.jsonl) (manifest: [`subset_manifest.json`](subset_manifest.json))
- **Selection rule:** First 10 IDs of `data/flores200/calibration_ids.jsonl` (frozen before any model outputs via lowest `SHA256("calibration-20261213:" + ID)` in sorted ID order), applied identically to both directions (`azj_tur` and `tur_azj`) without inspecting any judge answers or human ratings.
- **IDs:** `flores200-devtest-0002`, `0008`, `0031`, `0039`, `0040`, `0048`, `0051`, `0055`, `0073`, `0077`.
- **Verified cache reuse:** All **10 / 10** `azj_tur` Round 1 judgments are already present in `cache/judge_cache/` (replayed with `0` API calls). Only **50 new live judgments** are required (`20` for `azj_tur` Rounds 2–3 + `30` for `tur_azj` Rounds 1–3).

## 2. Exact Execution Commands (Awaiting User Authorization — Do Not Run Without Approval)

### Step A — Forward Reduced Run (`azj_tur`: 10 cached R1 + 20 live R2/R3 = 30 judgments)

```sh
.venv/bin/python -m src.deciders \
  --judge-dir results/p4/overnight_2026-12-13/full/judge \
  --direction azj_tur \
  --provider gemma \
  --model gemma-4-26b-a4b-it \
  --priority-ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --limit 10 \
  --temperature 0.0 \
  --max-tokens 256 \
  --thinking-level minimal \
  --timeout-seconds 60 \
  --requests-per-minute 8 \
  --tokens-per-minute 14000 \
  --workers 1 \
  --max-retries 2 \
  --retry-budget 35 \
  --max-consecutive-503 5 \
  --max-api-requests 60 \
  --pricing-tier free \
  --out-dir results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it \
  --cache-dir cache/judge_cache
```

### Step B — Reverse Reduced Run (`tur_azj`: 30 live R1/R2/R3 = 30 judgments)

```sh
.venv/bin/python -m src.deciders \
  --judge-dir results/p4/reverse_tur_azj/judge \
  --direction tur_azj \
  --provider gemma \
  --model gemma-4-26b-a4b-it \
  --priority-ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --limit 10 \
  --temperature 0.0 \
  --max-tokens 256 \
  --thinking-level minimal \
  --timeout-seconds 60 \
  --requests-per-minute 8 \
  --tokens-per-minute 14000 \
  --workers 1 \
  --max-retries 2 \
  --retry-budget 50 \
  --max-consecutive-503 5 \
  --max-api-requests 90 \
  --pricing-tier free \
  --out-dir results/p4/reduced_eval/tur_azj/gemini__gemma-4-26b-a4b-it \
  --cache-dir cache/judge_cache
```

*(If either command trips `--max-consecutive-503 5`, wait 2–5 minutes and re-run the exact same command; completed items are skipped and cached items incur zero API calls.)*

## 3. Post-Judgment Analysis Commands (Run Only After Steps A & B Complete)

### Three-Round Consistency, Position Bias, Reference Influence & Blind Conflict Review

```sh
# Forward (azj_tur, 10/1,012 subset)
.venv/bin/python -m src.eval.analyze_judge_rounds analyze \
  --direction azj_tur \
  --answers-root results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it \
  --subset-ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --out-dir results/p4/reduced_eval/analysis/azj_tur

# Reverse (tur_azj, 10/1,012 subset)
.venv/bin/python -m src.eval.analyze_judge_rounds analyze \
  --direction tur_azj \
  --answers-root results/p4/reduced_eval/tur_azj/gemini__gemma-4-26b-a4b-it \
  --subset-ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --out-dir results/p4/reduced_eval/analysis/tur_azj
```

Produces `ANALYSIS.md`, `consistency_metrics.json`, `conflicts.jsonl` (analyst-only), `conflict_summary.json`, and `conflict_review.xlsx` (blind bilingual review workbook) for each direction.

### Direction-Specific Cohen's Kappa (Using Completed 100-Row Human Calibration Workbooks)

```sh
# Forward (azj_tur)
.venv/bin/python data/calibration/kappa.py \
  --direction azj_tur \
  --human PATH/TO/review_azj_tur_<NAME>.xlsx \
  --judge results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --allow-human-superset \
  --out results/p4/reduced_eval/calibration/azj_tur

# Reverse (tur_azj)
.venv/bin/python data/calibration/kappa.py \
  --direction tur_azj \
  --human PATH/TO/review_tur_azj_<NAME>.xlsx \
  --judge results/p4/reduced_eval/tur_azj/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --ids results/p4/reduced_eval/subset_ids_10.jsonl \
  --allow-human-superset \
  --out results/p4/reduced_eval/calibration/tur_azj
```

## 4. Reporting Boundaries & Statistical Limitations

1. **Full-dataset automatic metrics remain separate:** Report BLEU, spBLEU, chrF, chrF++, paired bootstrap, pivot step-1 diagnosis, lost-number analysis, LoRA adapter, and cross-group tests from their full frozen `1,012`-item `devtest` artifacts (`results/p4/beyond_bleu/SCORES.md`, `results/p4/cross_group/`).
2. **Reduced sample size (`n = 10` per direction = `0.99%` of `devtest`, `10%` of the 100-item calibration set):** Confidence intervals for order-consistency rates, position bias, reference flips, and Cohen's κ are wide (a single item shifts rates by `10` percentage points). Present these results transparently as an end-to-end **academic proof-of-concept**, not a full-population benchmark.
3. **Scalability figures are projections, not executed full runs:** Always distinguish measured `58`-item production telemetry from mathematical projections and simulated scenarios in [`SCALABILITY_PROJECTIONS.md`](SCALABILITY_PROJECTIONS.md).
