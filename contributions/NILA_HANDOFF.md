# Handoff Guide for Nila — Remaining Project 4 Tasks (Step C + P4-05 to P4-08)

- **From:** Asya Oral (`asyaoral`, Phases P4-00 through P4-04)
- **To:** Nila (Pending Human Calibration + Phases P4-05 through P4-08)
- **Date:** 2026-12-13
- **Baseline Verification:** `69 passed` (`pytest`), `52/60` real `gemma-4-26b-a4b-it` reduced-scope judgments finalized (`\$0.00` Free Tier), `3` presentation charts & `FINAL_REPORT.md` generated, frozen datasets & automatic scores untouched.

---

## 1. Current Project Status & Phase Alignment

| Phase / Component | Status | Owner / Location |
| --- | --- | --- |
| Frozen FLORES-200 datasets (`1,012`/dir), NLLB direct/pivot, LoRA adapter, beyond-BLEU & cross-group scores | **COMPLETED** | Meltem, Berk, Beyza (`results/p4/beyond_bleu/SCORES.md`, `results/p4/overnight_2026-12-13/`, `results/p4/reverse_tur_azj/`) |
| P4-00 to P4-03.2: Audit, stateless/cached judge framework, Gemini/Gemma adapters, 3-round analyzer, route decoder, hardened `kappa.py`, `69` tests | **COMPLETED** | Asya (`src/deciders/`, `src/eval/analyze_judge_rounds.py`, `src/eval/decode_routes.py`, `data/calibration/kappa.py`, `tests/`) |
| P4-04: Reduced-scope LLM judge execution (`10` IDs/dir × 3 rounds) | **PARTIAL (52/60 = 86.67%)** | Asya (`results/p4/reduced_eval/{azj_tur,tur_azj}/gemini__gemma-4-26b-a4b-it/`; live API execution **STOPPED**; `8` API failures audited) |
| P4-04 Step B: Matched 3-round analysis, blind conflict sheets, scalability projections, 3 charts, `FINAL_REPORT.md` | **COMPLETED** | Asya (`results/p4/reduced_eval/FINAL_REPORT.md`, `SCALABILITY_PROJECTIONS.md`, `charts/*.png`, `analysis/*/conflict_review_all_available.xlsx`) |
| **Pending Step C — Independent Bilingual Human Calibration & Cohen's κ** | **PENDING** | **Transferred to Nila** (see Section 2) |
| **P4-05 — Bonus Judges / Council of Judges** | **PENDING** | **Assigned to Nila** (see Section 3) |
| **P4-06 — Error Audit & Bilingual Conflict Review** | **PENDING** | **Assigned to Nila** (see Section 4) |
| **P4-07 — Demo, Final Reports & Presentation** | **PENDING** | **Assigned to Nila** (see Section 5) |
| **P4-08 — Final Repository QA & Submission** | **PENDING** | **Assigned to Nila** (see Section 6) |

---

## 2. Pending Step C — Independent Bilingual Human Calibration & Cohen's κ

### Why This Task Is Pending
An automated audit across the workspace, Desktop, Documents, and Downloads confirmed:
- The frozen templates `data/calibration/calibration_review_azj_tur.xlsx` and `data/calibration/calibration_review_tur_azj.xlsx` are intact and completely blank (`0 / 100` choices filled).
- Two locally filled Excel sheets existed outside the repo in Downloads, **but both explicitly recorded `Reviewer name: Gemini` on the `Instructions` sheet**. Per the instructor's mandatory requirement and `README.md` (*"Agreement between AI judges must be labelled separately and cannot satisfy the human calibration requirement"*), AI-generated ratings were **not published** and **cannot** be treated as human calibration.

### Step-by-Step Instructions
1. **Collect genuine independent bilingual human judgments** (keep LLM judge outputs, references, and Direct/Pivot route identities hidden from the reviewer):
   - Copy (never overwrite!) the blank frozen templates:
     - `data/calibration/calibration_review_azj_tur.xlsx` → `data/calibration/review_azj_tur_completed.xlsx`
     - `data/calibration/calibration_review_tur_azj.xlsx` → `data/calibration/review_tur_azj_completed.xlsx`
   - Enter the **real human reviewer's name** (`Instructions!B3`) and date (`Instructions!B4`, `YYYY-MM-DD`).
   - Fill `Choice` (`A`, `B`, `tie`, or `review`) and `Reason` on the `Review` sheet.
     - **Minimum scope** matching the evaluated Round 1 judge subset: rows `#1`–`#10` (`results/p4/reduced_eval/matched_ids/azj_tur_r1_10.jsonl`, `n = 10`; `tur_azj_r1_9.jsonl`, `n = 9`).
     - **Recommended scope:** Fill all `100` rows if time allows (`--allow-human-superset` filters automatically to the matched Round 1 IDs; if only 10 rows are filled, keep only those 10 rows in the completed copy because `kappa.py` validates every populated/present row).
2. **Compute direction-specific Cohen's κ (`< 2 seconds`, zero API calls):**

```bash
# Forward direction (AZ -> TR, matched Round 1 n = 10)
.venv/bin/python data/calibration/kappa.py \
  --direction azj_tur \
  --human data/calibration/review_azj_tur_completed.xlsx \
  --judge results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --judge-packet results/p4/overnight_2026-12-13/full/judge/round1.jsonl \
  --expected-ids results/p4/reduced_eval/matched_ids/azj_tur_r1_10.jsonl \
  --allow-human-superset \
  --out-dir results/p4/reduced_eval/calibration/azj_tur

# Reverse direction (TR -> AZ, matched Round 1 n = 9)
.venv/bin/python data/calibration/kappa.py \
  --direction tur_azj \
  --human data/calibration/review_tur_azj_completed.xlsx \
  --judge results/p4/reduced_eval/tur_azj/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --judge-packet results/p4/reverse_tur_azj/judge/round1.jsonl \
  --expected-ids results/p4/reduced_eval/matched_ids/tur_azj_r1_9.jsonl \
  --allow-human-superset \
  --out-dir results/p4/reduced_eval/calibration/tur_azj
```

### Acceptance Criteria (Step C)
- [ ] Real bilingual human reviewer identity and date recorded in `Instructions!B3:B4` (no AI reviewer names).
- [ ] `results/p4/reduced_eval/calibration/{azj_tur,tur_azj}/{kappa.json,confusion_matrix.csv,disagreements.jsonl,KAPPA.md}` generated cleanly.
- [ ] Primary resolved 3-category κ (`review` excluded, coverage reported; frozen manifest policy) plus supplementary 4-category κ, observed agreement, sample coverage (`n = 10` AZ→TR, `n = 9` TR→AZ), and any degenerate/undefined κ reported verbatim in `FINAL_REPORT.md` and slides.

---

## 3. P4-05 — Bonus Judges / Council of Judges (Optional Bonus Track)

The stateless judge architecture in `src/deciders/` is already built to plug in additional independent judges cleanly without changing evaluation methodology:

- **Provider interface:** Implement `JudgeProvider` in `src/deciders/base.py` (see `src/deciders/gemini.py` and `src/deciders/mock.py` as reference adapters).
- **Candidate Bonus Judges (Choose Only What Time & Free Quota Permit):**
  1. **Second Independent LLM Provider (Council of Judges):** Add an adapter for a second provider/model family (e.g., an open-weight model via Groq/HuggingFace/Ollama, or `gemini-3.5-flash-lite` vs. `gemma-4-26b-a4b-it` on the same frozen `subset_ids_10.jsonl`), writing to a separate model-scoped directory under `results/p4/reduced_eval/<dir>/<provider>__<model>/`.
  2. **Jev / Laya Specialist Judge Adapter:** Wrap Jev/Laya via `JudgeProvider` using the same allowlisted payload and strict `A / B / tie / review` contract.
  3. **AI-to-AI Agreement Analysis:** Compare inter-judge agreement (Cohen's κ / majority vote / disagreement rate) between judges on the matched subset IDs.
- **Strict Methodological Rules:**
  - Never mix outputs from different judge models inside the same single-model experiment directory.
  - Label any inter-AI agreement explicitly as **AI-to-AI Council Agreement**—never as human calibration.
  - Keep Free-Tier / zero-cost execution unless the team explicitly approves paid API usage.

### Acceptance Criteria (P4-05)
- [ ] Any bonus judge uses the existing `JudgeProvider` contract, allowlisted payloads, and isolated output directory (`<provider>__<model>`).
- [ ] AI-to-AI council metrics are reported separately from human-judge Cohen's κ.
- [ ] If P4-05 is deferred due to time constraints, document it explicitly as an optional bonus not executed rather than claiming partial/simulated results.

---

## 4. P4-06 — Error Audit & Bilingual Conflict Review

### Tasks
1. **Bilingual Adjudication of Flagged Judge Conflicts (`4` Total Items):**
   - Open the verified blind conflict review workbooks (zero judge choices, reasons, or route labels exposed):
     - `results/p4/reduced_eval/analysis/azj_tur/conflict_review_all_available.xlsx` (`2` items: `flores200-devtest-0040`, `flores200-devtest-0048`)
     - `results/p4/reduced_eval/analysis/tur_azj/conflict_review_all_available.xlsx` (`2` items: `flores200-devtest-0048`, `flores200-devtest-0077`)
   - Have a bilingual reviewer fill `Reviewer Decision` (`A`, `B`, `tie`, or `review`) and `Reviewer Explanation`, saving copies as `conflict_review_completed.xlsx` (preserving the blank originals).
   - Import and validate the completed conflict resolutions:

```bash
.venv/bin/python src/eval/analyze_judge_rounds.py import-review \
  --workbook results/p4/reduced_eval/analysis/azj_tur/conflict_review_completed.xlsx \
  --conflicts results/p4/reduced_eval/analysis/azj_tur/conflicts_all_available.jsonl \
  --out results/p4/reduced_eval/analysis/azj_tur/conflict_resolutions.jsonl

.venv/bin/python src/eval/analyze_judge_rounds.py import-review \
  --workbook results/p4/reduced_eval/analysis/tur_azj/conflict_review_completed.xlsx \
  --conflicts results/p4/reduced_eval/analysis/tur_azj/conflicts_all_available.jsonl \
  --out results/p4/reduced_eval/analysis/tur_azj/conflict_resolutions.jsonl
```

2. **Meaning-Changing Error Audit (Structured Taxonomy):**
   - Blind per-candidate audit inputs are already prepared at:
     - `results/p4/overnight_2026-12-13/full/audit_requests.jsonl` (`azj_tur`)
     - `results/p4/reverse_tur_azj/audit_requests.jsonl` (`tur_azj`)
   - Review error categories (`negation`, `quantities/numbers`, `entities`, `semantic roles`, `omissions`, `register/morphology`) on the `subset_ids_10.jsonl` examples and/or high-impact digit-loss items flagged in `results/p4/beyond_bleu/SCORES.md`.
   - *(Optional teammate checklist item from `README.md`):* Confirm Meltem's `80` AI pre-checked target-side traps in `data/flores200/traps_check_ai_sample.xlsx` before citing trap metrics.
3. **Optional Analyst-Only Route Decoding (ONLY After All Human Judgments Are Frozen):**
   - If Beyza/Berk supply the offline `PRIVATE_route_key.jsonl` after human calibration and conflict review are locked, decode finalized A/B preferences into Direct vs. Pivot using:

```bash
.venv/bin/python src/eval/decode_routes.py \
  --direction azj_tur \
  --answers results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --round1-packet results/p4/overnight_2026-12-13/full/judge/round1.jsonl \
  --route-key /path/to/offline/azj_tur_PRIVATE_route_key.jsonl \
  --out results/p4/reduced_eval/analysis/azj_tur/decoded_routes_r1.json
```

   - **Security Rule:** Keep `PRIVATE_route_key.jsonl` strictly outside Git/tracked paths.

### Acceptance Criteria (P4-06)
- [ ] All `4` blind conflict items adjudicated independently and imported via `import-review`.
- [ ] Qualitative error-audit examples compiled with exact source/candidate evidence (negation, digits, entities, omissions, and slot-swap rationalization).
- [ ] Private route keys never committed or exposed in judge/reviewer files.

---

## 5. P4-07 — Demo, Final Reports & Presentation

### Tasks
1. **Build Presentation Slide Deck (10–12 Slides):**
   - **Slide 1–2 (Motivation & Design):** `azj_Latn ↔ tur_Latn` direct vs. English-pivot NLLB-200-600M, frozen `1,012`-item FLORES-200 `devtest`, 4-beam protocol, stateless 3-round blind judging.
   - **Slide 3 (Full-Dataset Automatic Metrics, `n = 1,012`/dir):** Embed `results/p4/reduced_eval/charts/01_full_dataset_automatic_metrics.png` (Direct > Pivot on chrF++ `p = 0.046` / `p = 0.015`; `2.0×` digit loss via pivot in AZ→TR; LoRA `+1.38` chrF++ `p < 0.001` in TR→AZ).
   - **Slide 4 (Judge Engineering & Reliability):** `gemini-3.5-flash-lite` dev pilot (`9/9`, `56s`), `gemma-4-31b-it` HTTP 503 diagnosis (`16/18`, `651s`), MoE switch to `gemma-4-26b-a4b-it`, content-addressed cache, `certifi` TLS, HTTP 503 circuit breaker.
   - **Slide 5 (Reduced-Scope Measured PoC, `52/60 = 86.67%`):** Embed `results/p4/reduced_eval/charts/02_reduced_judge_coverage_and_consistency.png`; report exact matched denominators (`R1↔R2`: `80.0%` [8/10] AZ→TR, `75.0%` [6/8] TR→AZ) and all `8` missing judgments without imputation.
   - **Slide 6 (Qualitative Discovery — Position Bias & Post-Hoc Rationalization):** Side-by-side Round 1 vs. Round 2 quotes from `azj_tur 0048` (`'O'` subject pronoun) and `tur_azj 0077` (`'Tongan hakimiyyətinin'` vs. `'Tonga səlahiyyətlilərinin'`) + `0/52` tie/review overconfidence.
   - **Slide 7 (Human Calibration & Conflict Review):** Insert Step C Cohen's κ and P4-06 conflict resolutions / error-audit findings (and P4-05 bonus judge results if executed).
   - **Slide 8 (Scalability & Cost Trade-Offs):** Embed `results/p4/reduced_eval/charts/03_scalability_projections.png` (explicitly labeled *Mathematical Projections / Simulated Scenarios*: `24.05 h` Free-Tier observed projection vs. `\$1.69` counterfactual Gemini Batch API).
   - **Slide 9–10 (Limitations, Team Contributions & Conclusion):** Epistemic boundaries (full automatic vs. reduced PoC vs. projected), wide small-sample CIs, attribution across all 5 team members.
2. **Prepare Offline Demo (`demo/README.md`):**
   - Document a reproducible 3-minute zero-cost demo showing: (a) offline mock judge execution + cache-hit replay (`0` calls on second run), (b) 3-round swap analysis (`analyze_judge_rounds.py`), and (c) inspecting a real slot-swap rationalization conflict from `conflicts_all_available.jsonl`.
3. **Sync Final Reports & Contribution Docs:**
   - Append completed Step C κ and P4-05/P4-06 outcomes to `results/p4/reduced_eval/FINAL_REPORT.md`.
   - Update root `README.md` status checkboxes accurately.
   - Add Nila's individual contribution file under `contributions/`.

### Acceptance Criteria (P4-07)
- [ ] Slide deck strictly separates full-dataset automatic scores (`n = 1,012`), measured reduced-scope PoC (`52/60`), human calibration, and mathematical scalability projections.
- [ ] `demo/` provides a working offline walkthrough requiring zero API calls.
- [ ] Root `README.md` and all 5 team contribution files are complete and consistent.

---

## 6. P4-08 — Final Repository QA & Submission

Run all verification commands before final merge/submission:

```bash
# 1. Full automated test suite (expect 69+ passed, 0 failed)
.venv/bin/python -m pytest -p no:cacheprovider tests -q

# 2. Check for forbidden sensitive or scratch files
find . -maxdepth 5 \( -name ".env" -o -iname "*private*" -o -name "~\$*" -o -name "* copy.*" \) -not -path "./.venv/*" -not -path "./.git/*"

# 3. Verify no real API keys exist in tracked files (only synthetic test placeholders allowed in tests/)
grep -rn "AIzaSy" src/ results/ data/ contributions/ README.md 2>/dev/null || echo "CLEAN: no API keys outside test fixtures"

# 4. Verify frozen baseline SHA-256 checksums are untouched
shasum -a 256 \
  data/calibration/calibration_review_azj_tur.xlsx \
  data/calibration/calibration_review_tur_azj.xlsx \
  results/p4/overnight_2026-12-13/full/judge/round1.jsonl \
  results/p4/reverse_tur_azj/judge/round1.jsonl \
  results/p4/beyond_bleu/SCORES.md
```

Expected SHA-256 prefixes (verified 2026-12-13):
- `data/calibration/calibration_review_azj_tur.xlsx` → `9f474f838aed8567...`
- `data/calibration/calibration_review_tur_azj.xlsx` → `3850512a414c5c7d...`
- `results/p4/overnight_2026-12-13/full/judge/round1.jsonl` → `40c4dbb38b13b275...`
- `results/p4/reverse_tur_azj/judge/round1.jsonl` → `415afad3a7e955ed...`
- `results/p4/beyond_bleu/SCORES.md` → `ca7b2dc3b32a3f12...`

### Acceptance Criteria (P4-08)
- [ ] `pytest` passes 100% (`0` failures).
- [ ] Zero `.env`, `*PRIVATE*`, `~$*` lockfiles, or real API credentials in Git history or working tree.
- [ ] Frozen templates and full-dataset translation/automatic metric artifacts match original SHA-256 hashes.
- [ ] Clean branch/PR merged to default branch and final course deliverables submitted on time.

---

## 7. Quick Reference — Key Paths

| Purpose | Path |
| --- | --- |
| Presentation-ready findings report | `results/p4/reduced_eval/FINAL_REPORT.md` |
| Scalability model & projections | `results/p4/reduced_eval/SCALABILITY_PROJECTIONS.md` |
| Matched judge metrics JSON | `results/p4/reduced_eval/analysis/matched_summary.json` |
| Presentation charts (200 DPI PNG) | `results/p4/reduced_eval/charts/01_*.png`, `02_*.png`, `03_*.png` |
| Blind conflict review workbooks | `results/p4/reduced_eval/analysis/{azj_tur,tur_azj}/conflict_review_all_available.xlsx` |
| Analyst-only conflict details & quotes | `results/p4/reduced_eval/analysis/{azj_tur,tur_azj}/conflicts_all_available.jsonl` |
| Matched Round 1 IDs for `kappa.py` | `results/p4/reduced_eval/matched_ids/{azj_tur_r1_10,tur_azj_r1_9}.jsonl` |
| Frozen full-dataset automatic scores | `results/p4/beyond_bleu/SCORES.md` |
| Blind error-audit inputs | `results/p4/overnight_2026-12-13/full/audit_requests.jsonl`, `results/p4/reverse_tur_azj/audit_requests.jsonl` |
| Judge architecture & CLI docs | `src/deciders/README.md` |
| Route & 3-round evaluation docs | `src/eval/ROUTES.md` |
| Calibration & Kappa docs | `data/calibration/README.md` |
