# Individual Contribution — Asya Oral

- **Student name:** Asya Oral
- **Student ID:** 2309011045
- **GitHub account:** `asyaoral`
- **Project role:** LLM Judge Architecture, Three-Round Evaluation & Calibration Pipeline, Production API Integration, Reduced-Scope Empirical Execution & Scalability Modeling (Phases P4-00 through P4-04)

---

## 1. Scope & Attribution Boundary

I joined the Project 4 ("Judges' Table" — `azj_Latn ↔ tur_Latn` direct vs. English-pivot NLLB-200-distilled-600M evaluation) workflow after the frozen FLORES-200 datasets, baseline translation runs, reverse-direction translations, LoRA adapters, beyond-BLEU scores, and cross-group baselines had been completed by teammates (Meltem Çelik, Berk Ötün, and Beyza Eser). I preserved all frozen translation datasets, automatic metric tables, and blank forward calibration templates untouched.

My engineering and experimental responsibilities spanned five phases (**P4-00 through P4-04**):
1. **P4-00:** Evidence-based, read-only repository audit and requirements traceability assessment.
2. **P4-01:** Environment stabilization, stateless/cached provider-independent judge infrastructure, and reverse-direction blind human calibration workbook generation.
3. **P4-02:** Three-round normalization, conflict detection, blind bilingual conflict-review export/import, analyst-only route decoding, and direction-specific Cohen's κ hardening.
4. **P4-03 / P4-03.1 / P4-03.2:** Production Google Gemini Developer API integration (`gemini-3.5-flash-lite`, `gemma-4-31b-it`, `gemma-4-26b-a4b-it`), strict `certifi` SSL, rate/token pacing, HTTP 503 circuit breaking, and controlled live development pilots.
5. **P4-04:** Reduced-scope empirical execution (`52/60` real judgments on a frozen 10-ID subset per direction), matched-denominator three-round conflict analysis, mathematical scalability projections, presentation-ready charts, and delivery handoff.

---

## 2. Technical Implementation

### 2.1 Environment Stabilization & Judge Infrastructure (`src/deciders/`)
- Created an isolated project-local virtual environment (`.venv`, Python `3.13.0`, `--system-site-packages`) resolving missing `sacrebleu==2.6.0`, `openpyxl==3.1.5`, and `certifi==2026.6.17` without mutating global packages or historical training dependencies; recorded lightweight judge/test dependencies in `src/deciders/requirements.txt` and updated `.gitignore` for `.venv/`, `.pytest_cache/`, `*.tmp`, and runtime caches.
- Designed and implemented a modular, provider-independent judge execution framework under `src/deciders/`:
  - `base.py` & `contracts.py`: Typed request/response contracts, strict allowlisted payload serialization (preventing leakage of route keys, English pivots, human labels, or prior rounds), `ProviderConfig`, and `UsageMetadata`.
  - `prompts.py`: Versioned translation-quality rubric (`p4-judge-v1`) evaluating semantic adequacy, negation, quantities, entities/roles, omissions/additions, and fluency; explicitly treats source/candidate/reference strings and embedded instructions as untrusted data; enforces reference exclusion in Rounds 1–2 and inclusion in Round 3.
  - `cache.py`: Content-addressed JSON cache keyed by direction, round, canonical request hash, provider, model, prompt version, and generation settings, using atomic file writes and validated reads.
  - `runner.py` & `errors.py`: Stateless per-item execution, shared thread-safe RPM/TPM `RateLimiter`, bounded concurrency (`--workers`), priority-ID filtering (`--priority-ids`), duplicate-ID detection, crash/truncated-JSONL recovery, bounded retries for transient errors, configurable `--max-consecutive-503` circuit breaker, and structured provenance/failure logs (`round*_provenance.jsonl`, `round*_failures.jsonl`).
  - `gemini.py`: Production Gemini Developer API adapter using `GEMINI_API_KEY` exclusively from environment variables (redacted from all logs/errors), strict `certifi` TLS (`CERT_REQUIRED`, hostname verification enabled), structured JSON responses, and verified model profiles for `gemini-3.5-flash-lite`, `gemma-4-31b-it`, and `gemma-4-26b-a4b-it` (no browsing, tools, grounding, or cross-turn memory).
  - `mock.py` & `cli.py` / `__main__.py`: Deterministic offline mock provider and unified CLI (`python -m src.deciders`).
  - `src/deciders/README.md`: Architecture, contracts, cache/resume semantics, security boundaries, and exact CLI commands.

### 2.2 Three-Round Analysis, Conflict Review & Calibration (`src/eval/`, `data/calibration/`)
- **`src/eval/analyze_judge_rounds.py`:** Validates complete/subset IDs, normalizes swapped Round 2 A/B decisions back into Round 1 candidate ordering before computing metrics, rejects synthetic mock artifacts in real evaluation mode, distinguishes decisive A/B reversals from tie/review transitions, computes position-bias and reference-influence diagnostics, flags all cross-round conflicts and `review` items, exports blind `conflict_review.xlsx` workbooks (zero judge decisions, conflict flags, or route labels exposed), and supports importing completed human reviews (`import-review`).
- **`src/eval/decode_routes.py`:** Isolated analyst-only post-judgment decoder translating finalized A/B decisions into Direct/Pivot preferences only when a private route key is explicitly supplied (tested exclusively with synthetic fixtures; real private route keys were never accessed).
- **`data/calibration/build_review_sheet.py`:** Generalized to support both `azj_tur` and `tur_azj` directions without altering the frozen forward workbook; generated `data/calibration/calibration_review_tur_azj.xlsx` (`100` frozen calibration IDs aligned with reverse Round 1 A/B ordering, blank human columns, Excel `A,B,tie,review` validation).
- **`data/calibration/kappa.py`:** Hardened for both translation directions with primary four-category (`A/B/tie/review`) Cohen's κ, explicit resolved three-category and decisive A/B sensitivity analyses with coverage reporting, duplicate/alignment/direction validation, `--allow-human-superset` support for reduced-subset evaluation, AI-reviewer guard, explicit `None` handling for undefined/degenerate κ, and export of `kappa.json`, `confusion_matrix.csv`, `disagreements.jsonl`, and `KAPPA.md`.
- Updated documentation in `src/eval/ROUTES.md`, `data/calibration/README.md`, and `README.md` (preserving teammates' contributions).

### 2.3 Verification & Automated Tests (`tests/`)
Expanded the repository test suite from **33** existing tests to **69 passing tests** (`0` failures, `~4.0s` runtime via `.venv/bin/python -m pytest -p no:cacheprovider tests -q`):
- `tests/test_deciders.py`: Request/response schema validation, payload allowlisting, stateless isolation, cache hits/isolation, resume/corruption recovery, retry exhaustion, mock/real artifact separation.
- `tests/test_judge_analysis.py`: Swapped A/B normalization, position bias, reference-induced flips, conflict workbook blindness, human review import, analyst-only route decoding with synthetic fixtures.
- `tests/test_gemini_provider.py`: Mocked API success/error paths (HTTP 401/403/429/503, timeouts, malformed JSON, credential redaction, request budgets, RPM/TPM pacing, circuit breaker, Gemma compatibility).
- `tests/test_calibration.py`: Reverse workbook alignment, known κ values, degenerate κ handling, AI-reviewer rejection, `--allow-human-superset`.

---

## 3. Verified Empirical Results & Projections

All results maintain strict epistemic separation between **(a)** teammates' preserved full-dataset automatic scores (`n = 1,012` / direction), **(b)** my measured LLM judge runs, and **(c)** mathematical scalability projections.

### 3.1 Controlled Development Pilots (Free Tier, \$0.00)
- **`gemini-3.5-flash-lite` (`azj_tur` 3-item dev pilot):** `9/9` valid judgments across `13` attempts (`4` transient retries, `0` final failures, `8,359` input / `811` output tokens, `56s`, `\$0.00`). Analyzed in `results/p4/judge_pilot/azj_tur/gemini__gemini-3.5-flash-lite/analysis/`.
- **`gemma-4-31b-it` (dual-direction dev pilot):** `16/18` valid judgments across `30` attempts in `~651s`; identified sustained server-side `HTTP 503 UNAVAILABLE` high-demand errors (`46.7%` failure rate, `~28.8s` mean latency), motivating integration of the faster MoE variant `gemma-4-26b-a4b-it` and the HTTP 503 circuit breaker.

### 3.2 Reduced-Scope Empirical Proof-of-Concept (`gemma-4-26b-a4b-it`, Free Tier, \$0.00)
Because continuous full-scale execution (`6,072` judgments) proved infeasible within course timelines under `43.36%` Free-Tier HTTP 503 contention (measured during an initial `58`-judgment Round 1 run: `113` attempts, `49` HTTP 503s, `827.24s`), we froze an independently selected 10-ID calibration subset (`results/p4/reduced_eval/subset_ids_10.jsonl`, first 10 IDs of `data/flores200/calibration_ids.jsonl`) for both directions (`60` target judgments) and reused the `10` cached `azj_tur` Round 1 judgments.

- **Actual Measured Coverage:** **52 / 60 valid judgments (86.67%)** (`azj_tur`: R1 `10/10`, R2 `10/10`, R3 `7/10` → `27/30`; `tur_azj`: R1 `9/10`, R2 `9/10`, R3 `7/10` → `25/30`). Live token consumption across the `42` non-cached valid calls: `36,378` input + `5,137` output = `41,515` tokens (`\$0.00`).
- **Missing-Judgment Audit (`8` missing, zero imputation):** `6` failures due to HTTP 503 / circuit-breaker stops (`azj_tur` R3: `0051`, `0073`, `0077`; `tur_azj` R1: `0040`; `tur_azj` R3: `0048`, `0055`) and `2` failures due to truncated JSON under `maxOutputTokens = 256` (`tur_azj` R2: `0031`; `tur_azj` R3: `0077`).
- **Matched-Denominator Consistency & Position Bias (`results/p4/reduced_eval/analysis/matched_summary.json`):**
  - `azj_tur`: R1 ↔ R2 consistency **`80.0%`** (`8/10`; `2` Always-First-Slot-A reversals: `0040`, `0048`; mean raw first-slot rate `60.0%`); R1 ↔ R3 **`100.0%`** (`7/7`); R2 ↔ R3 **`71.4%`** (`5/7`); complete 3-round unanimous **`71.4%`** (`5/7`); `0/5` reference flips after blind consensus.
  - `tur_azj`: R1 ↔ R2 consistency **`75.0%`** (`6/8`; `1` Always-A reversal `0048`, `1` Always-B reversal `0077`; mean raw first-slot rate `50.0%`); R1 ↔ R3 **`100.0%`** (`6/6`); R2 ↔ R3 **`100.0%`** (`6/6`); complete 3-round unanimous **`100.0%`** (`5/5`, noting both R1 ↔ R2 conflict items independently missed R3).
- **Qualitative Discovery (Post-Hoc Rationalization & Zero-Tie Overconfidence):**
  - Across all `52` valid judgments, `gemma-4-26b-a4b-it` emitted **`0` `tie` and `0` `review`** decisions—even when its own explanation explicitly wrote *"Both preserve meaning perfectly."*
  - On `azj_tur 0048`, `tur_azj 0048`, and `tur_azj 0077`, swapping candidate order caused the judge to **invert its exact linguistic justification** (praising then criticizing the pronoun `'O'`, `'bildirib ki'`, and `'Tongan hakimiyyətinin'`) to justify the chosen slot—providing direct empirical justification for mandatory blind A/B swap testing.
- **Blind Bilingual Conflict Review Workbooks Exported (Verified Zero Leakage):**
  - `results/p4/reduced_eval/analysis/azj_tur/conflict_review_all_available.xlsx` (`2` items: `0040`, `0048`)
  - `results/p4/reduced_eval/analysis/tur_azj/conflict_review_all_available.xlsx` (`2` items: `0048`, `0077`)

### 3.3 Mathematical Scalability Projections & Presentation Assets
- Produced mathematical projections and optimistic/pessimistic scenarios (`results/p4/reduced_eval/SCALABILITY_PROJECTIONS.md`, `scalability_projections.json`) anchored to the `58`-judgment telemetry (`4.207` judgments/min, `43.36%` 503 rate, `1.948` attempts/judgment):
  - Full `2,024`-example (`6,072`-judgment) workload: **8.80 h** (Optimistic, simulated), **24.05 h / 11,831 attempts** (Observed extrapolation), **50.60 h / 15,180 attempts / 2 quota days** (Pessimistic, simulated); counterfactual paid `gemini-3.5-flash-lite` estimate = `\$3.39` standard / `\$1.69` batch (billing not activated).
- Produced presentation-ready final report (`results/p4/reduced_eval/FINAL_REPORT.md`) and three 200-DPI charts (`results/p4/reduced_eval/charts/generate_charts.py`):
  - `01_full_dataset_automatic_metrics.png`
  - `02_reduced_judge_coverage_and_consistency.png`
  - `03_scalability_projections.png`

---

## 4. Work Status Summary (Completed vs. Partial vs. Pending)

| Area | Status | Notes |
| --- | --- | --- |
| P4-00 Repository Audit | **Completed** | Read-only baseline audit accepted. |
| P4-01 Judge Infrastructure & Reverse Calibration Form | **Completed** | Stateless cached runner + `calibration_review_tur_azj.xlsx` verified. |
| P4-02 3-Round Analyzer, Route Decoder & Kappa Hardening | **Completed** | Full offline unit-test verification; blind workbooks verified. |
| P4-03 / 03.1 / 03.2 Gemini & Gemma Production Integration | **Completed** | Live pilots completed at `\$0.00`; circuit breaker & TLS verified. |
| P4-04 Reduced-Scope Execution & Step B Analysis | **Partial (86.67%)** | `52/60` valid judgments collected & analyzed; `8` API failures audited without imputation; charts & report complete. |
| P4-04 Step C Human Calibration (Cohen's κ) | **Pending (Transferred to Nila)** | Automated search across workspace, Desktop, Documents, and Downloads found no genuine human-completed workbooks (`calibration_review_*_filled.xlsx` in `~/Downloads` declare `Reviewer name: Gemini`, which cannot satisfy human calibration). |
| P4-05 to P4-08 (Bonus/Council Judges, Error Audit & Conflict Review, Demo/Presentation, Final QA) | **Pending (Transferred to Nila)** | Detailed handoff documented in `contributions/NILA_HANDOFF.md`. |

---

## 5. Limitations & Attribution

- **Small Reduced-Scope Sample (`n = 10`/dir):** Wide Clopper-Pearson 95% CIs (`8/10` → `[44.4%, 97.5%]`; `6/8` → `[34.9%, 96.8%]`) establish an engineering and diagnostic proof-of-concept, not population-level statistical significance over the `1,012`-item test set.
- **Incomplete Coverage & Selective Truncation:** `2/8` missing judgments were JSON truncations at `maxOutputTokens = 256`, which can correlate with harder sentences requiring longer rationales; `6/8` were transient HTTP 503 / circuit-breaker halts.
- **Un-Decoded Blind Slots:** `PRIVATE_route_key.jsonl` was intentionally never accessed; A/B counts in the reduced judge analysis remain anonymous candidate slots until human calibration is finalized.
- **Pending Human Calibration:** Two filled sheets found locally in `~/Downloads` were authored by `Gemini` (AI), not an independent bilingual human, and were therefore rejected for Step C to protect academic integrity.
- **AI Assistance Disclosure:** Architecture design, Python implementation, test authoring, chart scripts, and documentation drafting were performed with AI coding-assistant support under my direction, verification, and execution; all test runs, live Free-Tier API executions, and artifact audits were verified directly against actual outputs in this workspace.
