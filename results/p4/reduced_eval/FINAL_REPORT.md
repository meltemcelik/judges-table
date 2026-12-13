# P4-04 Final Analysis & Presentation-Ready Findings

**Project:** Judges' Table — Direct vs. English-Pivot Machine Translation (`azj_Latn ↔ tur_Latn`)  
**Scope:** Reduced-Scope Academic Proof-of-Concept + Preserved Full-Dataset Automatic Baselines + Mathematical Scalability Projections  
**Date:** 2026-12-13  
**Live API Execution Status:** **STOPPED** (no further API calls; total recorded API spend = **\$0.00 Free Tier**)

---

## Epistemic Boundary (Read First)

This report strictly separates three evidence tiers and never mixes them:

| Evidence Tier | Population | Data Source | Status |
| --- | --- | --- | --- |
| **1. Full-Dataset Automatic Evaluation** | `1,012` frozen FLORES-200 `devtest` items per direction (`2,024` total) | Completed NLLB-200-distilled-600M & LoRA runs (`results/p4/beyond_bleu/SCORES.md`) | **Complete & Frozen** |
| **2. Reduced-Scope Measured LLM Judge PoC** | `10` frozen calibration IDs per direction × 3 rounds (`60` target judgments) | Measured `gemma-4-26b-a4b-it` Free-Tier judgments (`results/p4/reduced_eval/`) | **52 / 60 Valid (86.67%)**; 8 missing due to API errors (not imputed) |
| **3. Team Review vs. Judge (Cohen's κ)** | Matched Round 1 IDs (`azj_tur n=10`, `tur_azj n=9`) | `data/calibration/team_review/review_{azj_tur,tur_azj}_team.xlsx` (non-blind: route labels & reference visible) | **Computed (primary = resolved 3-cat, `review` excluded):** κ = `0.449` (AZ→TR, 9/10), κ = `0.070` (TR→AZ, 8/9); blind independent human κ not collected |
| **4. Scalability Projections & Scenarios** | `20`, `100`, `500`, `1,012`, `2,024` examples (`60`–`6,072` judgments) | Mathematical extrapolation from 58-judgment telemetry + optimistic/pessimistic simulations | **Projected / Simulated** (NOT executed benchmarks) |

---

## 1. Full-Dataset Automatic Evaluation (Preserved Separately)

Frozen FLORES-200 `devtest` (`n = 1,012` per direction), `facebook/nllb-200-distilled-600M`, deterministic beam search (`num_beams = 4`), identical source inputs across routes. Source: `results/p4/beyond_bleu/SCORES.md`.

| Direction | Route | `n` | BLEU | spBLEU | chrF | chrF++ | `lost_number_%` | Paired Bootstrap vs. Baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **AZ → TR** | Direct | 1,012 | **12.87** | **21.12** | 46.74 | 42.38 | **0.89%** (9) | Baseline for Direct vs. Pivot |
| **AZ → TR** | English-Pivot | 1,012 | 12.63 | 20.93 | 46.29 | 41.93 | 1.78% (18) | Direct − Pivot: BLEU Δ `+0.24` (`p=0.24`), chrF++ Δ `+0.45` (`p=0.046`) |
| **AZ → TR** | Direct + LoRA Adapter | 1,012 | 12.12 | 20.64 | **47.02** | **42.45** | **0.89%** (9) | Adapter − Direct: BLEU Δ `-0.75` (`p=0.995`), chrF++ Δ `+0.08` (`p=0.328`) |
| **AZ → TR** | Pivot Step 1 (AZ → EN vs. FLORES EN) | 1,012 | 23.10 | 27.01 | 52.95 | 50.55 | 1.19% (12) | Step-1 bottleneck drops to `47.54` chrF++ where pivot loses |
| **TR → AZ** | Direct | 1,012 | 11.05 | 19.04 | 42.83 | 38.63 | 1.58% (16) | Baseline for Direct vs. Pivot |
| **TR → AZ** | English-Pivot | 1,012 | 10.61 | 18.75 | 42.30 | 38.15 | 2.17% (22) | Direct − Pivot: BLEU Δ `+0.44` (`p=0.038`), chrF++ Δ `+0.49` (`p=0.015`) |
| **TR → AZ** | Direct + LoRA Adapter | 1,012 | **11.61** | **19.92** | **44.29** | **40.01** | **0.89%** (9) | Adapter − Direct: BLEU Δ `+0.56` (`p=0.013`), chrF++ Δ `+1.38` (`p<0.001`) |
| **TR → AZ** | Pivot Step 1 (TR → EN vs. FLORES EN) | 1,012 | 36.37 | 40.10 | 62.25 | 60.28 | 1.48% (15) | Step-1 drops from `60.21` overall to `57.89` where pivot loses |

**Key Full-Dataset Takeaways:**
1. **Direct consistently beats English-Pivot** across both directions on chrF++ (`p = 0.046` for AZ → TR; `p = 0.015` for TR → AZ) and on TR → AZ BLEU (`p = 0.038`), with English pivoting doubling source-digit loss in AZ → TR (`1.78%` vs. `0.89%`) and increasing it in TR → AZ (`2.17%` vs. `1.58%`).
2. **LoRA adaptation gives a large, statistically significant boost in the lower-resource TR → AZ direction** (`+1.38` chrF++, `p < 0.001`, cutting digit loss from `1.58%` to `0.89%`), while remaining neutral on AZ → TR chrF++ (`+0.08`, `p = 0.328`).
3. **Why an LLM judge is still necessary:** Corpus BLEU gaps (`+0.24` to `+0.44`) are small and noisy for agglutinative Turkic morphology; semantic shifts, omissions, and entity distortions require sentence-level evaluation.

**Chart:** `results/p4/reduced_eval/charts/01_full_dataset_automatic_metrics.png`

---

## 2. Reduced-Scope Measured LLM Judge Results (`gemma-4-26b-a4b-it`)

### 2.1 Experimental Protocol & Subset Integrity
- **Judge Model:** `gemma-4-26b-a4b-it` via Google Gemini Developer API (Free Tier, `temperature = 0.0`, `maxOutputTokens = 256`, `thinkingLevel = minimal`, prompt `p4-judge-v1`).
- **Frozen Subset (`results/p4/reduced_eval/subset_ids_10.jsonl`):** Deterministic first 10 IDs of `data/flores200/calibration_ids.jsonl` (`0002, 0008, 0031, 0039, 0040, 0048, 0051, 0055, 0073, 0077`), selected **independently of judge outcomes** and **without accessing human labels or private route keys**.
- **Blind Isolation:** Every item and round ran in a fresh stateless request with an allowlisted payload. Round 1 and Round 2 received no reference; Round 2 swapped candidates A and B; Round 3 restored Round 1 ordering and added the target reference. Private route keys (`PRIVATE_route_key.jsonl`) were **never accessed**.

### 2.2 Measured Coverage, Telemetry & Missing-Judgment Audit

| Direction | Round | Target | Valid | Cache Hits | Live Valid | Missing | Live Input Tok | Live Output Tok | Mean Latency (s) | Raw Choices (`A / B / tie / review`) | R1-Normalized (`A / B / tie / review`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **AZ → TR** | Round 1 (Blind) | 10 | **10** | 10 | 0 | 0 | 0 *(cached)* | 0 *(cached)* | 7.68 | `8 / 2 / 0 / 0` | `8 / 2 / 0 / 0` |
| **AZ → TR** | Round 2 (Swapped) | 10 | **10** | 0 | 10 | 0 | 8,335 | 1,227 | 7.28 | `4 / 6 / 0 / 0` | `6 / 4 / 0 / 0` |
| **AZ → TR** | Round 3 (Ref-Assisted) | 10 | **7** | 0 | 7 | 3 | 6,341 | 826 | 11.94 | `6 / 1 / 0 / 0` | `6 / 1 / 0 / 0` |
| **AZ → TR Subtotal** | **All 3 Rounds** | **30** | **27 (90.0%)** | **10** | **17** | **3** | **14,676** | **2,053** | — | — | — |
| **TR → AZ** | Round 1 (Blind) | 10 | **9** | 0 | 9 | 1 | 7,686 | 1,088 | 6.72 | `6 / 3 / 0 / 0` | `6 / 3 / 0 / 0` |
| **TR → AZ** | Round 2 (Swapped) | 10 | **9** | 0 | 9 | 1 | 7,499 | 1,056 | 9.73 | `3 / 6 / 0 / 0` | `6 / 3 / 0 / 0` |
| **TR → AZ** | Round 3 (Ref-Assisted) | 10 | **7** | 0 | 7 | 3 | 6,517 | 940 | 8.19 | `5 / 2 / 0 / 0` | `5 / 2 / 0 / 0` |
| **TR → AZ Subtotal** | **All 3 Rounds** | **30** | **25 (83.3%)** | **0** | **25** | **5** | **21,702** | **3,084** | — | — | — |
| **Combined Total** | **60 Target Judgments** | **60** | **52 (86.67%)** | **10** | **42** | **8** | **36,378** | **5,137** | — | **`0` ties, `0` reviews** | **Cost = \$0.00** |

#### Explicit Missing-Judgment Audit (All 8 Missing Judgments — Zero Imputation)

| # | Direction | Round | Sample ID | Failure Type | Attempts | Root Cause |
| ---: | --- | :---: | --- | --- | ---: | --- |
| 1 | `azj_tur` | R3 | `flores200-devtest-0051` | `ServiceUnavailableError` | 3 | HTTP 503 UNAVAILABLE (server demand spike) |
| 2 | `azj_tur` | R3 | `flores200-devtest-0073` | `CircuitBreakerOpenError` | 2 | 5 consecutive HTTP 503s tripped circuit breaker |
| 3 | `azj_tur` | R3 | `flores200-devtest-0077` | Not dispatched | 0 | Halted cleanly after circuit breaker tripped on `0073` |
| 4 | `tur_azj` | R1 | `flores200-devtest-0040` | `ServiceUnavailableError` | 3 | HTTP 503 UNAVAILABLE (exhausted 3 attempts) |
| 5 | `tur_azj` | R2 | `flores200-devtest-0031` | `ResponseValidationError` | 1 | Unterminated JSON string (truncated at `maxOutputTokens = 256`) |
| 6 | `tur_azj` | R3 | `flores200-devtest-0048` | `ServiceUnavailableError` | 3 | HTTP 503 UNAVAILABLE (exhausted 3 attempts) |
| 7 | `tur_azj` | R3 | `flores200-devtest-0055` | `ServiceUnavailableError` | 3 | HTTP 503 UNAVAILABLE (exhausted 3 attempts) |
| 8 | `tur_azj` | R3 | `flores200-devtest-0077` | `ResponseValidationError` | 1 | Unterminated JSON string (truncated at `maxOutputTokens = 256`) |

### 2.3 Cross-Round Consistency, Position Bias & Reference Influence (Matched IDs Only)

All metrics below are computed **strictly on matched valid IDs** after normalizing Round 2 choices back into Round 1 candidate ordering (`A ↔ B`). Missing judgments are never imputed.

| Metric (R1-Normalized) | AZ → TR (Matched Denominator) | TR → AZ (Matched Denominator) |
| --- | --- | --- |
| **R1 ↔ R2 Order Consistency (4-cat & decisive A/B)** | **80.0%** (`8 / 10`; 95% CI `44.4%–97.5%`) | **75.0%** (`6 / 8`; 95% CI `34.9%–96.8%`) |
| **R1 ↔ R2 Decisive A/B Reversals** | **20.0%** (`2 / 10`: `0040`, `0048`) | **25.0%** (`2 / 8`: `0048`, `0077`) |
| **Position Bias: Always-First-Slot (raw A, A)** | `2 / 10` (`0040`, `0048`) | `1 / 8` (`0048`) |
| **Position Bias: Always-Second-Slot (raw B, B)** | `0 / 10` | `1 / 8` (`0077`) |
| **Position Bias: Mean Raw First-Slot (A) Rate** | `60.0%` (R1 raw `8/10`, R2 raw `4/10`) | `50.0%` (R1 raw `5/8`, R2 raw `3/8`) |
| **R1 ↔ R3 Agreement (Reference Added)** | **100.0%** (`7 / 7`) | **100.0%** (`6 / 6`) |
| **R2 ↔ R3 Agreement (Swap + Reference)** | **71.4%** (`5 / 7`; 2 reversals: `0040`, `0048`) | **100.0%** (`6 / 6`) |
| **Complete 3-Round Unanimous Agreement** | **71.4%** (`5 / 7`) | **100.0%** (`5 / 5`)* |
| **R3 Flips After Blind R1=R2 Consensus** | `0 / 5` (`0.0%`) | `0 / 5` (`0.0%`) |
| **R3 Resolves Blind R1≠R2 Conflict** | `2 / 2` (both sided with R1: `0040`, `0048`) | `0 / 0` *(both R1≠R2 conflicts lacked R3)* |
| **Tie Rate / Review Rate (all valid judgments)** | `0 / 27` (`0.0%`) / `0 / 27` (`0.0%`) | `0 / 25` (`0.0%`) / `0 / 25` (`0.0%`) |
| **Total Flagged Conflicts (All Available Rounds)** | **2 items** (`0040`, `0048`) | **2 items** (`0048`, `0077`) |

*\*Note on TR → AZ 3-Round Unanimity (`5/5 = 100%`):* This reflects survivorship of complete 3-round items only — both TR → AZ items that experienced R1 ↔ R2 order reversals (`0048` and `0077`) independently failed in Round 3 (HTTP 503 and JSON truncation). Reporting only complete 3-round items would have hidden both conflicts; therefore, this report explicitly audits **all available pairs (`n = 8` for R1 ↔ R2)** and exports both `conflict_review.xlsx` (complete 3-round) and `conflict_review_all_available.xlsx` (all pairwise conflicts).

### 2.4 Qualitative Discovery: Textbook Post-Hoc Rationalization Under Slot Swapping

Inspecting analyst-only conflict logs (`results/p4/reduced_eval/analysis/{azj_tur,tur_azj}/conflicts_all_available.jsonl`) reveals **clear empirical evidence of why blind A/B swapping is essential**:

1. **`azj_tur` / `flores200-devtest-0048` (raw `R1=A, R2=A, R3=A` → normalized `A, B, A`):**
   - **Round 1:** Praised Slot A for preserving the explicit subject pronoun `'O'` ("Candidate B omits the subject").
   - **Round 2 (swapped):** Praised Slot A (the exact candidate it just penalized!) and criticized Slot B for *"including the unnecessary pronoun 'O' at the start, which is often redundant in Turkish."*
2. **`tur_azj` / `flores200-devtest-0048` (raw `R1=A, R2=A` → normalized `A, B`):**
   - **Round 1:** Praised `'bildirib ki'` as *"more natural Azerbaijani phrasing"* while stating *"Both preserve meaning perfectly."*
   - **Round 2 (swapped):** Criticized the exact same `'bildirib ki'` construction as *"repetitive ... slightly more clunky"* — again while stating *"Both preserve meaning perfectly."*
3. **`tur_azj` / `flores200-devtest-0077` (raw `R1=B, R2=B` → normalized `B, A`):**
   - **Round 1:** Called `'Tongan hakimiyyətinin'` *"slightly unnatural compared to 'Tonga səlahiyyətlilərinin'"*.
   - **Round 2 (swapped):** Reversed completely, calling `'Tongan hakimiyyətinin'` *"more idiomatic in Azerbaijani"* and `'Tonga səlahiyyətlilərinin'` *"literal/clunky"*.
4. **Zero-Tie Overconfidence (`0 / 52` ties or reviews):** Even when the judge's own explanation explicitly wrote *"Both preserve meaning perfectly"*, it still forced a decisive `A` or `B` label instead of returning `tie`.

**Blind Bilingual Review Artifacts Generated (Zero Judge Leakage Verified):**
- `results/p4/reduced_eval/analysis/azj_tur/conflict_review.xlsx` (2 items: `0040`, `0048`)
- `results/p4/reduced_eval/analysis/azj_tur/conflict_review_all_available.xlsx` (2 items: `0040`, `0048`)
- `results/p4/reduced_eval/analysis/tur_azj/conflict_review.xlsx` (0 items among complete 3-round subset)
- `results/p4/reduced_eval/analysis/tur_azj/conflict_review_all_available.xlsx` (2 items: `0048`, `0077`)

**Chart:** `results/p4/reduced_eval/charts/02_reduced_judge_coverage_and_consistency.png`

---

## 3. Step C: Team Review vs. LLM Judge (Cohen's κ)

### Protocol

Both 100-item review sheets were filled by the team (Nila et al.) and stored at
`data/calibration/team_review/review_{azj_tur,tur_azj}_team.xlsx` (built on copies of the frozen templates, which are unchanged).
The review was **non-blind**: route labels (direct/pivot) and the reference translation were visible to the reviewers.
The κ below therefore measures agreement between a non-blind team review and the judge; it is **not** a blind, independent human calibration.

κ is computed on the matched Round-1 IDs only (`--allow-human-superset`), in Round-1 A/B space, against `gemma-4-26b-a4b-it` Round 1.
Per the frozen policy in `data/flores200/calibration_manifest.jsonl`, the **primary** κ is resolved three-category (`A`, `B`, `tie`): `tie` is a category, `review` is unresolved and excluded from the denominator, with coverage reported. Four-category κ is supplementary.

### Results (`results/p4/reduced_eval/calibration_team_review/{azj_tur,tur_azj}/`)

| Direction | Primary: resolved 3-cat κ (`review` excluded) | Resolved coverage | Observed agreement (resolved) | Supplementary: 4-cat κ (all items) | Supplementary: decisive A/B-only κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| AZ→TR (`azj_tur`) | **0.449** | 9 / 10 (1 `review`) | 0.667 (6/9) | 0.375 (n = 10, agreement 6/10) | 1.000 (n = 6) |
| TR→AZ (`tur_azj`) | **0.070** | 8 / 9 (1 `review`) | 0.375 (3/8) | 0.053 (n = 9, agreement 3/9) | 0.167 (n = 5) |

### Reading the numbers

- **Team label distribution:** AZ→TR `A 4 / B 2 / tie 3 / review 1`; TR→AZ `A 3 / B 2 / tie 3 / review 1`.
  **Judge:** AZ→TR `A 8 / B 2`; TR→AZ `A 6 / B 3` — no `tie` / `review` at all.
- **AZ→TR (primary, n = 9):** 3 disagreements (`0002`, `0040`, `0048`), all team `tie` vs. judge `A`. `0008` (team `review`) is excluded from the primary κ.
  Where both sides were decisive, they agree on all 6 items (κ = 1.0). The disagreement is about the judge's refusal to say `tie`, not about which candidate is better.
- **TR→AZ (primary, n = 8):** 5 disagreements: 3 team `tie` vs. decisive judge (`0048`, `0073`, `0077`) and 2 genuine A↔B reversals (`0051`, `0055`; decisive agreement 3/5). `0031` (team `review`) is excluded from the primary κ.
- `0048` (both directions) and `0040`, `0077` are also Round 1 ↔ Round 2 judge self-conflicts (Section 2), i.e. the items where the judge is unstable are the same items where it disagrees with the team.
- Small samples: these κ values are proof-of-concept diagnostics with very wide uncertainty.

Item-level reasons for each disagreement (team and judge side by side) are in `disagreements.jsonl`.

### Reproduce

See `results/p4/reduced_eval/calibration_team_review/README.md` (note: the real `kappa.py` flags are `--round1 / --ids / --out`).

---

## 3b. P4-06 Error Audit (Routes Revealed)

Generated by `src/eval/error_audit.py` → `results/p4/error_audit/ERROR_AUDIT.md` (+ `route_decoded_judgments.json`, `conflict_dossier.json`, `error_screen.json`).
The A/B → route mapping was revealed only after every judge decision and the team review were recorded; routes are decoded by matching each slot's text against `translations.jsonl`.

### Which route does the judge prefer?

| Direction | Rater | direct | pivot | tie | review |
| --- | --- | ---: | ---: | ---: | ---: |
| AZ→TR | Gemma R1 (blind) | 8 | 2 | 0 | 0 |
| AZ→TR | Gemma R2 (A/B swapped) | 8 | 2 | 0 | 0 |
| AZ→TR | Gemma R3 (reference shown, n = 7) | 5 | 2 | 0 | 0 |
| AZ→TR | Team review (non-blind) | 5 | 1 | 3 | 1 |
| TR→AZ | Gemma R1 (blind, n = 9) | 7 | 2 | 0 | 0 |
| TR→AZ | Gemma R2 (A/B swapped, n = 9) | 4 | 5 | 0 | 0 |
| TR→AZ | Gemma R3 (reference shown, n = 7) | 4 | 3 | 0 | 0 |
| TR→AZ | Team review (non-blind) | 3 | 3 | 3 | 1 |

- **AZ→TR:** the judge prefers **direct** 8/10 in both R1 and R2. The preference survives the swap at the aggregate level, but on 2 items (`0040`, `0048`) it does so by changing its mind on the item level.
- **TR→AZ:** R1 says direct 7/9, R2 says pivot 5/9. Swapping the slots alone flips the route verdict, so on this direction the judge's route preference is **not** distinguishable from position bias.
- The team never sees a clear winner on these 20 items: 6 of 20 are `tie`. All 4 judge self-conflicts are items the team rated `tie`.

### Judge conflicts (flagged for bilingual review)

| Direction | Item | R1 | R2 | R3 | Team | What happened |
| --- | --- | --- | --- | --- | --- | --- |
| AZ→TR | `0040` | pivot | direct | pivot | tie | Both keep "unpleasant situations"; plural `Yolculukları` is "a minor discrepancy" in R1 but the deciding flaw in R2 |
| AZ→TR | `0048` | direct | pivot | direct | tie | Subject pronoun `O` praised in R1, called "unnecessary" in R2 |
| TR→AZ | `0048` | direct | pivot | — | tie | "Both preserve meaning perfectly" in both rounds, yet a decisive pick each time |
| TR→AZ | `0077` | direct | pivot | — | tie | `Tongan hakimiyyətinin` "unnatural" in R1, "more idiomatic" in R2 |

Full source / direct / English pivot / pivot / reference text and all judge reasons: `results/p4/error_audit/conflict_dossier.json`.
The blind conflict workbooks (`analysis/*/conflict_review_all_available.xlsx`) remain available for an independent bilingual adjudication.

### Automatic error screen (all 1,012 items per direction; heuristics, not human judgments)

| Direction | Lost number: direct | Lost number: pivot | Pivot loss at step 1 (→ English) / step 2 (English →) | Short output (< 0.5 × source chars): direct / pivot |
| --- | ---: | ---: | --- | --- |
| AZ→TR | 9 | **18** | 11 / 7 | 4 / **13** |
| TR→AZ | 16 | **22** | 10 / 12 | 15 / **23** |

- Lost number uses the same definition as `SCORES.md` (digits or spelled-out numbers): AZ→TR pivot loses a number twice as often as direct, and 11 of 18 losses are already visible in the saved English string.
- Omissions behind lost numbers: `0024` drops the second sentence with "26 nominations" (AZ→TR direct; TR→AZ both routes, pivot at step 2); `0008` AZ→TR pivot drops "2013" and the jury's funding refusal although the English step still has them (step-2 error).
- Short outputs are a coarser omission signal; pivot produces more of them in both directions.
- Examples with source, English pivot and output for each flag: `results/p4/error_audit/ERROR_AUDIT.md`.

**Chart:** `results/p4/reduced_eval/charts/04_route_preference_and_number_loss.png`

---

## 4. Mathematical Scalability Projections & Simulated Scenarios

**Measured Telemetry Anchor (NOT simulated):** Prior continuous production run on `gemma-4-26b-a4b-it` (Free Tier) completed `58` valid Round 1 judgments across `113` API attempts (`49` HTTP 503 errors = `43.36%` attempt error rate; `1.9483` attempts/judgment) in `827.24` seconds (`4.207` judgments/min; `14.26` s/judgment; median successful call latency `5.59s`, mean `7.73s`, p90 `15.09s`; mean `822.1` input / `120.9` output tokens in R1; weighted 3-round mean `851.4` input / `120.9` output tokens; **\$0.00 cost**).

All rows below are **mathematical extrapolations or simulated scenarios — NOT executed benchmarks** (full details in `results/p4/reduced_eval/SCALABILITY_PROJECTIONS.md`):

| Scale (Examples → 3-Round Judgments) | Projected Valid Tokens (In / Out) | Optimistic *(Simulated: 5% 503, 11.5 j/m)* | Observed *(Projected: 43.4% 503, 4.21 j/m)* | Pessimistic *(Simulated: 60% 503, 2.0 j/m)* | Gemma Free Cost | Counterfactual Paid `gemini-3.5-flash-lite` (Std / Batch) |
| --- | --- | --- | --- | --- | ---: | --- |
| **20 ex. → 60 j.** *(Reduced PoC)* | 51.1K / 7.3K | 0.09 h (64 att.) | **0.24 h (117 att.)** | 0.50 h (150 att.) | \$0.00 | \$0.034 / \$0.017 |
| **100 ex. → 300 j.** *(1-dir Calib.)* | 255.4K / 36.3K | 0.43 h (316 att.) | **1.19 h (585 att.)** | 2.50 h (750 att.) | \$0.00 | \$0.167 / \$0.084 |
| **500 ex. → 1,500 j.** *(Half Dir.)* | 1.28M / 181.3K | 2.17 h (1,579 att.) | **5.94 h (2,923 att.)** | 12.50 h (3,750 att.) | \$0.00 | \$0.836 / \$0.418 |
| **1,012 ex. → 3,036 j.** *(1 Full Dir.)* | 2.58M / 367.0K | 4.40 h (3,196 att.) | **12.03 h (5,916 att.)** | 25.30 h (7,590 att.) | \$0.00 | \$1.693 / \$0.847 |
| **2,024 ex. → 6,072 j.** *(Both Full Dirs.)* | 5.17M / 734.0K | 8.80 h (6,392 att.) | **24.05 h (11,831 att.)** | 50.60 h (15,180 att., **2 days**) | \$0.00 | \$3.386 / \$1.693 |

**Engineering Implication:** While Free-Tier Gemma (`14,400 RPD`) has zero dollar cost, sustained HTTP 503 contention (`43.36%`) makes a full `6,072`-judgment run take **~24.05 continuous hours** at observed throughput (and `50.6` hours / `2` quota days under peak congestion), justifying both our resumable content-addressed cache + 503 circuit breaker and the reduced-scope PoC decision. In contrast, the same full `6,072`-judgment workload on paid `gemini-3.5-flash-lite` Batch API would cost approximately **\$1.69** (counterfactual estimate only; billing not activated).

**Chart:** `results/p4/reduced_eval/charts/03_scalability_projections.png`

---

## 5. Statistical & Methodological Limitations

1. **Small Reduced-Scope Sample Size (`n = 10` / direction):** Exact Clopper-Pearson 95% confidence intervals are wide (`8/10 = 80.0%` → `[44.4%, 97.5%]`; `6/8 = 75.0%` → `[34.9%, 96.8%]`). These figures validate the end-to-end judging/audit pipeline and demonstrate concrete failure modes (position bias, zero-tie overconfidence), **not** population-level statistical significance over the `1,012`-item FLORES-200 `devtest` set.
2. **Incomplete Coverage & Non-Random Missingness (`8 / 60 = 13.3%` missing):** Six failures were server-side HTTP 503 / circuit-breaker stops (likely independent of content), but two `tur_azj` failures (`0031` R2 and `0077` R3) were JSON truncation errors under `maxOutputTokens = 256`, which selectively affects items eliciting longer explanations. Furthermore, both `tur_azj` R1 ↔ R2 conflict items happened to miss Round 3, illustrating why pairwise matched denominators must be reported alongside complete 3-round counts.
3. **Route Decoding Is Post-Hoc and Small-Sample:** A/B slots were decoded to direct/pivot only after all judgments were recorded (Section 3b). With n = 7–10 per round, the route preferences are illustrative; in TR→AZ the route verdict flips with the slot order.
4. **Zero-Tie / Zero-Review Calibration:** `gemma-4-26b-a4b-it` returned `0 / 52` `tie` or `review` decisions, even when its own rationales stated both translations preserved meaning equally. Future prompt iterations (after freezing this experiment) or higher-capacity/council judges should explicitly penalize spurious tie-breaking.
5. **Single Judge Model & Non-Blind Reference Labels:** Only `gemma-4-26b-a4b-it` was run on the reduced subset (plus `gemini-3.5-flash-lite` on the 3-item dev pilot). The κ in Section 3 compares the judge with a non-blind team review (route labels and reference visible); a blind, independent bilingual human calibration was not collected.

---

## 6. Presentation Asset Index (Ready for P4-05)

- **Main Summary Report:** `results/p4/reduced_eval/FINAL_REPORT.md`
- **Scalability Analysis:** `results/p4/reduced_eval/SCALABILITY_PROJECTIONS.md` & `scalability_projections.json`
- **Matched Metrics JSON:** `results/p4/reduced_eval/analysis/matched_summary.json`
- **Per-Direction 3-Round Analyses:**
  - `results/p4/reduced_eval/analysis/azj_tur/ANALYSIS.md`
  - `results/p4/reduced_eval/analysis/tur_azj/ANALYSIS.md`
- **Blind Bilingual Conflict Review Workbooks:**
  - `results/p4/reduced_eval/analysis/azj_tur/conflict_review_all_available.xlsx` (2 flagged items)
  - `results/p4/reduced_eval/analysis/tur_azj/conflict_review_all_available.xlsx` (2 flagged items)
- **P4-06 Error Audit:** `results/p4/error_audit/ERROR_AUDIT.md` (route-decoded judgments, conflict dossier, automatic error screen)
- **Presentation Charts (200 DPI PNG):**
  - `results/p4/reduced_eval/charts/01_full_dataset_automatic_metrics.png`
  - `results/p4/reduced_eval/charts/02_reduced_judge_coverage_and_consistency.png`
  - `results/p4/reduced_eval/charts/03_scalability_projections.png`
  - `results/p4/reduced_eval/charts/04_route_preference_and_number_loss.png` (P4-06; regenerate with `generate_chart_04.py`, needs matplotlib)
