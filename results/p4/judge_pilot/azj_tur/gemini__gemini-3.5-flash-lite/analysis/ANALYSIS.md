# Three-Round Judge Evaluation Analysis (azj_tur_pilot)

> **DEVELOPMENT PILOT RESULT (FLORES `dev` split).** Diagnostic verification only; not a held-out `devtest` evaluation result.
- **Examples:** 3
- **Output kind:** `llm_judge`
- **Round 3 alignment:** `same`
- **Normalization:** Round 1 preserved; Round 2 A<->B swapped back to Round 1 order; Round 3 aligned per verified packet text; tie and review preserved.

## Normalized Decision Distributions (Round 1 Candidate Order)

| Round | A | B | tie | review |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 1 | 2 | 0 | 0 |
| Round 2 | 0 | 3 | 0 | 0 |
| Round 3 | 1 | 2 | 0 | 0 |

## Round 1 vs Round 2 Order Consistency & Position Bias

- **All 4 categories agreement:** 2 / 3 (0.6667)
- **Resolved (excluding `review`):** 2 / 3 (coverage 1.0, rate 0.6667)
- **Decisive A/B only:** 2 / 3 (coverage 1.0, rate 0.6667; decisive A/B reversals: 1)
- **Transitions:** tie transitions = 0, review transitions = 0
- **Position bias indicators:** mean raw first-slot (A) rate = 0.6667, mean raw second-slot (B) rate = 0.3333; always-slot-A reversals = 1, always-slot-B reversals = 0

> **Methodological caveat:** Order consistency alone does not prove a judge is unbiased or semantically correct; human calibration (Cohen's kappa) and bilingual conflict review are still required.

## Reference-Induced Changes (Round 3 vs Blind Rounds)

- **Round 1 -> Round 3 changes:** 0 / 3 (0.0) (decisive A/B flips: 0, tie transitions: 0, review transitions: 0)
- **Round 2 -> Round 3 changes:** 1 / 3 (0.3333) (decisive A/B flips: 1, tie transitions: 0, review transitions: 0)
- **Round 3 changed after blind consensus (non-review):** 0 / 3 (0.0)
- **Three-round unanimous agreement:** 2 / 3 (0.6667) [non-review: 2, unanimous review: 0]

## Conflicts Flagged for Independent Bilingual Review

- **Total flagged items:** 1 / 3 (0.3333)
- **Cross-round disagreements:** 1
- **Items containing explicit `review`:** 0
- **By conflict type:** `{"decisive_ab_reversal_r1_r2": 1, "reference_decisive_ab_flip": 1}`

Artifacts: `conflicts.jsonl` (analyst-only), `conflict_summary.json`, `conflict_review.xlsx` (blind human review), `consistency_metrics.json`.
