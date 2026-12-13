# Three-Round Judge Evaluation Analysis (azj_tur)

> **CALIBRATION SUBSET FALLBACK (7 / 1012 frozen `devtest` items).** Subset result only — report explicitly alongside coverage and do not conflate with full-population evaluation.
- **Examples:** 7
- **Output kind:** `llm_judge`
- **Round 3 alignment:** `same`
- **Normalization:** Round 1 preserved; Round 2 A<->B swapped back to Round 1 order; Round 3 aligned per verified packet text; tie and review preserved.

## Normalized Decision Distributions (Round 1 Candidate Order)

| Round | A | B | tie | review |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 6 | 1 | 0 | 0 |
| Round 2 | 4 | 3 | 0 | 0 |
| Round 3 | 6 | 1 | 0 | 0 |

## Round 1 vs Round 2 Order Consistency & Position Bias

- **All 4 categories agreement:** 5 / 7 (0.7143)
- **Resolved (excluding `review`):** 5 / 7 (coverage 1.0, rate 0.7143)
- **Decisive A/B only:** 5 / 7 (coverage 1.0, rate 0.7143; decisive A/B reversals: 2)
- **Transitions:** tie transitions = 0, review transitions = 0
- **Position bias indicators:** mean raw first-slot (A) rate = 0.6429, mean raw second-slot (B) rate = 0.3571; always-slot-A reversals = 2, always-slot-B reversals = 0

> **Methodological caveat:** Order consistency alone does not prove a judge is unbiased or semantically correct; human calibration (Cohen's kappa) and bilingual conflict review are still required.

## Reference-Induced Changes (Round 3 vs Blind Rounds)

- **Round 1 -> Round 3 changes:** 0 / 7 (0.0) (decisive A/B flips: 0, tie transitions: 0, review transitions: 0)
- **Round 2 -> Round 3 changes:** 2 / 7 (0.2857) (decisive A/B flips: 2, tie transitions: 0, review transitions: 0)
- **Round 3 changed after blind consensus (non-review):** 0 / 7 (0.0)
- **Three-round unanimous agreement:** 5 / 7 (0.7143) [non-review: 5, unanimous review: 0]

## Conflicts Flagged for Independent Bilingual Review

- **Total flagged items:** 2 / 7 (0.2857)
- **Cross-round disagreements:** 2
- **Items containing explicit `review`:** 0
- **By conflict type:** `{"decisive_ab_reversal_r1_r2": 2, "reference_decisive_ab_flip": 2}`

Artifacts: `conflicts.jsonl` (analyst-only), `conflict_summary.json`, `conflict_review.xlsx` (blind human review), `consistency_metrics.json`.
