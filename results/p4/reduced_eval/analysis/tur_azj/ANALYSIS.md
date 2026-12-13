# Three-Round Judge Evaluation Analysis (tur_azj)

> **CALIBRATION SUBSET FALLBACK (5 / 1012 frozen `devtest` items).** Subset result only — report explicitly alongside coverage and do not conflate with full-population evaluation.
- **Examples:** 5
- **Output kind:** `llm_judge`
- **Round 3 alignment:** `same`
- **Normalization:** Round 1 preserved; Round 2 A<->B swapped back to Round 1 order; Round 3 aligned per verified packet text; tie and review preserved.

## Normalized Decision Distributions (Round 1 Candidate Order)

| Round | A | B | tie | review |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 3 | 2 | 0 | 0 |
| Round 2 | 3 | 2 | 0 | 0 |
| Round 3 | 3 | 2 | 0 | 0 |

## Round 1 vs Round 2 Order Consistency & Position Bias

- **All 4 categories agreement:** 5 / 5 (1.0)
- **Resolved (excluding `review`):** 5 / 5 (coverage 1.0, rate 1.0)
- **Decisive A/B only:** 5 / 5 (coverage 1.0, rate 1.0; decisive A/B reversals: 0)
- **Transitions:** tie transitions = 0, review transitions = 0
- **Position bias indicators:** mean raw first-slot (A) rate = 0.5, mean raw second-slot (B) rate = 0.5; always-slot-A reversals = 0, always-slot-B reversals = 0

> **Methodological caveat:** Order consistency alone does not prove a judge is unbiased or semantically correct; human calibration (Cohen's kappa) and bilingual conflict review are still required.

## Reference-Induced Changes (Round 3 vs Blind Rounds)

- **Round 1 -> Round 3 changes:** 0 / 5 (0.0) (decisive A/B flips: 0, tie transitions: 0, review transitions: 0)
- **Round 2 -> Round 3 changes:** 0 / 5 (0.0) (decisive A/B flips: 0, tie transitions: 0, review transitions: 0)
- **Round 3 changed after blind consensus (non-review):** 0 / 5 (0.0)
- **Three-round unanimous agreement:** 5 / 5 (1.0) [non-review: 5, unanimous review: 0]

## Conflicts Flagged for Independent Bilingual Review

- **Total flagged items:** 0 / 5 (0.0)
- **Cross-round disagreements:** 0
- **Items containing explicit `review`:** 0
- **By conflict type:** `{}`

Artifacts: `conflicts.jsonl` (analyst-only), `conflict_summary.json`, `conflict_review.xlsx` (blind human review), `consistency_metrics.json`.
