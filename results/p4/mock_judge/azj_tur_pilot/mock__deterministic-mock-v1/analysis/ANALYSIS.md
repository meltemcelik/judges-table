# Three-Round Judge Evaluation Analysis (azj_tur)

> **SYNTHETIC / MOCK OUTPUT — SOFTWARE CHECK ONLY.** Do not report as real LLM judge quality.
- **Examples:** 3
- **Output kind:** `synthetic_mock`
- **Round 3 alignment:** `same`
- **Normalization:** Round 1 preserved; Round 2 A<->B swapped back to Round 1 order; Round 3 aligned per verified packet text; tie and review preserved.

## Normalized Decision Distributions (Round 1 Candidate Order)

| Round | A | B | tie | review |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 2 | 0 | 1 | 0 |
| Round 2 | 0 | 0 | 1 | 2 |
| Round 3 | 0 | 1 | 2 | 0 |

## Round 1 vs Round 2 Order Consistency & Position Bias

- **All 4 categories agreement:** 0 / 3 (0.0)
- **Resolved (excluding `review`):** 0 / 1 (coverage 0.3333, rate 0.0)
- **Decisive A/B only:** 0 / 0 (coverage 0.0, rate None; decisive A/B reversals: 0)
- **Transitions:** tie transitions = 1, review transitions = 2
- **Position bias indicators:** mean raw first-slot (A) rate = 0.3333, mean raw second-slot (B) rate = 0.0; always-slot-A reversals = 0, always-slot-B reversals = 0

> **Methodological caveat:** Order consistency alone does not prove a judge is unbiased or semantically correct; human calibration (Cohen's kappa) and bilingual conflict review are still required.

## Reference-Induced Changes (Round 3 vs Blind Rounds)

- **Round 1 -> Round 3 changes:** 2 / 3 (0.6667) (decisive A/B flips: 1, tie transitions: 1, review transitions: 0)
- **Round 2 -> Round 3 changes:** 3 / 3 (1.0) (decisive A/B flips: 0, tie transitions: 1, review transitions: 2)
- **Round 3 changed after blind consensus (non-review):** 0 / 3 (0.0)
- **Three-round unanimous agreement:** 0 / 3 (0.0) [non-review: 0, unanimous review: 0]

## Conflicts Flagged for Independent Bilingual Review

- **Total flagged items:** 3 / 3 (1.0)
- **Cross-round disagreements:** 3
- **Items containing explicit `review`:** 2
- **By conflict type:** `{"explicit_review_flag": 2, "reference_decisive_ab_flip": 1, "review_transition": 2, "tie_transition": 2}`

Artifacts: `conflicts.jsonl` (analyst-only), `conflict_summary.json`, `conflict_review.xlsx` (blind human review), `consistency_metrics.json`.
