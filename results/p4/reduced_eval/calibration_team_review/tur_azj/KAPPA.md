# Judge Calibration (tur_azj): Bilingual Reviewer vs LLM Judge (Round 1)

> **Review protocol — team review (Nila et al.), non-blind:** route labels (direct/pivot) and the reference translation were visible to the reviewers. This is not a blind, independent human calibration; interpret agreement with the judge accordingly.

> **REDUCED SUBSET CALIBRATION (9 items evaluated from larger human workbook).** Small sample size yields wide confidence intervals for Cohen's kappa; interpret as proof-of-concept diagnostics only.
9 calibration items frozen before any model output. Primary (frozen manifest policy): resolved 3-category (A, B, tie) in Round-1 A/B space; tie is a category, review is unresolved and excluded from the kappa denominator with coverage reported. Supplementary: 4-category (A, B, tie, review) over all items and decisive A/B-only, each with explicit sample coverage. Undefined kappa (empty or p_e == 1) is null.

## Primary Result — Resolved Three-Category Agreement (`A`, `B`, `tie`; `review` excluded)

| Comparison | Resolved Items (Coverage) | Unresolved `review` | Observed Agreement | Cohen's Kappa |
| --- | ---: | ---: | ---: | --- |
| Nila vs judge | 8 / 9 (0.8889) | 1 | 0.375 | 0.0698 |

## Supplementary Results (Explicit Coverage — Do Not Replace Primary Result)

| Comparison | Four-Category (all items) | Four-Category κ | Decisive A/B-Only | Decisive A/B κ |
| --- | ---: | --- | ---: | --- |
| Nila vs judge | 9 / 9 (1.0) | 0.0526 | 5 / 9 (0.5556) | 0.1667 |

## Artifacts

- `kappa.json`: full structured metrics, category distributions, and confusion matrices
- `confusion_matrix.csv`: tabular confusion matrices for all scopes
- `disagreements.jsonl`: 6 item-level human-vs-judge disagreements to inspect before reporting
