# Completed real NLLB baseline

Both routes were generated on the same frozen 1,012 FLORES-200 devtest IDs.
The checkpoint revision, four-beam settings, versions and row timestamps are recorded.

| Route | Corpus BLEU | chrF2 |
| --- | ---: | ---: |
| direct | 12.87 | 46.74 |
| pivot | 12.63 | 46.29 |

The English pivot intermediate is saved. Metric signatures are in full/metrics.jsonl.
Judge and error-audit inputs are prepared, but no judge decisions, human calibration,
or Cohen's kappa results are claimed. Private A/B route keys remain local.
The three-item dev pilot is a technical check, not a test-quality estimate.
Older TR-to-EN and synthetic smoke results are separate experiments.

Length-limit warnings: 2 translation legs. These outputs remain in
the scored corpus with identical decoding settings; no test items were dropped.
See full/generation_warnings.jsonl for IDs. The run resumed after item 647
because a model repetition initially triggered an overly strict stop condition.
Earlier successfully saved rows passed that stop condition; their token counts
were not recorded. Later rows include per-leg generation diagnostics.
