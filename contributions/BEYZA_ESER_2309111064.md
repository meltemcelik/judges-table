# Individual contribution — Beyza Eser

- **Student name:** Beyza Eser
- **GitHub account:** BEYZAESER22
- **Project role:** Translation Evaluation (E1 and E2)

## Scope of my work

I worked on the part of the project that evaluates translations after beam
search. I checked the first-beam baseline, ran CometKiwi in Colab to score and
select candidates, and ran reference COMET to evaluate the selected translations
on the normal test set.

## Evaluation and results

- **E1 normal test.** I compared first-beam and CometKiwi on the same 31,688
  sources. BLEU went from 47.04 to 48.50, chrF from 62.26 to 64.50, and mean
  reference COMET from 0.8551 to 0.8876. The
  [quality table](../results/e1_normal_quality.csv) includes paired bootstrap
  results.
- **E1 trap test.** I examined what the exact-match counts measure and checked
  how case and punctuation normalization affected the first-beam count. I
  raised the comparability issue when CometKiwi could choose a trap added to
  its list. In the [updated comparison](../results/e1_trap_comparison.csv),
  both methods picked a trap on 2 of the 28 original lists containing one.
  CometKiwi picked 49 traps across 1,800 augmented lists, including 47 added
  traps. I also reviewed [first-beam examples](../results/e1_first_beam_examples.md)
  with valid paraphrases, translation errors, and a questionable trap label.
- **E2 pair test.** I ran CometKiwi on the prepared good/bad pairs. It chose the
  labelled good translation on 1,736 of 1,800 pairs (96.44%). Number errors
  accounted for 46 of its 64 wrong choices. The results are in the
  [pair accuracy table](../results/e2_pair_accuracy.csv).

## Evaluation tooling

With Codex support, I prepared the E1 trap inputs and first-beam reports in
[`prepare_e1_traps.py`](../src/eval/prepare_e1_traps.py), the Colab scoring entry
point in [`score_comet.py`](../src/eval/score_comet.py), and the evaluation
scripts [`evaluate_e1.py`](../src/eval/evaluate_e1.py) and
[`evaluate_e2.py`](../src/eval/evaluate_e2.py). The E2 script also prepares
inputs and evaluates model outputs for the team's pending audit runs.

## Handoff

The [evaluation guide](../src/eval/README.md) documents the commands and result
formats used to reproduce the tables. The remaining Laya and Jev selection and
error-audit runs, along with the combined reports, are on the
[team checklist](../src/eval/README.md#team-checklist-for-laya-and-jev).
