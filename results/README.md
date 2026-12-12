# results

The tables below are from the Turkish → English Tatoeba pilot. The [North Azerbaijani → Turkish Project 4 experiment](../README.md) is planned and has no results yet.

Owners: Member 4, Member 5

## Available evaluation results

- [E1 normal quality](e1_normal_quality.csv) reports BLEU, chrF and reference COMET
  for first-beam and CometKiwi on 31,688 examples. The reference-aware chrF oracle
  is retained as a diagnostic row.
- [E1 trap comparison](e1_trap_comparison.csv) reports 2 trap selections for each
  method among 28 original lists that contained the trap. On the augmented lists,
  CometKiwi selected the trap 49 times out of 1,800, including 47 traps added
  during preparation. The augmented condition has no first-beam comparison.
- [E2 pair accuracy](e2_pair_accuracy.csv) reports 1,736 correct choices out of
  1,800 (96.44%) for CometKiwi. The [team checklist](../src/eval/README.md#team-checklist-for-laya-and-jev)
  covers the remaining Laya/Jev runs and reports.

The Colab runs used `Unbabel/wmt22-cometkiwi-da` for selection and
`Unbabel/wmt22-comet-da` for reference scoring. The commands and input/output
contracts are in the [evaluation guide](../src/eval/README.md).

The run archive `judges-table-eval-results.zip` contains the raw score files
named in the evaluation guide. Its SHA-256 is
`441c8cf816d585540d4f5fc7c6c3674cbd34ae4d4a2975a51d189b6e722a632b`.
Use the raw selections to regenerate the E1 trap table with both candidate
conditions. The trap CSV inside that archive predates this correction.
