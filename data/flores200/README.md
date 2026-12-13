# Frozen FLORES-200 inputs

Source: the original FLORES-200 archive linked from the
[official README](https://github.com/facebookresearch/flores/blob/main/flores200/README.md):
<https://tinyurl.com/flores200dataset> (redirects to Meta's download server).
License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Attribution: NLLB Team et al., *No Language Left Behind: Scaling Human-Centered
Machine Translation*, 2022. This is FLORES-200, not the later FLORES+ release.

`azj_tur_devtest.jsonl` contains all 1,012 aligned `azj_Latn` source and
`tur_Latn` reference rows in original order, with split-qualified, one-based
line IDs. These IDs are project IDs; no claim is made that they are the
upstream metadata IDs. The manifest records original text-file SHA256 hashes,
the JSONL SHA256 hash, and the UTC freeze timestamp. It was saved before
running any NLLB generation in this pilot. Generation and metric smoke tests
use separate `dev` examples; these do not replace or filter the test set.

Alignment follows the archive's README: each language file and metadata file
uses the same sentence order. This checks file counts and positional pairing;
it does not independently establish semantic correctness of each reference.

## Additions for both directions, traps and pivot diagnosis (Member 1)

`build_p4_data.py` adds files from the same archive with the same `freeze` function and ID scheme,
after checking that the archive's `azj_Latn` and `tur_Latn` devtest files have the hashes recorded in
`azj_tur_devtest.jsonl.manifest.jsonl`. It never overwrites a file.

| File | Use |
| --- | --- |
| `tur_azj_devtest.jsonl` | reverse direction (bonus): the exact mirror of the frozen forward test set, same IDs |
| `azj_tur_dev.jsonl`, `tur_azj_dev.jsonl` | full dev sets; only for traps and tuning, never for test results |
| `eng_devtest.jsonl` | FLORES English of every test ID, to check the generated pivot English (step 1) against; never a judge input |
| `traps_azj_tur.jsonl`, `traps_tur_azj.jsonl` | rule-based meaning-error traps (number, negation, antonym, omission) on the target side of dev items, at most 150 per type |
| `traps_check.xlsx` | every trap with `meaning_changed` / `grammatical` columns for the team's manual check; a trap is ground truth only after a speaker marks `meaning_changed = Y` |
| `traps_check_ai_sample.xlsx` | AI-assisted pre-check of 80 traps (10 per type and direction), confirmed row by row by a team member (Berk Ötün, 13 Dec): meaning changed 80/80, grammatical 77/80 (rows 24, 32, 76 ungrammatical). The AI suggestions were visible during the check, so this is a confirmation, not an independent annotation; `what_changed` shows each edit |
| `p4_data_stats.json` | trap counts and file hashes |

```sh
python -m data.flores200.build_p4_data --flores-dir PATH/flores200_dataset
# or let it download the official archive:
python -m data.flores200.build_p4_data --download-to ../flores-cache
# rebuild only the traps from the committed dev files after a rule change:
python -m data.flores200.build_p4_data --traps-only
```

The trap rules were revised once after a look at the first output (suffix after a changed number,
negation next to *hiç/heç*, *yok etmek*, contrastive *X yox, Y*, omissions that cut a sentence);
the current files come from the revised rules in `traps.py`.

The calibration IDs are direction-independent and were frozen before any output, so the same 100
IDs serve the reverse direction. The bilingual review sheet is in `data/calibration/`.
