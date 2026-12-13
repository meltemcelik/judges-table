# src/translate (Member 2, Project 4)

The forward baseline (North Azerbaijani → Turkish, direct and English pivot) is produced by
`src/eval/run_overnight.py`. This folder adds, under exactly the same procedure (checkpoint revision
`f8d333a…`, four beams, seed 20261212, one sentence per call, no truncation, length-cap warnings):

| File | What it does |
| --- | --- |
| `nllb.py` | the shared NLLB generator, with the language pair (and an optional adapter) as arguments |
| `reverse_routes.py` | **bonus, both directions:** Turkish → Azerbaijani direct and pivot on the frozen mirror test set `data/flores200/tur_azj_devtest.jsonl`; resumable; metrics, blinded judge packets (rounds 1–3, private key) and audit requests with Azerbaijani-target instructions. With `--adapter` it adds the adapter's direct translation in a separate run directory |
| `beyond_bleu.py` | the BLEU floor and beyond: BLEU (same signature as `src/eval`), spBLEU, chrF, chrF++, optional COMET, paired bootstrap, length buckets, the calibration items, pivot step 1 against the FLORES English, and **lost numbers** (a digit number of the source missing from the output, also when spelled out) |
| `finetune_tagged.py` | **bonus, own tagged model:** a LoRA adapter on the frozen checkpoint, trained on OPUS Azerbaijani–Turkish data with NLLB's tags in both directions; every pair matching a FLORES dev/devtest sentence is removed; model selection on FLORES dev only |
| `cross_group_test.py` | **bonus, cross-group test:** checks any group can run on its own pair without knowing the languages (lost numbers, too short / too long, loops, untranslated copies) for both routes |
| `colab_p4_member2.ipynb` | the whole run on a Colab T4 |
| `../../tests/test_translate_p4.py` | routes, resume, blind packets, number matching, analysis, cross-group report, training-data decontamination (fake translator, no download) |

## First results on the forward direction

`beyond_bleu.py` and `cross_group_test.py` were run on `results/p4/overnight_2026-12-13/full/translations.jsonl` (outputs in `results/p4/beyond_bleu/` and `results/p4/cross_group/azj_tur/`; the Colab run replaces them with both directions). spBLEU needs one download and is added by the Colab run:

| | Direct | Pivot |
| --- | ---: | ---: |
| BLEU / chrF++ | 12.87 / 42.38 | 12.63 / 41.93 |
| Paired bootstrap, direct − pivot | BLEU +0.24 (p = 0.24), chrF++ +0.45 (p = 0.046) | |
| Items losing a digit number of the source (1,012) | 9 | 18 |
| Outputs shorter than half the reference | 3 | 11 |
| Repetition loops | 3 | 0 |

The pivot drops a source number twice as often, and 11 of its 18 losses already happen in the
English step (for example the year 2013 and a "25-minute" meeting disappear in English). The direct
route's 3 loops are the length-capped items listed in `generation_warnings.jsonl`. Number matching
is a heuristic: a clock time rewritten as "10 p.m." counts as lost, and spelled-out ordinals are not
matched.

## Run

```sh
# Colab: open colab_p4_member2.ipynb on a T4 and run the cells in order, or:
python -m src.translate.reverse_routes --device cuda
python -m src.translate.finetune_tagged --out /content/runs/lora_az_tr
python -m src.translate.beyond_bleu --run azj_tur=results/p4/overnight_2026-12-13/full/translations.jsonl \
    --run tur_azj=results/p4/reverse_tur_azj/translations.jsonl
python -m src.translate.cross_group_test --src arb_Arab --tgt ind_Latn --limit 100
```

The private A/B key of the reverse judge packets (`PRIVATE_route_key.jsonl`) is ignored by Git and
must stay with the analyst.
