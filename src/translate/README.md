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

## Results (frozen FLORES-200 devtest, 1,012 items per direction)

Full tables: `results/p4/beyond_bleu/SCORES.md`; checks: `results/p4/cross_group/*/report.md`;
adapter training record: `results/p4/adapter/TRAIN_RECORD.json`; adapter weights: `results/p4/adapter/weights/`.

| | AZ → TR direct | AZ → TR pivot | AZ → TR adapter | TR → AZ direct | TR → AZ pivot | TR → AZ adapter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLEU | 12.87 | 12.63 | 12.12 | 11.05 | 10.61 | 11.61 |
| spBLEU | 21.12 | 20.93 | 20.64 | 19.04 | 18.75 | 19.92 |
| chrF++ | 42.38 | 41.93 | 42.45 | 38.63 | 38.15 | 40.01 |
| Items losing a digit number of the source | 9 | 18 | 9 | 16 | 22 | 9 |

Paired bootstrap (1,000 resamples), *p* = share of resamples where the first system is not better:

| Comparison | AZ → TR | TR → AZ |
| --- | --- | --- |
| direct − pivot, BLEU | +0.24 (p = 0.24) | +0.44 (p = 0.038) |
| direct − pivot, chrF++ | +0.45 (p = 0.046) | +0.49 (p = 0.015) |
| adapter − direct, BLEU | −0.75 (p = 0.995, worse) | +0.56 (p = 0.013) |
| adapter − direct, chrF++ | +0.08 (p = 0.33) | +1.38 (p < 0.001) |

**Findings.**
- The direct route is at least as good as the pivot in both directions and significantly better into
  Azerbaijani; into Turkish, BLEU cannot separate the routes (the reason the judge is needed).
- The pivot loses facts: a digit number of the source disappears more often through English
  (18 vs 9 items into Turkish, 22 vs 16 into Azerbaijani). Where the pivot loses by more than 5
  chrF++, its English step is below average (chrF++ 47.5 vs 50.4 and 57.9 vs 60.2 against the FLORES
  English), so many pivot errors start in step 1. Turkish → English is much easier for NLLB than
  Azerbaijani → English (step-1 BLEU 36.4 vs 23.1).
- The tagged adapter (LoRA r = 16, 1.39% of the parameters, 10,755 OPUS TED2020 pairs, 15 minutes on
  a T4, best step 1,000 of 1,345 on FLORES dev) helps where the base model is weaker: into
  Azerbaijani chrF++ +1.38 and fewer lost numbers (9 vs 16); into Turkish it gives no gain and a lower
  BLEU. Dev scores fell after step 1,000, a sign of over-fitting on the small, out-of-domain data.
- Cross-group test on the announcement's example pair (Arabic → Indonesian, first 100 devtest items):
  6 lost numbers on both routes, 4 of the pivot's already in the English step.

Number matching is a heuristic: a clock time rewritten as "10 p.m." counts as lost, and spelled-out
ordinals are not matched. Length-capped outputs stay in all scores (`generation_warnings.jsonl`).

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
