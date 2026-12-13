# Beyond the BLEU floor

Frozen FLORES-200 devtest (1,012 items), NLLB-200-distilled-600M, beam 4. BLEU is the floor; the judge decides. `lost_number_%`: items where a number in digits from the source is missing.

## azj → tur

| Subset | Route | n | BLEU | chrF | chrF++ | lost_number_% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| test | direct | 1012 | 12.87 | 46.74 | 42.38 | 0.89 |
| test | pivot | 1012 | 12.63 | 46.29 | 41.93 | 1.78 |
| calibration | direct | 100 | 14.55 | 48.14 | 44.0 | 0.0 |
| calibration | pivot | 100 | 13.77 | 47.67 | 43.39 | 4.0 |
| source 1-15 words | direct | 341 | 11.68 | 46.21 | 41.71 | 0.59 |
| source 1-15 words | pivot | 341 | 12.55 | 46.61 | 42.18 | 1.47 |
| source 16-25 words | direct | 506 | 13.36 | 46.56 | 42.34 | 0.79 |
| source 16-25 words | pivot | 506 | 12.86 | 46.16 | 41.92 | 1.78 |
| source 26+ words | direct | 165 | 12.47 | 47.62 | 43.09 | 1.82 |
| source 26+ words | pivot | 165 | 12.25 | 46.28 | 41.73 | 2.42 |
| test | pivot step 1 (English vs FLORES English) | 1012 | 23.1 | 52.95 | 50.55 | 1.19 |

- direct - pivot (BLEU, paired bootstrap): Δ = +0.24, p(first not better) = 0.24
- direct - pivot (chrF++, paired bootstrap): Δ = +0.45, p(first not better) = 0.046

- Pivot loses by more than 5 chrF++ on 251 items, direct on 216. Mean step-1 English chrF++: 50.42 overall, 47.54 where the pivot loses.
