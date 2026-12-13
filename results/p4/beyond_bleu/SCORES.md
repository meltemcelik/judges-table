# Beyond the BLEU floor

Frozen FLORES-200 devtest (1,012 items), NLLB-200-distilled-600M, beam 4. BLEU is the floor; the judge decides. `lost_number_%`: items where a number in digits from the source is missing.

## azj → tur

| Subset | Route | n | BLEU | spBLEU | chrF | chrF++ | lost_number_% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test | direct | 1012 | 12.87 | 21.12 | 46.74 | 42.38 | 0.89 |
| test | pivot | 1012 | 12.63 | 20.93 | 46.29 | 41.93 | 1.78 |
| test | direct_adapter | 1012 | 12.12 | 20.64 | 47.02 | 42.45 | 0.89 |
| calibration | direct | 100 | 14.55 | 22.57 | 48.14 | 44.0 | 0.0 |
| calibration | pivot | 100 | 13.77 | 22.65 | 47.67 | 43.39 | 4.0 |
| calibration | direct_adapter | 100 | 12.6 | 21.82 | 48.23 | 43.64 | 1.0 |
| source 1-15 words | direct | 341 | 11.68 | 20.73 | 46.21 | 41.71 | 0.59 |
| source 1-15 words | pivot | 341 | 12.55 | 21.67 | 46.61 | 42.18 | 1.47 |
| source 1-15 words | direct_adapter | 341 | 11.01 | 20.69 | 46.62 | 41.92 | 0.59 |
| source 16-25 words | direct | 506 | 13.36 | 21.33 | 46.56 | 42.34 | 0.79 |
| source 16-25 words | pivot | 506 | 12.86 | 21.17 | 46.16 | 41.92 | 1.78 |
| source 16-25 words | direct_adapter | 506 | 12.4 | 20.82 | 46.9 | 42.45 | 0.79 |
| source 26+ words | direct | 165 | 12.47 | 20.84 | 47.62 | 43.09 | 1.82 |
| source 26+ words | pivot | 165 | 12.25 | 19.73 | 46.28 | 41.73 | 2.42 |
| source 26+ words | direct_adapter | 165 | 12.03 | 19.45 | 47.67 | 42.98 | 1.82 |
| test | pivot step 1 (English vs FLORES English) | 1012 | 23.1 | 27.01 | 52.95 | 50.55 | 1.19 |

- direct - pivot (BLEU, paired bootstrap): Δ = +0.24, p(first not better) = 0.24
- direct - pivot (chrF++, paired bootstrap): Δ = +0.45, p(first not better) = 0.046
- direct_adapter - direct (BLEU, paired bootstrap): Δ = -0.75, p(first not better) = 0.995
- direct_adapter - direct (chrF++, paired bootstrap): Δ = +0.08, p(first not better) = 0.328

- Pivot loses by more than 5 chrF++ on 251 items, direct on 216. Mean step-1 English chrF++: 50.42 overall, 47.54 where the pivot loses.

## tur → azj

| Subset | Route | n | BLEU | spBLEU | chrF | chrF++ | lost_number_% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test | direct | 1012 | 11.05 | 19.04 | 42.83 | 38.63 | 1.58 |
| test | pivot | 1012 | 10.61 | 18.75 | 42.3 | 38.15 | 2.17 |
| test | direct_adapter | 1012 | 11.61 | 19.92 | 44.29 | 40.01 | 0.89 |
| calibration | direct | 100 | 11.41 | 18.65 | 42.84 | 38.86 | 4.0 |
| calibration | pivot | 100 | 10.14 | 17.72 | 42.35 | 38.21 | 3.0 |
| calibration | direct_adapter | 100 | 11.02 | 18.84 | 43.18 | 39.17 | 3.0 |
| source 1-15 words | direct | 437 | 10.86 | 19.37 | 42.76 | 38.54 | 1.37 |
| source 1-15 words | pivot | 437 | 10.89 | 19.42 | 42.76 | 38.52 | 1.14 |
| source 1-15 words | direct_adapter | 437 | 10.92 | 20.06 | 43.74 | 39.39 | 0.46 |
| source 16-25 words | direct | 477 | 10.81 | 18.69 | 42.27 | 38.11 | 1.05 |
| source 16-25 words | pivot | 477 | 10.26 | 18.19 | 41.45 | 37.41 | 2.31 |
| source 16-25 words | direct_adapter | 477 | 11.64 | 19.68 | 43.96 | 39.75 | 0.84 |
| source 26+ words | direct | 98 | 12.18 | 19.56 | 44.88 | 40.59 | 5.1 |
| source 26+ words | pivot | 98 | 11.27 | 19.34 | 44.27 | 39.9 | 6.12 |
| source 26+ words | direct_adapter | 98 | 12.73 | 20.48 | 46.54 | 42.16 | 3.06 |
| test | pivot step 1 (English vs FLORES English) | 1012 | 36.37 | 40.1 | 62.25 | 60.28 | 1.48 |

- direct - pivot (BLEU, paired bootstrap): Δ = +0.44, p(first not better) = 0.038
- direct - pivot (chrF++, paired bootstrap): Δ = +0.49, p(first not better) = 0.015
- direct_adapter - direct (BLEU, paired bootstrap): Δ = +0.56, p(first not better) = 0.013
- direct_adapter - direct (chrF++, paired bootstrap): Δ = +1.38, p(first not better) = 0.0

- Pivot loses by more than 5 chrF++ on 221 items, direct on 205. Mean step-1 English chrF++: 60.21 overall, 57.89 where the pivot loses.
