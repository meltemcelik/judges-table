# Offline demo (≈3 minutes, zero API calls)

Everything below runs locally from the repository root with the project venv. No API key, no network.
Demo outputs go to `demo/out/` (git-ignored).

```sh
rm -rf demo/out
```

## 1. Stateless judge with a content-addressed cache

Run the three judge rounds on the 3-item dev pilot with the deterministic **mock** provider
(clearly labelled `SYNTHETIC MOCK JUDGMENT`; it only exercises the pipeline):

```sh
.venv/bin/python -m src.deciders --judge-dir results/p4/overnight_2026-12-13/pilot/judge \
  --direction azj_tur_pilot --provider mock \
  --out-dir demo/out/mock_judge --cache-dir demo/out/mock_cache
```

Replay into a fresh output directory with the same cache: every answer comes from the cache.

```sh
.venv/bin/python -m src.deciders --judge-dir results/p4/overnight_2026-12-13/pilot/judge \
  --direction azj_tur_pilot --provider mock \
  --out-dir demo/out/mock_judge_replay --cache-dir demo/out/mock_cache

.venv/bin/python -c "import json
for r in (1, 2, 3):
    a = json.load(open(f'demo/out/mock_judge/round{r}/run_summary.json'))
    b = json.load(open(f'demo/out/mock_judge_replay/round{r}/run_summary.json'))
    print(f'round {r}: first run provider_calls={a[\"provider_calls\"]}, replay provider_calls={b[\"provider_calls\"]} cache_hits={b[\"cache_hits\"]}')"
```

Expected: `provider_calls=3` on the first run, `provider_calls=0 cache_hits=3` on the replay.
The same cache made the real Gemma runs resumable after HTTP 503 failures.

## 2. Three-round swap analysis

Round 2 swaps A and B, Round 3 adds the reference. The analyzer maps every round back to Round-1
order and flags conflicts:

```sh
.venv/bin/python -m src.eval.analyze_judge_rounds analyze --direction azj_tur_pilot \
  --judge-dir results/p4/overnight_2026-12-13/pilot/judge \
  --answers-root demo/out/mock_judge --out-dir demo/out/mock_analysis --allow-synthetic
```

Outputs: `ANALYSIS.md`, `consistency_metrics.json`, `conflicts.jsonl` and a blind `conflict_review.xlsx`
(no judge choices or route labels) for a bilingual reviewer.

## 3. A real position-bias conflict (Gemma, TR→AZ `0077`)

```sh
.venv/bin/python -c "import json
dossier = json.load(open('results/p4/error_audit/conflict_dossier.json'))
item = next(c for c in dossier['tur_azj'] if c['id'].endswith('0077'))
print('routes:', item['judge_routes'])
for rnd, reason in item['judge_reasons'].items():
    print(rnd, '->', reason[:220])"
```

Round 1 calls `Tongan hakimiyyətinin` "slightly unnatural"; after the swap, Round 2 calls the same phrase
"more idiomatic" and picks the other route.

## 4. Error audit and calibration, recomputed offline

```sh
.venv/bin/python src/eval/error_audit.py --out demo/out/error_audit
.venv/bin/python data/calibration/kappa.py --direction azj_tur \
  --human data/calibration/team_review/review_azj_tur_team.xlsx \
  --judge results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --round1 results/p4/overnight_2026-12-13/full/judge/round1.jsonl \
  --ids results/p4/reduced_eval/matched_ids/azj_tur_r1_10.jsonl --allow-human-superset \
  --out demo/out/kappa_azj_tur
```

The error audit decodes judge choices to direct/pivot and screens all 1,012 items per direction for
lost numbers (and whether the pivot lost them in the English step). `kappa.py` prints the primary
resolved three-category κ (`review` excluded, coverage reported) and the supplementary four-category κ.
The team review used here is non-blind (route labels and reference visible); see
`data/calibration/team_review/README.md`.
