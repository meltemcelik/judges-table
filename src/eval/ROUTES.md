# North Azerbaijani → Turkish evaluation

The frozen full test set is `data/flores200/azj_tur_devtest.jsonl` (1,012
rows). See its adjacent manifest and data README for provenance. Do not
change the ID set after inspecting outputs. A pilot uses the first three
`dev` rows, selected before generation; it is not a test-set quality estimate.

## Contract and checks

Each input has `id`, `source` (azj_Latn), `reference` (tur_Latn).
Each translation repeats these unchanged and adds `direct`, `pivot_en`
(generated English, never the English reference), `pivot` (Turkish), and
`output_kind` (`nllb` or `synthetic_fixture`). NLLB generation also saves
checkpoint SHA, decoding settings, seed, versions, device and UTC timestamp.
The immutable model revision and its generation config define defaults.
No text normalization or silent input truncation is applied.

The scorer rejects duplicate, missing or extra IDs, source/reference changes,
blank translations, missing English intermediates, and mixed real/fixture
outputs. It aligns outputs to the frozen input order before calculating
**corpus** BLEU and chrF2 with sacreBLEU. The output includes metric signatures,
sample count and `output_kind`. Fixture scores are software checks only.

```sh
python -m pip install -r src/eval/requirements-routes.txt

# Freeze inputs directly from original archive text files, before generation.
python -m src.eval.evaluate_routes freeze \
  --source PATH/devtest/azj_Latn.devtest \
  --reference PATH/devtest/tur_Latn.devtest --split devtest \
  --output data/flores200/azj_tur_devtest.jsonl

# The same checkpoint and four beams on all three legs. CPU is the default;
# --device mps or cuda is optional. Existing output files are never overwritten.
USE_TF=0 python -m src.eval.evaluate_routes generate \
  --inputs data/flores200/azj_tur_devtest.jsonl \
  --revision f8d333a098d19b4fd9a8b18f94170487ad3f821d \
  --output results/p4/full_translations.jsonl

python -m src.eval.evaluate_routes score \
  --inputs data/flores200/azj_tur_devtest.jsonl \
  --translations results/p4/full_translations.jsonl \
  --output results/p4/full_metrics.jsonl

python -m src.eval.evaluate_routes blind \
  --inputs data/flores200/azj_tur_devtest.jsonl \
  --translations results/p4/full_translations.jsonl \
  --output results/p4/full_judge
```

For a pilot substitute a separately saved, fixed `dev` subset for `--inputs`.
Never score a subset against the full input file; exact coverage is required.
The simple `evaluate_routes generate` command does not resume; an interrupted
run leaves an explicitly partial file. For long runs use the resumable runner
below. Never reuse an output file with a different input or decoding setup.

## Overnight baseline

```sh
HF_HUB_DISABLE_XET=1 HF_HOME=../hf-cache USE_TF=0 python -u -m src.eval.run_overnight \
  --inputs data/flores200/azj_tur_devtest.jsonl \
  --pilot-inputs data/flores200/azj_tur_dev_pilot.jsonl \
  --run-dir results/p4/overnight_2026-12-13 --device mps
```

This checks the frozen test hash, downloads the pinned checkpoint, completes
the three-item real `dev` pilot, and then generates all test translations.
It writes and fsyncs each complete three-leg row, verifies shared coverage,
and writes corpus metrics, judge packets, and separate blinded error-audit
requests. `status.json` records the current stage, item counts and errors.
`runner.log` is provided by the launcher redirect; each completed item logs
elapsed seconds per item. The estimate measures inference, not network time.

Rerunning the same command resumes missing rows after checking ID, source,
reference, checkpoint, device, settings and seed. A partial unterminated last
line is discarded and regenerated; a malformed completed line is an error.
No output is silently replaced by synthetic fixtures. Stop/failure preserves
completed translations. A run-manifest mismatch requires a new directory.

Pilot metrics are diagnostic, not an estimate of test-set quality. Passing
the pilot's technical checks triggers the full baseline automatically; it
does not assert semantic adequacy. Every target token is checked against the
tokenizer and inputs over 512 tokens are rejected without truncation.
Length-capped outputs are retained with a per-leg diagnostic and listed in
`generation_warnings.jsonl`; they remain in corpus metrics and need error
review. A forced EOS at the cap is not treated as proof of natural completion.
There is no silent change of model, route, decoding or device.

The first full run stopped after 647 completed items when item 648's direct
translation repeated a word to the cap. The stop policy was corrected to
record this model error and resume with the same 256-token limit for every
leg. Earlier saved rows passed the original cap guard; their token counts
were not saved. Later rows have explicit token counts and cap flags. The
incident record preserves the original failure and unchanged decoding setup.

The runner collects no judge decisions and calls no judge APIs. After it
finishes, judge/error-audit inputs are ready for actual model sessions.
The private route key is not a judge input. `calibration_ids.jsonl` freezes
100 test IDs selected by hash before any real output; the adjacent manifest
records the sampling and tie/review policy. No human labels currently exist.

## Authorized completion publication

`publish_completed_run.py` is a separate local watcher configured for this
run at the user's explicit request. It waits for successful inference,
revalidates both result sets, recomputes metrics, checks packet hashes and
runs tests in an isolated prepared Git worktree. It commits the reviewed
source snapshot and completed research artifacts, rebases onto current
origin/main, retests, and pushes directly to main without force. Failures
and merge conflicts stop publication and are recorded separately.
The source checkout and ongoing inference are not switched between branches.
Private A/B keys and process-local logs/PIDs are excluded from publication.

## Judge handoff

Send only `round1.jsonl` to the first judge session. In a fresh session send
only `round2.jsonl`: A/B positions are exactly reversed. Do not show the judge
the route key, model outputs file, earlier answers, metrics, or round 3.
Round 3 includes the Turkish reference and uses round 1's order. These files
are prepared inputs, not completed judgments. The software cannot enforce
fresh sessions or reviewer independence.

Keep `PRIVATE_route_key.jsonl` with the analyst. Never send it alongside
judge inputs. The initial mapping is deterministic per ID and seed, with no
route name or English intermediate in packets. Responses must be JSONL:

```json
{"id":"flores200-dev-0001","round":1,"choice":"A","reason":"..."}
```

Allowed choices are `A`, `B`, `tie`, `review`. After independent rounds:

```sh
python -m src.eval.evaluate_routes compare \
  --key results/p4/full_judge/PRIVATE_route_key.jsonl \
  --first PATH/round1_answers.jsonl --second PATH/round2_answers.jsonl \
  --output results/p4/order_consistency.jsonl
```

Compare maps A/B back to routes before counting agreement; `tie` is a
resolved category, and any pair containing `review` is unresolved and
excluded from the consistency denominator. It reports counts and IDs, not
Cohen's κ. Compare round 3 with earlier route decisions and flag reference
conflicts for bilingual review. No real judge answers have been generated by
this command. Synthetic answer files, if used for a smoke check, must be
labelled simulated and cannot establish judge consistency.

Independent Azerbaijani–Turkish judgments on a held-out sample are still
required before any κ result. Save reviewer/session provenance and freeze
the sample and tie/review policy before collecting those answers.

## Three-round conflict analysis & analyst-only route decoding (P4-02)

### Methodology and candidate normalization

`src/eval/analyze_judge_rounds.py` evaluates completed Round 1–3 judge answers
for either `azj_tur` or `tur_azj` **without needing `PRIVATE_route_key.jsonl`**.
Before computing metrics, decisions are normalized into original Round 1 A/B
candidate order:

- **Round 1:** `A` → `A`, `B` → `B`, `tie` → `tie`, `review` → `review`.
- **Round 2:** `A` → `B`, `B` → `A` (reversing the verified Round 1↔2 swap), preserving `tie` and `review`.
- **Round 3:** verified against actual Round 1 candidate text (`same` or `swapped`) and normalized accordingly.

Raw A/B letters are never compared across swapped rounds. Order consistency
metrics report three explicit denominators: (1) all 4 categories (`A`, `B`,
`tie`, `review`, denominator = `N`), (2) resolved pairs excluding `review`
(with coverage), and (3) decisive `A`/`B`-only pairs (with coverage), separating
decisive `A↔B` reversals from `tie` and `review` transitions. High order
consistency alone does **not** establish that a judge is unbiased or correct.

### Conflict definitions and bilingual review artifacts

An item is flagged for independent bilingual review if:
1. Normalized decisions differ between any two rounds (`len({r1, r2, r3}) > 1`), including transitions involving `tie` or `review`, **or**
2. Any round records an explicit `review` decision (even when all three rounds agree on `review`).

Outputs written to `--out-dir`:
- `conflicts.jsonl` *(analyst-only)*: per-flagged-item raw/normalized choices, conflict types, judge reasons, source, candidates A/B (Round 1 order), and reference.
- `conflict_summary.json`: flagged counts, percentages, and breakdown by conflict type.
- `conflict_review.xlsx` *(blind independent reviewer workbook)*: Sample ID, Direction, Source, Candidate A/B (Round 1 order), Reference, and blank `Reviewer Decision` (`A,B,tie,review` validation) + `Reviewer Explanation`. Contains **no** judge decisions, conflict tags, route identities, or private keys.
- `consistency_metrics.json` & `ANALYSIS.md`: distributions, order consistency, position-bias indicators, reference-induced changes, three-round agreement, and caveats.

Direction-specific commands:

```sh
# Forward (azj_tur)
.venv/bin/python -m src.eval.analyze_judge_rounds analyze \
  --direction azj_tur \
  --answers-root results/p4/judge_runs/azj_tur/<provider>__<model> \
  --out-dir results/p4/judge_analysis/azj_tur/<provider>__<model>

# Reverse (tur_azj)
.venv/bin/python -m src.eval.analyze_judge_rounds analyze \
  --direction tur_azj \
  --answers-root results/p4/judge_runs/tur_azj/<provider>__<model> \
  --out-dir results/p4/judge_analysis/tur_azj/<provider>__<model>

# Import and validate a completed human conflict_review.xlsx
.venv/bin/python -m src.eval.analyze_judge_rounds import-review \
  --workbook PATH/conflict_review_filled.xlsx \
  --conflicts PATH/conflicts.jsonl \
  --direction azj_tur \
  --out PATH/human_conflict_adjudication.json
```

Synthetic/mock outputs are rejected by default; `--allow-synthetic` permits offline pipeline verification only into isolated `mock`/`smoke` directories.

### Isolated analyst-only route decoding

Only **after** all independent judge rounds and bilingual human reviews are finalized, the analyst may map A/B choices to `direct`/`pivot` using an explicitly supplied local `PRIVATE_route_key.jsonl`:

```sh
.venv/bin/python -m src.eval.decode_routes \
  --direction azj_tur \
  --key PATH/PRIVATE_route_key.jsonl \
  --answers-root results/p4/judge_runs/azj_tur/<provider>__<model> \
  --translations results/p4/overnight_2026-12-13/full/translations.jsonl \
  --out-dir results/p4/judge_analysis/azj_tur/<provider>__<model>/decoded_routes
```

Writes `route_preferences.json` and `decoded_decisions.jsonl` after validating coverage, round symmetry, direction consistency, and (when `--translations` is supplied) exact candidate-text agreement. Never infer route identities from translation quality and never expose `PRIVATE_route_key.jsonl` to judges or human reviewers.

