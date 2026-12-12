# Turkish → English pilot evaluation

For the current North Azerbaijani → Turkish route comparison and judge protocol, see the [Project 4 plan](../../README.md). The commands below reproduce the pilot.

The separate [route evaluation guide](ROUTES.md) documents frozen FLORES
inputs, direct/pivot inference, corpus metrics, and blinded judge packets.

BLEU / chrF / COMET (sacreBLEU), pairwise accuracy, trap rate, ECE and Brier,
order-bias test, paired bootstrap and McNemar.

Owners: Member 4, Member 5

## Prepare E1 traps and run first-beam

From the repository root, run:

```sh
python3 -m src.eval.prepare_e1_traps
```

The command reads `data/tatoeba/candidates.jsonl` and `data/tatoeba/traps.jsonl`.
Use `--output-dir` to write the files somewhere other than `results/`:

- `e1_trap_requests.jsonl` contains the source and candidate strings. In
  the augmented list, beam candidates retain their order and missing
  references and traps are appended in that order. Exact duplicate strings
  share the same position.
- `e1_trap_answer_key.jsonl` joins requests to trap and source IDs. It holds
  the good, bad, and original first-beam positions as zero-based indices.
  Keep this file out of selection requests.
- `e1_first_beam_trap_rate.csv` counts exact trap selections overall and by
  error type, using all examples and those marked fluent. It also reports how
  often the trap text was already in the original beam. First-beam always
  selects the first original beam candidate, so appended traps are outside
  its candidate choice.
- `e1_first_beam_text_matches.csv` compares raw and normalized first-beam
  text with the good and bad labels. Normalization removes Unicode punctuation,
  applies NFC and case folding, and collapses whitespace. It does not modify
  the requests, the answer key, or the selection-rate calculation.

The request order is deterministic. Account for the fixed append order
when using these requests to measure position-sensitive selectors.

### Interpreting the measurements

Count a trap selection when the selected candidate index is the annotated
bad index. A candidate can repeat the same semantic error with different
wording. Likewise, an acceptable paraphrase may differ from the annotated
good text. The raw and normalized text tables measure string matches.
Punctuation can also carry meaning, so treat the normalized table as a
sensitivity check. Normalized good/bad collisions have a separate count.

On the committed 1,800 traps, first-beam matches the good text 425 times
before normalization and 428 times after it. The bad count is 2 in both
tables. Review `trap-negation-0257` before interpreting those two matches as
translation errors: its bad label is a natural rendering of the Turkish
question. The benchmark files retain the original labels.

For normal-test quality, use the source, selected output and English
reference with reference-based COMET, alongside BLEU and chrF. For a
qualitative meaning check, compare a sample of selected outputs directly
with the Turkish source, without the selecting method's label. Record
whether the target distinction is preserved, changed, or unclear. This
can catch acceptable paraphrases and errors that differ from the exact trap
text. See [COMET](https://aclanthology.org/2020.emnlp-main.213/) and
[ACES](https://aclanthology.org/2025.cl-1.4/).
The [first-beam examples](../../results/e1_first_beam_examples.md) illustrate
this distinction with two records from each trap category.

## E1 method comparison

Install the evaluation dependencies with `python3 -m pip install -r src/eval/requirements.txt`.
From the repository root:

```sh
# Score the normal test and the augmented trap requests separately.
python3 -m src.eval.score_comet qe --requests data/tatoeba/candidates.jsonl --output results/kiwi_normal.jsonl
python3 -m src.eval.score_comet qe --requests results/e1_trap_requests.jsonl --output results/kiwi_traps.jsonl

# Score the normal-test outputs selected by both methods.
python3 -m src.eval.score_comet reference --requests data/tatoeba/candidates.jsonl --output results/comet_first_beam.jsonl
python3 -m src.eval.score_comet reference --requests data/tatoeba/candidates.jsonl --selection results/kiwi_normal.jsonl --output results/comet_kiwi.jsonl

python3 -m src.eval.evaluate_e1 normal --selection kiwi=results/kiwi_normal.jsonl \
  --comet-scores first_beam=results/comet_first_beam.jsonl --comet-scores kiwi=results/comet_kiwi.jsonl \
  --bootstrap 1000 --output results/e1_normal_quality.csv
python3 -m src.eval.evaluate_e1 traps --selection kiwi=results/kiwi_traps.jsonl \
  --original-selection kiwi=results/kiwi_normal.jsonl \
  --output results/e1_trap_comparison.csv
```

CometKiwi requires access to the Hugging Face checkpoint. The project plan
allows the older `Unbabel/wmt20-comet-qe-da` if access is delayed. With
that checkpoint, pass `--model Unbabel/wmt20-comet-qe-da` and use a distinct
method name and filenames in the reports. Pilot runs can pass `--id g531844`
for the normal test or `--id e1-001517` for the corresponding trap. Full
reports require scores for the same requests from every compared method.

Both the QE scorer and team selectors can supply JSONL rows with `id`
and zero-based `selected_index`. The QE scorer also writes the checkpoint
name and candidate scores. Normal evaluation uses all available English
references for BLEU and chrF. Reference COMET uses the first reference in
each record for every method. The optional `--oracle-chrf` row selects
the highest sentence-level chrF candidate using the references. It estimates
potential gains under that criterion and uses information unavailable to a
normal selector. `--bootstrap 1000` adds paired tests against first-beam.

The trap report uses two candidate conditions:

- `original` evaluates first-beam and all methods supplied with
  `--original-selection` on the same unmodified beam list. It reports how
  often the exact trap was already present and the selection rate among
  those eligible examples. Exact McNemar tests against first-beam are
  computed only on these matched, eligible original requests. Interpret any
  p-values cautiously because some trap records share a source sentence.
- `augmented` reports methods supplied with `--selection` on the list with
  missing alternatives added. It records how many chosen traps were added
  and leaves the first-beam comparison blank. Compare augmented results only
  among methods evaluated on the same augmented requests.

The Colab run produced 2 exact trap selections for each of first-beam and
CometKiwi among 28 original lists containing the trap. CometKiwi chose the
trap on 49 of 1,800 augmented lists, including 47 in which the trap was
added. These are counts under the dataset's original labels; see the
label issue above.

## E2 pair and audit evaluation

```sh
python3 -m src.eval.evaluate_e2 prepare
python3 -m src.eval.score_comet qe --requests results/e2_pair_requests.jsonl --output results/kiwi_e2.jsonl
python3 -m src.eval.evaluate_e2 score --pair kiwi=results/kiwi_e2.jsonl
```

The pair requests alternate the position of the good translation within
each error-type and fluency group. The audit requests contain one source and
one translation each. Keep `e2_answer_key.jsonl` out of both model inputs.

Pair results use the same `id` and `selected_index` contract as E1.
If a scorer supplies both scores, an equal-score tie counts as an unanswered
pair in the numerator and stays in the denominator. Pass
`--paired-baseline NAME` to compare methods on the same pairs.

Audit results use `id`, a boolean `error_detected`, and optionally a
`predicted_type` in the trap taxonomy. Report detection precision, recall
and F1 using the pair labels, together with type accuracy where labels
were supplied. Adapter-specific mappings should be documented with the
predictions, particularly for trap types that have no dedicated audit question.

## Team checklist for Laya and Jev

The decision-model team owns these remaining runs and the combined reports.

- [ ] **E1 normal test.** Run both selectors on the original candidate lists in
  `data/tatoeba/candidates.jsonl` and save one `id` and zero-based `selected_index`
  per test sentence. Score the selected outputs with reference COMET and rerun
  the quality report on the same test set for every method.
- [ ] **E1 trap test.** Run both selectors on `results/e1_trap_requests.jsonl` as
  well. Pass their normal selections with `--original-selection` and their
  augmented selections with `--selection`. Use the original condition to
  compare with first-beam and the augmented condition to compare methods that
  saw the same added alternatives.
- [ ] **E2 pair selection and error audit.** Run both models on
  `results/e2_pair_requests.jsonl` (1,800 pairs) and
  `results/e2_audit_requests.jsonl` (3,600 translations). Use the JSONL fields
  documented above and keep the answer key out of the model inputs. Run
  `evaluate_e2 score` with the pair and audit outputs, then report pair accuracy
  alongside the CometKiwi baseline and audit precision, recall, and F1 for the
  decision models.
