# src/eval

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
  often the trap text was already in the original beam. First-beam can
  select an injected error only if that text was already the first candidate.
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
