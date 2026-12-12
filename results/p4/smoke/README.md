# Software smoke check — synthetic outputs, not NLLB results

Inputs: the first three aligned FLORES-200 `dev` rows (`azj_Latn`, `tur_Latn`),
chosen before the attempted NLLB inference. The 1,012-row `devtest` set was
frozen separately before this attempt and was not used for this smoke check.
The [provenance record](provenance.jsonl) saves archive and input hashes.
Dataset attribution/license are in [the data README](../../../data/flores200/README.md).

**No real NLLB translation was produced.** The checkpoint has 2,460,457,927
bytes; the initial Xet transfer stayed at zero, and a standard HTTP retry
downloaded about 60 MB in one minute. The download was stopped rather than
treating a long setup as a quick pilot. The cached partial download is local
scratch data, outside the repository. Real inference remains pending.

`translations.jsonl` deliberately copies the Turkish reference into `direct`
and drops the second half of reference words for `pivot`. Its English
intermediate is an explicitly synthetic placeholder. Each row is tagged
`synthetic_fixture` and includes the recipe. These are test fixtures, not
translation-route comparisons. As expected, the identity fixture scores
BLEU/chrF 100; the truncated fixture scores BLEU 36.06 and chrF 53.67.
The [metric file](metrics.jsonl) includes full precision and signatures.

The CLI actually ran `score`, `blind`, and `compare`. The three prepared
judge packets contain A/B choices; round 2 reverses round 1, and only round
3 contains the reference. `judge/PRIVATE_route_key.jsonl` must not be sent to
a judge. Round packets here contain synthetic outputs and must not be mixed
with future real inference packets.

`SIMULATED_round1.jsonl` and `SIMULATED_round2.jsonl` are fabricated software
inputs, with each reason labelled simulated. They exercise one consistent
route choice, one conflict and one unresolved `review`. The
[simulated comparison](SIMULATED_consistency.jsonl) reports three examples,
two resolved and one consistent. **These counts say nothing about an LLM's
position sensitivity.** No actual judge decisions or κ are reported.

Validation: `USE_TF=0 ../comet-venv/bin/python -m pytest tests -q` passed
15 tests, covering the prior evaluation/seq2seq tests and four new route
tests. They check missing/extra/duplicate IDs, reference mismatches, missing
English intermediate, corpus metric behavior, swap mapping, reference
visibility and complete split counts. The real model generation path has
not completed and is not experimentally verified.

See [ROUTES.md](../../../src/eval/ROUTES.md) for full inference and judge
handoff commands. The mandatory real NLLB four-beam baseline on the frozen
test set is still the next experimental step; independent bilingual review
is required before reporting Cohen's κ.
