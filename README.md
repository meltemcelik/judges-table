# Judges' Table

COE025 Natural Language Processing · Project 4: Machine Translation

This project compares direct translation from **North Azerbaijani to Turkish**
with translation through English. The use case is helping Turkish readers
understand Azerbaijani travel and informational texts. We will test whether
the routes differ in translation quality and examine where they change facts
such as place names and quantities.

## Test data

Use [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md)
`devtest` for the fixed test set. The split has **1,012 aligned examples**.
Use `azj_Latn` as the source and `tur_Latn` as the reference. Pair rows using
the benchmark's common sentence order and freeze the test IDs before
inspecting any model output. The benchmark sentences were originally written
in English, which may affect how well the test represents texts originally
written in Azerbaijani.

## Translation routes

Use [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
for every leg. Set the source language on the tokenizer and set
`forced_bos_token_id` to the target language token. Use four beams throughout.
Record the checkpoint revision, decoding settings, seed, and run date.

| Route | Model calls |
| --- | --- |
| Direct | `azj_Latn → tur_Latn` |
| Pivot | `azj_Latn → eng_Latn → tur_Latn` |

Save the generated English intermediate for each pivot translation. Run both
routes on the same source IDs and score them against the same Turkish
references using corpus BLEU and chrF. Record the metric signatures and
report the two scores per route.

## LLM judge and bilingual review

Use a blinded A/B comparison and preserve the mapping from A/B to translation
route for each round. Keep that mapping hidden from the judge and the bilingual
reviewer until their decisions are recorded.

1. Show the source and both translations without the system names or reference.
   Record `A`, `B`, `tie`, or `review` for low confidence.
2. Start a fresh session and swap A/B. Map both answers back to their routes
   before measuring choice consistency.
3. Reveal the Turkish reference and judge again. Flag conflicts across rounds
   for bilingual review.

Ask an independent Azerbaijani–Turkish reviewer to judge a held-out sample
without seeing the LLM's answers. Compare their decisions with the first
reference-free judge round using Cohen's kappa and read the disagreements.
Report the sample size and how `tie` and `review` were handled.
An English pivot translation does not substitute for the bilingual review.

## Status

- [x] Select the language direction, benchmark and baseline checkpoint.
- [ ] Freeze the test IDs and generate direct and pivot translations.
- [ ] Score both routes and run the three blinded judge rounds.
- [ ] Arrange independent bilingual review and report Cohen's kappa.
- [ ] Review disagreements and record examples for the presentation.

The [Turkish → English Tatoeba pilot](TR_EN_PILOT.md) contains the original
candidate re-ranking and trap experiments. Its [results](results/README.md)
and [evaluation scripts](src/eval/README.md) are retained for reuse and
reproducibility.
