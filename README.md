# Judges' Table

COE025 Natural Language Processing · Project 4: Machine Translation

This project compares direct translation from **North Azerbaijani to Turkish**
with translation through English, preserving the **Judges' Table** goal:
choose between candidate translations and audit meaning-changing errors.
The direct and pivot outputs form the two candidates in the required blinded
comparison. The use case is helping Turkish readers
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
A second AI judge is an optional council-of-judges experiment. Agreement
between AI judges must be labelled separately and cannot satisfy the human
calibration requirement. A human reference translation alone is not a human
preference label for our newly generated candidates.

The [adaptation record](P4_ADAPTATION.md) distinguishes the original project
proposal from the instructor's required baseline and optional extensions.

## Status

- [x] Select the language direction, benchmark and baseline checkpoint.
- [x] Freeze the 1,012 test IDs, sources and Turkish references before inference.
- [x] Run metric and blinded A/B software smoke checks on labelled fixtures.
- [x] Prepare and start a resumable overnight baseline job with progress logs.
- [x] Generate real NLLB direct and pivot translations.
- [x] Score both routes with corpus BLEU and chrF.
- [x] Run the three blinded judge rounds (`gemma-4-26b-a4b-it`) on a frozen 10-item subset per direction: 52/60 judgments, 8 API failures not imputed ([report](results/p4/reduced_eval/FINAL_REPORT.md)). The full 1,012-item judge run was not executed (free-tier limits; see the scalability projections).
- [ ] Arrange independent bilingual review and report Cohen's kappa. Cohen's kappa is reported against a **non-blind team review** (route labels and reference visible; primary resolved 3-category κ = 0.449 AZ→TR, 0.070 TR→AZ, [results](results/p4/reduced_eval/calibration_team_review/README.md)); a blind, independent bilingual review of the 19 matched items is still open.
- [x] Review disagreements and record examples for the presentation: route-decoded judge choices, judge self-conflicts and a lost-number screen with pivot step attribution ([error audit](results/p4/error_audit/ERROR_AUDIT.md)).
- [x] Offline zero-API demo ([demo](demo/README.md)).
- [x] Build the blind bilingual review sheets for the 100 calibration items (forward and reverse) and the kappa script ([guide](data/calibration/README.md)).
- [x] Implement the stateless, cached, resumable judge infrastructure and offline mock pilot check ([guide](src/deciders/README.md)).
- [x] Freeze the reverse-direction test set, the dev sets and the target-side traps from the same archive ([guide](data/flores200/README.md)).
- [x] Confirm the AI pre-check of 80 traps: meaning changed 80/80, grammatical 77/80 (`data/flores200/traps_check_ai_sample.xlsx`; a confirmation, not an independent annotation).
- [x] Go beyond BLEU in both directions: spBLEU, chrF++, paired bootstrap, pivot step 1 and lost numbers ([Member 2 guide](src/translate/README.md)).
- [x] Bonuses (Member 2): reverse direction Turkish → Azerbaijani with its own pivot and judge packets, own tagged LoRA adapter, cross-group test ([results](src/translate/README.md#results-frozen-flores-200-devtest-1012-items-per-direction)).
- [x] Run the three blinded judge rounds for the reverse direction on the same 10-item subset (`results/p4/reduced_eval/tur_azj/`).

The [route evaluation guide](src/eval/ROUTES.md) gives the data contract and
commands. The [three-example smoke check](results/p4/smoke/README.md) uses
real FLORES `dev` sources/references with **synthetic translation fixtures**;
its scores are not NLLB quality results. The original test set is unchanged.

The [Turkish → English Tatoeba pilot](TR_EN_PILOT.md) contains the original
candidate re-ranking and trap experiments. Its [results](results/README.md)
and [evaluation scripts](src/eval/README.md) are retained for reuse and
reproducibility.
