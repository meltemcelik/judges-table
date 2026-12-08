# Data card: Tatoeba Turkish→English

**Source.** OPUS Tatoeba v2026-07-08 en-tr (Moses), downloaded from https://opus.nlpl.eu/. See the LICENSE file shipped with the download for licence terms.

**Direction.** Turkish (source) → English (target). The single dataset is used for training, testing and the trap set; no manual annotation is required.

## Cleaning

- Raw pairs: 686,483
- Removed: 2,050 (length_ratio: 1,600, too_long: 309, turkish_chars_in_english: 61, exact_duplicate: 80)
- Rules: empty lines dropped; more than 30 tokens on either side dropped; long/short token ratio above 3.0 dropped; Turkish-only letters on the English side dropped; exact duplicate pairs dropped.
- Kept pairs: 684,433

## Grouped split

Pairs whose Turkish sentences are identical after lower-casing and removing punctuation form one group, together with all their English translations. Each group is assigned to one split by a seeded hash (seed 13), so no test source appears in training.

| Split | Pairs | Groups (unique sources) |
| --- | ---: | ---: |
| train | 616,213 | 569,640 |
| dev | 34,006 | 31,436 |
| test | 34,214 | 31,688 |

The test set has 31,688 unique Turkish sources; 1,980 of them have more than one English reference (see `test_refs.jsonl`).

## Trap set

Each trap pairs a correct English reference (`good`) with a copy containing exactly one meaning error (`bad`). A trap is discarded if the rule does not apply or if `bad` matches another valid reference of the same source.

| Type | Rule | Available | Written | Fluent |
| --- | --- | ---: | ---: | ---: |
| negation | add or remove a negation on an auxiliary verb (will -> will not, don't -> do) | 14,674 | 300 | 193 |
| antonym | replace one word with its antonym from a fixed list (open -> closed) | 4,116 | 300 | 169 |
| number | change a digit or number word (two -> three, 1990 -> 1991) | 1,013 | 300 | 277 |
| role | swap subject and object (Tom called Mary -> Mary called Tom) | 787 | 300 | 224 |
| time | swap a time expression (yesterday <-> tomorrow, last week <-> next week) | 503 | 300 | 136 |
| omission | drop an adjective or 'only' (a small village -> a village) | 1,315 | 300 | 147 |

**Fluency tag.** Each trap is scored with gpt2: `ppl_ratio` is the perplexity of `bad` divided by that of `good`, and `fluent` is true when the ratio is at most 1.5. Non-fluent traps can be detected without understanding meaning, so results are reported on all traps and on fluent traps only.

## Manual check

`traps_sample.tsv` holds 10 traps per type. Criterion: is `bad` still a correct translation of the Turkish source? If not, Y; if yes, N.

- Meaning changed: 60 / 60 traps (every `bad` sentence is no longer a correct translation).
- Grammatical: 42 / 60. Most ungrammatical traps are `time` traps (9 / 10), where a past-tense
  verb meets a future time word ("I introduced her to you next week").
- Rule errors: 3 `role` traps treat a capitalised common word as a person ("French studies him"),
  and 1 `omission` trap drops "best" used as a noun ("We must do the we can").
- GPT-2 fluency tag vs. manual grammaticality: 80% agreement (48 / 60). Of the traps tagged
  `fluent`, 34 / 38 (89%) are grammatical; GPT-2 caught 14 / 18 (78%) of the ungrammatical traps.
  The 4 misses are all `time` traps.
- Labels were assigned with AI assistance and reviewed by Member 1. Details: `traps_sample_checked_v2.xlsx`.

## Limitations

- Traps are rule-based; in the manual sample 30% were ungrammatical, so a judge may detect some
  traps from form rather than meaning. Results are therefore also reported on `fluent` traps only.
- Tatoeba sentences are short and conversational, so results may not transfer to long or domain-specific text.
- Tatoeba is part of OPUS, so pretrained models such as `opus-mt-tr-en` may have seen these sentences during training.

## Reproduce

```
python prepare_data.py --tr Tatoeba.en-tr.tr --en Tatoeba.en-tr.en --out data/tatoeba --seed 13 --dev-frac 0.05 --test-frac 0.05 --per-type 300 --fluency --fluency-model gpt2 --fluency-threshold 1.5
```
