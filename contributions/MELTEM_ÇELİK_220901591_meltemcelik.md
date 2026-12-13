# Individual contribution — Meltem Çelik

- **Student name:** Meltem Çelik
- **Student ID:** 220901591
- **GitHub account:** meltemcelik
- **Project role:** Dataset Preparation, Trap-Set Construction and Data Quality Assurance (Member 1)
- **Project 4 data:** FLORES-200, North Azerbaijani (`azj_Latn`) ↔ Turkish (`tur_Latn`); the first
  version on OPUS Tatoeba Turkish → English (8–10 Dec) was replaced after the announcement of 12 Dec.

## Project 4: North Azerbaijani ↔ Turkish data (FLORES-200, 2026-12-13)

The Project 4 announcement of 12 Dec required two non-English endpoints, so the team moved to
North Azerbaijani → Turkish on FLORES-200. Beyza Eser froze the forward test set, the pilot and the
100 calibration IDs and ran the NLLB baseline. I was away that weekend and asked Berk Ötün in the
team group (12 Dec, 22:38) to update my data part; the additions below were therefore implemented by
Berk, with AI assistance, on my behalf, following my version 1 design (one public data set, frozen
splits with hashes, automatic traps with a manual check, documented counts).

- `data/flores200/build_p4_data.py`: the reverse-direction test set (exact mirror of the frozen
  forward set, same IDs), the full dev sets for both directions, the FLORES English of every test ID
  for pivot step-1 diagnosis, and traps on the target side of the dev split for both directions; it
  checks that the archive matches the frozen test set's hashes and never overwrites a file.
- `data/flores200/traps.py`: number, negation, antonym and omission rules for Turkish and
  Azerbaijani, with `traps_check.xlsx` for the team's manual check before any trap is used.
- Generated on Colab from the official archive (hashes matched the frozen forward test set):
  `tur_azj_devtest.jsonl` (1,012, exact mirror of the forward set), two dev sets (997 each) and
  `eng_devtest.jsonl` (1,012).
- Trap rule revision: a first look at the generated traps showed grammar breaks (a wrong suffix
  after a changed number, negation flipped next to *hiç/heç*, the idioms *yok etmek* and contrastive
  *X yox, Y*, omissions that cut a sentence in half). The rules were tightened (numbers with a case
  suffix keep their last two digits, names such as COVID-19 are skipped, those negation contexts are
  skipped, an omission only drops a clause that starts with a conjunction) and the traps were rebuilt
  from the committed dev files: 390 for azj→tur (number 150, negation 68, antonym 150, omission 22)
  and 401 for tur→azj (number 150, negation 58, antonym 150, omission 43).
- `traps_check_ai_sample.xlsx`: an AI-assisted pre-check of 80 traps (10 per type and direction):
  meaning changed 80/80, grammatical 77/80. On 13 Dec Berk Ötün went through all 80 rows with the AI
  suggestions and confirmed them (same result; the note on row 24 was corrected: the trap is Azerbaijani).
  This is a confirmation of the AI pre-check, not an independent human annotation.
- `data/calibration/`: the blank, blind bilingual review sheet for the 100 calibration items
  (round-1 A/B order, no system names, reference or judge answers) and `kappa.py` for Cohen's kappa
  between reviewers and judge round 1, written for the frozen policy in `calibration_manifest.jsonl`
  (`review` excluded from the denominator, coverage reported).
- Tests: `tests/test_p4_data.py`, `tests/test_calibration.py`.

Later changes by teammates to these files (13 Dec), recorded so the history reads correctly:
- Asya Oral added the reverse-direction sheet and revised `kappa.py`. The revised script reports
  four-category agreement (with `review`) as its primary result; the figure under the frozen policy
  is its `resolved_three_category` output, and that is the one to report as primary.
- Beyza Eser filled both sheets with an AI-assisted review in which the reference was visible
  (Azerbaijani → Turkish: confirmed by Nila at report level, as reported by Beyza; Turkish →
  Azerbaijani: human confirmation pending). These are not independent, blind human decisions, so a
  kappa between them and the AI judge is not the human calibration the announcement asks for. The
  blank blind sheets are in the history (commit `919598e`) for an independent review.

## First version: Turkish → English on OPUS Tatoeba (2026-12-08 to 12-10, superseded)

This was my part of the first version of the project. The announcement of 12 Dec required two
non-English endpoints, so this data is no longer used for the Project 4 results; it stays in
`data/tatoeba/` and in the history as the first version's work.

### Scope of my work (2026-12-08)

I was the first member to start, because every other task depends on the data. I selected a single
dataset for the whole project, OPUS Tatoeba v2026-07-08 (en–tr, Moses format, 686,483 sentence pairs),
so that training, testing and the judge evaluation all come from one reproducible source without any
manual data creation.

I defined the data side of the file contracts that the team uses to hand work to each other
(`train/dev/test.tsv`, `test_refs.jsonl`, `traps.jsonl`), so that Members 2–5 could start coding in
parallel on day 1.

### Completed data pipeline (2026-12-08)

I implemented `data/prepare_data.py`, a single script that turns the raw Tatoeba files into every data
file the project needs. It uses only the Python standard library (plus `torch`/`transformers` for the
optional fluency tag) and is deterministic (seed 13).

- **Cleaning:** drops empty lines, pairs with more than 30 tokens on either side, pairs with a long/short
  token ratio above 3.0, pairs with Turkish-only letters on the English side, and exact duplicates.
  2,050 pairs were removed (length ratio 1,600; too long 309; Turkish letters in English 61; exact
  duplicates 80), leaving 684,433 clean pairs.
- **Grouped split:** pairs whose Turkish sentences are identical after lower-casing and removing
  punctuation form one group with all their English translations, and each group is assigned to exactly
  one split by a seeded hash. No Turkish test source appears in training. Result: 616,213 / 34,006 /
  34,214 pairs (569,640 / 31,436 / 31,688 unique sources) for train / dev / test.
- **Multi-reference test set:** `test_refs.jsonl` keeps every English reference per Turkish source;
  1,980 test sources have more than one reference.
- **Trap set:** six rules inject exactly one meaning error into a correct English reference: negation,
  antonym, number, role (subject–object swap), time expression and omission. A trap is discarded if the
  rule does not apply or if the erroneous sentence matches another valid reference. 300 traps per type
  were sampled (1,800 in total) in `traps.jsonl`.
- **Fluency tag:** each trap is scored with GPT-2; `ppl_ratio` is the perplexity of the erroneous
  sentence divided by that of the correct one, and `fluent` is true when the ratio is at most 1.5.
  1,146 of 1,800 traps are fluent (negation 193, antonym 169, number 277, role 224, time 136,
  omission 147). This lets the team report judge results on all traps and on fluent traps only, so
  that a judge cannot score well just by spotting ungrammatical English.
- **Data card:** the script writes `data/DATA_CARD.md` directly from `stats.json`, so the documented
  numbers always match the latest run.

I ran the script myself on Google Colab against the full downloaded corpus and committed the outputs
(except `train.tsv`, which is 48 MB and is regenerated by the script).

### Iterations based on quality checks

- **Role rule:** the first run produced only 52 role traps, below the 100-per-type target. I extended
  the rule to cover sentences with a preposition or extra words after the object and the subject "I";
  the next run produced 787 candidates and the full 300.
- **First manual check (60 traps):** all traps changed the meaning, but 10 were ungrammatical (for
  example "must not've", "short before", "sold … from Mary"). I fixed the responsible rules (contractions,
  negative-polarity words such as "anymore" and "yet", one-way antonyms, buy/sell with "from/to",
  clause subjects in role swaps, "a little" and time expressions in omissions) and added the GPT-2
  fluency tag.
- **Second manual check (60 traps, 10 per type, after the fixes):** the meaning changed in 60 / 60
  traps; 42 / 60 were grammatical, with most ungrammatical traps in the `time` type (past tense with a
  future time word). The GPT-2 tag agreed with the manual grammaticality labels on 48 / 60 traps (80%),
  and 34 / 38 (89%) of the traps tagged `fluent` were grammatical. The check also found 4 remaining rule
  errors (3 role traps that treat "French", "English" or "Something" as a person, and 1 omission trap
  that drops "best" used as a noun); all 4 are tagged non-fluent. I decided not to change the rules
  again, so that the checked sample stays valid, and documented these errors in the data card instead.

### Documentation and repository

I wrote the data section of the project README and the data card, prepared the initial repository
structure and `.gitignore` (raw data and `train.tsv` are excluded), and shared the full output,
including `train.tsv`, with the team.

The following are not my responsibility and are assigned to other team members: the seq2seq baseline
and candidate generation (Member 2), the decision-model adapters (Member 3), the evaluation including
the E1 trap test (Member 4), and calibration, order-bias analysis, demo and presentation (Member 5).
The final README and the presentation remain shared deliverables.

## Attribution limitations

Project 4 data part: the scripts, tests and text were implemented by Berk Ötün with AI assistance on
my request while I was away; he ran them on Colab from the official FLORES-200 archive and committed
them. The 80-trap check is an AI pre-check confirmed by Berk, not an independent human annotation.
FLORES-200 is a public benchmark, so pretrained models such as NLLB may have seen related text; the
test set was frozen with hashes before any output was produced.

First version: The data preparation script, the data card and the README text were prepared with AI assistance, under
my direction and review; I executed the script on the real dataset myself and committed the work from
my own GitHub account. The Y/N and grammaticality labels in both 60-trap manual checks were filled in
with AI assistance and then reviewed by me. The trap rules are heuristic and work on surface patterns,
so some traps are less natural than real translation errors; this is measured by the fluency tag and
the manual check rather than assumed away. The grouped split removes exact and punctuation/case-level
duplicates of Turkish sources but not paraphrases. Tatoeba is part of OPUS, so pretrained models such
as `opus-mt-tr-en` may have seen these sentences; this is noted as a limitation and not corrected for.

## Evidence

- Project 4 data additions: commit `ef18911` by Berk Ötün ("done on Meltem's request"); some of the
  same files were also uploaded through my account's web interface ("Add files via upload"), with
  identical content; trap confirmation: commits `087d8d0`, `6507c92`, `a8aef5d`, `a23d344`.
- `data/flores200/` (data files, manifests with SHA-256 hashes, `build_p4_data.py`, `traps.py`, `README.md`),
  `data/calibration/` and this file's Git history.
- Reproduce: `python -m data.flores200.build_p4_data --download-to ../flores-cache` (checks the archive
  against the frozen test set's hashes and never overwrites a committed file).
