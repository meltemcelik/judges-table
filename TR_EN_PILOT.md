# Turkish → English pilot

**Candidate selection and error detection for Turkish→English machine translation with decision models.**
This document preserves the original pilot design. See the [Project 4 plan](README.md) for the current North Azerbaijani → Turkish experiment and [pilot results](results/README.md) for completed runs.

---

## Overview

A translation can read fluently, share most of its words with the reference, and still say the
opposite of the source. If *"Yarın toplantıya katılmayacağım"* is translated as
*"I will attend the meeting tomorrow"*, an n-gram metric such as BLEU barely penalises the output,
yet the meaning has flipped.

Judges' Table targets exactly these errors. A seq2seq model with attention produces several
candidate translations; a **decision model** (Jev and its alternatives) then acts as a judge: it picks
the best candidate and flags critical meaning errors (negation, numbers, roles, time, omissions) with
calibrated probabilities.

- **Baseline:** the first beam candidate of a GRU encoder–decoder with Bahdanau attention, trained from scratch.
- **Strong baseline:** the same candidates re-ranked by CometKiwi (quality-estimation re-ranking).
- **New method:** the same candidates handed to a decision model that selects and audits them.

Because all three share the same candidates, any difference comes from the selection layer alone.

### Contributions

1. A **trap set** generated automatically from Tatoeba test sentences that measures whether a judge
   prefers the correct translation over one with a single injected meaning error. No manual data
   creation is required.
2. A comparison of **decision models** (Laya and Jev; AnyJev and OpenAI Decisions if time allows) as
   candidate selectors and error detectors for MT, against established QE re-ranking.
3. **Risk-aware publishing:** using calibrated probabilities to decide "publish automatically" vs.
   "send to a human", with a coverage–risk curve.
4. A repository in which every table and figure can be reproduced with one command.

The seq2seq model, attention and BLEU form the core of the project; the decision-model layer is the new method.

---

## Research questions

| # | Question | Hypothesis | Experiment |
| --- | --- | --- | --- |
| RQ1 | Does re-ranking with a decision model choose better translations than the first beam candidate and CometKiwi re-ranking, and does it avoid trap candidates? | BLEU and COMET differences on the Tatoeba test set stay small; the rate of choosing the trap drops clearly. | E1 |
| RQ2 | Can decision models tell a correct translation from an erroneous one, and which error types are hardest? | High accuracy on negation and number errors; lower on subtle meaning shifts. | E2 |
| RQ3 | Are the decision models' probabilities calibrated on Turkish input? | Raw probabilities are over-confident; temperature scaling on the dev set lowers ECE. | E3 |
| RQ4 | Does the choice change when the order of the candidates changes? | Order sensitivity differs between closed and open models; averaging over permutations reduces it. | E4 |

---

## Data

A single dataset is used for training, testing and the trap set: **OPUS Tatoeba v2026-07-08, en–tr
(Moses format)**. No manual annotation is required. Full details are in
[`data/DATA_CARD.md`](data/DATA_CARD.md).

### Cleaning and split

`data/prepare_data.py` cleans the corpus and builds a **grouped split**: pairs whose Turkish sentences
are identical after lower-casing and removing punctuation form one group, together with all their
English translations, and each group goes to exactly one split (seeded hash, seed 13). No test source
appears in training.

| Step | Count |
| --- | ---: |
| Raw pairs | 686,483 |
| Removed (length ratio 1,600 · too long 309 · Turkish letters in English 61 · exact duplicates 80) | 2,050 |
| Clean pairs | 684,433 |

| Split | Pairs | Unique Turkish sources |
| --- | ---: | ---: |
| train | 616,213 | 569,640 |
| dev | 34,006 | 31,436 |
| test | 34,214 | 31,688 |

1,980 test sources have more than one English reference; `test_refs.jsonl` keeps all of them, so
BLEU can be computed with multiple references.

### Trap set

Each trap pairs a correct English reference (`good`) with a copy containing exactly one meaning error
(`bad`). A trap is discarded when the rule does not apply or when `bad` matches another valid reference
of the same source. 300 traps are sampled per type (1,800 in total).

| Type | Rule | Example (good → bad) | Available | Written | Fluent |
| --- | --- | --- | ---: | ---: | ---: |
| negation | add or remove a negation on an auxiliary | I will attend the meeting. → I will not attend the meeting. | 14,674 | 300 | 193 |
| antonym | swap a word for its antonym | The store is open. → The store is closed. | 4,116 | 300 | 169 |
| number | change a digit or number word | I have two brothers. → I have three brothers. | 1,013 | 300 | 277 |
| role | swap subject and object | Tom called Mary. → Mary called Tom. | 787 | 300 | 224 |
| time | swap a time expression | I went there yesterday. → I went there tomorrow. | 503 | 300 | 136 |
| omission | drop an adjective or "only" | I need a big box. → I need a box. | 1,315 | 300 | 147 |

**Fluency tag.** Some traps are ungrammatical, so a judge could catch them from form rather than
meaning. Each trap is therefore scored with GPT-2: `ppl_ratio` is the perplexity of `bad` divided by
that of `good`, and `fluent` is true when the ratio is at most 1.5. All trap results are reported
twice: on all traps and on fluent traps only (1,146 of 1,800).

**Manual check (60 traps, 10 per type).** The meaning changed in 60 / 60 traps. 42 / 60 are
grammatical; most ungrammatical traps are `time` traps (past tense + future time word). The GPT-2 tag
agrees with the manual grammaticality labels on 48 / 60 traps (80%), and 34 / 38 (89%) of the traps
tagged `fluent` are grammatical. Details: `data/tatoeba/traps_sample_checked_v2.xlsx`.

---

## Method

### Baseline: seq2seq with attention

| Component | Setting |
| --- | --- |
| Encoder | 2-layer bidirectional GRU, hidden size 512 |
| Decoder | GRU with Bahdanau (additive) attention |
| Tokenisation | shared SentencePiece BPE for TR and EN, 16k vocabulary |
| Training | teacher forcing, Adam, label smoothing 0.1, early stopping on dev BLEU, 3 seeds |
| Inference | beam size 8; the first candidate is the baseline output; all 8 go to the judge |
| Ablation | the same model without attention; BLEU by sentence length |
| Reference ceiling | `Helsinki-NLP/opus-mt-tr-en` (not a method; an upper bound for context) |

### Strong baseline: QE re-ranking

The same 8 candidates are scored with the reference-free quality-estimation model CometKiwi
(`Unbabel/wmt22-cometkiwi-da`; requires accepting the licence on Hugging Face) and the top-scoring
candidate is chosen. This is the established method from the quality-aware decoding literature and
the main competitor the decision models must beat.

### New method: the decision-model layer

The judge receives two kinds of requests. A **selection request** contains the Turkish source, the
previous sentence if any, and the 8 candidates labelled A–H. An **audit request** contains the source
and a single candidate.

| Question key | Request | Type | What it asks |
| --- | --- | --- | --- |
| `best` | selection | choice (A–H) | Which candidate conveys the source most accurately and naturally? |
| `adequacy` | audit | score (1–5) | How well does the candidate preserve the meaning? |
| `fluency` | audit | score (1–5) | How natural is the English? |
| `polarity_ok` | audit | yes/no | Are positive/negative and prohibition preserved? |
| `condition_ok` | audit | yes/no | Are conditions and ability (-sa, -ebil, -eme) preserved? |
| `quantity_ok` | audit | yes/no | Are numbers, frequency and quantity preserved? |
| `roles_ok` | audit | yes/no | Is it correct who does what to whom? |
| `error_type` | audit | choice | none / negation / condition / ability / frequency-quantity / evidentiality (-miş) / role / other |

Three variants follow from these questions:

1. **V1 Select:** one selection request; the candidate with the highest `best` probability wins.
2. **V2 Select + veto:** V1's choice is audited; if `polarity_ok` or `roles_ok` is below 0.5, the next
   most likely candidate is tried (at most 3 attempts).
3. **V3 Score:** every candidate is audited; the highest expected `adequacy` wins, ties broken by
   `fluency`. Expensive, but shows the upper bound.

All question and criterion texts live in `configs/questions.yaml`, and every decision model receives
exactly the same wording, so differences come from the model, not the prompt.

### Decision models compared

All models sit behind the same `decide(state, questions)` interface.

| Model | Access | How we run it | Why | Caveat |
| --- | --- | --- | --- | --- |
| [Jev](https://docs.aimlapi.com/api-references/decision-models/typesafe/jev.md) (TypeSafe) | closed weights, API only | pinned `typesafe/jev-1.14` | reference decision model; native choice, score and yes/no questions | supported languages are not documented; Turkish is piloted first |
| [Laya](https://huggingface.co/aaroncool9/laya) (Convai Innovations) | open weights, Apache 2.0 | `pip install laya`, Colab GPU, multilingual checkpoint | 100+ languages per its model card; single forward pass | an independent study advises against trusting its shipped confidences without recalibration |
| [AnyJev](https://pypi.org/project/anyjev/) | open-source library | `pip install "anyjev[hf]"` + Qwen3-8B (4-bit on Colab) | turns an open LLM into a decision model without training; claims low order sensitivity | pre-alpha; pin the version and the LLM checkpoint |
| [OpenAI Decisions](https://vercel.com/docs/ai-gateway/sdks-and-apis/openai-decisions) | limited-preview API | same adapter, if access is granted | the large-provider version of the same interface | reported as a limitation if unavailable |

Because of the one-week timeline, Laya and Jev are required; AnyJev and OpenAI Decisions are added
if time allows. Two models are enough for the comparison.

---

## Experiments

**E1. Re-ranking and trap candidates (RQ1).** Systems: baseline (first candidate), CometKiwi
re-ranking, V1, V2, V3, and the `opus-mt-tr-en` ceiling. BLEU, chrF and COMET are reported on the
Tatoeba test set, with an oracle row showing the best of the 8 candidates. In the trap test, the
reference and the trap are added to the seq2seq candidates for every trap source, and we measure how
often each method picks the trap. Compare first-beam with re-rankers on
their shared original lists, and compare augmented trap rates among
methods that see the same augmented candidates.

See the [E1 evaluation instructions](src/eval/README.md) for the first-beam
results, the punctuation and case sensitivity check, and the distinction
between a trap selection and preserving the source meaning.

**E2. Error detection (RQ2).** Every trap is asked in two ways: a `best` choice between the correct
and the erroneous translation, and an audit of each translation with the yes/no and `error_type`
questions. The same pairs are scored with CometKiwi (correct if it scores the good translation
higher). Pairwise accuracy, precision, recall and F1 are reported per error type, on all traps and on
fluent traps.

The first-beam and CometKiwi E1 results and the CometKiwi E2 pair baseline are available in
[results/](results/README.md). The team still needs to run Laya and Jev for E1 selection and
E2 pair selection and error auditing, then regenerate the comparison tables.
See the [team checklist](src/eval/README.md#team-checklist-for-laya-and-jev).

**E3. Calibration and risk-aware publishing (RQ3).** ECE (10 bins), Brier score and reliability
diagrams for the yes/no probabilities and the `best` confidences, before and after one-parameter
temperature scaling fitted on the dev set. Each output is then routed to "publish automatically" or
"send to a human", and a coverage–risk curve shows how the error rate among auto-published outputs
grows with coverage. Practical output: the threshold that keeps the critical-error rate below 5%,
and the share of outputs it auto-publishes.

**E4. Option-order bias (RQ4).** Every selection request is repeated in 8 orders: original, reversed
and 6 random permutations (fixed seed). We report how often the choice changes and how many initially
correct choices survive. Correction: average the probabilities over permutations; its effect on E1 is
reported as a separate row. This extends work on Jev's order sensitivity, which used English
benchmarks only, to Turkish MT evaluation.

**Optional.** Adding AnyJev and OpenAI Decisions; asking the error type in one step vs. two steps.

**Pilot (day 2).** Before the main runs, 20 traps are sent to every decision model. If a model is at
chance level on Turkish input, this is reported as a finding and the experiments focus on the other
model.

---

## Evaluation and reporting

The main metrics are pairwise accuracy on the trap set and the trap selection rate. BLEU, chrF and
COMET are reported for comparability but do not decide on their own.

| Metric | Measures | Setting |
| --- | --- | --- |
| BLEU | surface n-gram overlap | sacreBLEU; full signature in every table (tokenizer 13a, case, number of references) |
| chrF | character-level overlap; more sensitive to Turkish morphology | sacreBLEU chrF2 |
| COMET | neural, reference-based semantic similarity | fixed checkpoint name in the report |
| Pairwise accuracy | share of traps where the judge prefers the correct translation | per error type; all and fluent traps |
| Trap selection rate | share of trap tests where the trap is chosen | per method |
| Precision / recall / F1 | error detection by the audit questions | per error type |
| ECE, Brier | calibration of the probabilities | 10 equal-width bins |
| Coverage–risk | error rate among auto-published outputs vs. coverage | threshold sweep |
| Choice change rate | option-order bias | 8 presentations |

Pairwise accuracy:

$$
\text{Pairwise accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\left[\,P\!\left(y_i^{\text{good}}\right) > P\!\left(y_i^{\text{bad}}\right)\,\right]
$$

**Statistical significance.** Paired bootstrap with 1,000 resamples for BLEU, chrF and COMET
differences; McNemar's test for pairwise-accuracy and trap-rate differences. All numbers are the mean
± standard deviation over 3 seeds.

**Qualitative analysis.** At least 2 examples per error type, each showing the cue in the source, the
problematic span in the output, the error type, its effect on the reader, the CometKiwi score and the
judge's probability.

---

## Repository structure

```
judges-table/
├── configs/            # model, training and decision-model settings (YAML)
│   └── questions.yaml  # the shared question texts sent to every decision model
├── data/
│   ├── prepare_data.py # cleaning, grouped split, trap set, fluency tag, data card
│   ├── DATA_CARD.md
│   └── tatoeba/        # dev/test splits, test_refs.jsonl, traps.jsonl, stats.json
├── src/
│   ├── seq2seq/        # GRU + Bahdanau attention, training, beam search
│   ├── deciders/       # base.py (decide interface) + jev.py, laya.py, anyjev.py, openai.py
│   ├── rerank/         # CometKiwi QE re-ranking + V1, V2, V3
│   └── eval/           # BLEU/chrF/COMET, pairwise accuracy, ECE, order test, bootstrap
├── cache/              # raw JSON responses of the decision models (keyed by request hash)
├── results/            # tables (CSV) and figures
├── tests/              # pytest
├── demo/               # Gradio interface
├── Makefile
└── README.md
```

`train.tsv` (48 MB) and the raw Tatoeba files are not committed; `data/prepare_data.py` recreates them
exactly.

### File contracts

Team members hand work to each other only through these files.

| File | Produced by | Used by | Fields |
| --- | --- | --- | --- |
| `train.tsv`, `dev.tsv`, `test.tsv` | Member 1 | Members 2, 4 | `group_id`, `tr`, `en` |
| `test_refs.jsonl` | Member 1 | Member 4 | `id`, `tr`, `refs` |
| `traps.jsonl` | Member 1 | Members 3, 4, 5 | `id`, `type`, `group_id`, `tr`, `good`, `bad`, `refs`, `ppl_ratio`, `fluent` |
| `candidates.jsonl` | Member 2 | Members 3, 4 | `id`, `tr`, `candidates` (8, in beam order), `scores` |
| `decisions/<model>.jsonl` | Member 3 | Members 4, 5 | `id`, `model`, `question`, `answer`, `probabilities` |

### Reproducibility checklist

- [ ] Pinned versions: `typesafe/jev-1.14`, Laya checkpoint hash, AnyJev version and LLM checkpoint, `requirements.lock`
- [ ] Seeds in the configs; seq2seq trained with 3 seeds
- [ ] Every decision-model response cached under `cache/` by request hash; reruns make no API calls
- [ ] sacreBLEU signature in every table
- [ ] Group IDs of the grouped split committed
- [ ] `tests/test_metrics.py`: clipped n-gram precision, pairwise accuracy and ECE checked on hand-computed examples
- [ ] `tests/test_deciders.py`: every adapter returns the same answer schema (using cached examples)
- [ ] GitHub Actions: pytest + `make results` from the cache
- [ ] API keys only in `.env`; `.env` is in `.gitignore`

---

## How to run

### 1. Data (done)

Download **OPUS Tatoeba v2026-07-08, en–tr, Moses** from <https://opus.nlpl.eu/>, unzip it, then:

```
python data/prepare_data.py --tr Tatoeba.en-tr.tr --en Tatoeba.en-tr.en --out data/tatoeba --fluency
```

`--fluency` needs `torch` and `transformers` (preinstalled on Colab); without it, everything except the
fluency tag is produced with the Python standard library only.

### 2. Everything else (in progress)

```
make results   # trains/loads models, runs E1–E4 from the cache, writes results/
```

---

## Demo

A Gradio interface: enter a Turkish sentence and see the 8 candidates, each decision model's choice
and probabilities, and the error flags side by side. The demo can also run from the cache in case of
network problems.

---

## Team and timeline

| Member | Role | Tasks | Delivers |
| --- | --- | --- | --- |
| Member 1 | Data | cleaning, grouped split, trap set, fluency tag, manual check, data card | `train/dev/test.tsv`, `test_refs.jsonl`, `traps.jsonl` ✅ |
| Member 2 | Seq2seq | SentencePiece, GRU + Bahdanau attention, 3 seeds, no-attention ablation, beam-8 candidates, attention heat maps | `candidates.jsonl` |
| Member 3 | Decision models | `decide()` interface, Laya and Jev adapters, cache, day-2 pilot, V1/V2/V3 | `decisions/*.jsonl` |
| Member 4 | Evaluation | sacreBLEU/chrF/COMET, CometKiwi baseline, pairwise accuracy, E1 trap test, bootstrap and McNemar, E1–E2 tables | `results/*.csv` |
| Member 5 | Analysis and delivery | E3 calibration, E4 order test, repo and CI, README, Gradio demo, presentation | repo, demo, slides |

| Day | Phase | Checkpoint |
| --- | --- | --- |
| 1 | Setup: data download, cleaning, split, trap set; seq2seq training starts | data ready ✅ |
| 2 | Baseline and pilot: beam candidates, CometKiwi, Laya + Jev pilot, cache | pilot passed |
| 3 | New method: V1–V3, E1 results, trap test | |
| 4–5 | Analysis: E2, E3, E4, tables and figures | all tables filled |
| 6–7 | Delivery: README, CI, demo, slides, rehearsal | |

If the seq2seq candidates are not ready on day 2, the project continues from day 3 with the n-best
candidates of `opus-mt-tr-en`; the seq2seq model is still reported as the baseline.

---

## Risks and limitations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| A decision model is at chance level on Turkish | weak results for that model | detected in the day-2 pilot; reported as a finding |
| Some trap rules produce ungrammatical English | a judge may catch traps from form, not meaning | GPT-2 fluency tag; results reported on fluent traps too |
| Rule-based traps may be easier than real errors | optimistic results | stated in the report; qualitative analysis of the seq2seq model's own errors |
| Seq2seq training is late or its candidates are poor | little to re-rank | continue with `opus-mt-tr-en` n-best candidates |
| CometKiwi licence approval is delayed | QE baseline missing | request on day 1; fall back to an older COMET QE model |
| AnyJev or OpenAI Decisions unavailable | 2 models instead of 4 | optional by design; stated as a limitation |
| API limits or cost | incomplete runs | caching; no request is sent twice; cost measured in the pilot |
| Tatoeba is part of OPUS | `opus-mt-tr-en` may have seen test sentences | stated as a limitation |

Further limitations: Tatoeba sentences are short and conversational, so results may not transfer to
long or domain-specific text.

---

## References

**Quality estimation and re-ranking**
- Fernandes et al. (2022). [Quality-Aware Decoding for Neural Machine Translation](https://arxiv.org/abs/2205.00978)
- Rei et al. (2022). [CometKiwi](https://arxiv.org/abs/2209.06243)
- [Beyond Ranking: Are Decision Models Calibrated Relevance Scorers?](https://arxiv.org/pdf/2611.11480)

**Decision models**
- [Jev API documentation (AI/ML API)](https://docs.aimlapi.com/api-references/decision-models/typesafe/jev.md)
- [Laya model card (Hugging Face)](https://huggingface.co/aaroncool9/laya)
- [AnyJev (PyPI)](https://pypi.org/project/anyjev/)
- [OpenAI Decisions, Vercel AI Gateway documentation](https://vercel.com/docs/ai-gateway/sdks-and-apis/openai-decisions)
- [Understanding Jev-Style System One Models: Does Structure Reduce Selection Bias?](https://arxiv.org/pdf/2610.35826)
- [Do System One Decisions Add Up? A Study of Probabilistic Coherence](https://arxiv.org/pdf/2609.33971)
- [Laya as a Typed Probabilistic Assessor](https://arxiv.org/pdf/2609.33843)

**Translation and evaluation**
- Bahdanau et al. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- Papineni et al. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)
- Post (2018). [A Call for Clarity in Reporting BLEU Scores](https://arxiv.org/abs/1804.08771)
- Rei et al. (2020). [COMET: A Neural Framework for MT Evaluation](https://arxiv.org/abs/2009.09025)
- [OPUS parallel corpus collection (Tatoeba)](https://opus.nlpl.eu/)
