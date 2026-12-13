# Individual contribution — Berk Ötün

- **Student name:** Berk Ötün
- **Student ID:** 220901605
- **GitHub account:** berkotun
- **Project role:** Translation routes (Member 2): reverse direction, beyond-BLEU analysis and translation bonuses in Project 4; seq2seq baseline in the first version
- **Project 4 pair:** FLORES-200, North Azerbaijani (`azj_Latn`) ↔ Turkish (`tur_Latn`), `facebook/nllb-200-distilled-600M`

## Project 4: North Azerbaijani ↔ Turkish (2026-12-13)

The Project 4 announcement of 12 Dec required a direction with two non-English endpoints, a direct
vs English-pivot comparison with one checkpoint (`facebook/nllb-200-distilled-600M`) and BLEU as a
floor. Beyza Eser froze the FLORES-200 test set and ran the forward baseline (North Azerbaijani →
Turkish). I built everything on top of her procedure without changing it: the same checkpoint
revision, four beams, seed 20261212, one sentence per call and no truncation.

**Member 1's data part, on Meltem's request.** Meltem Çelik was away that weekend and asked me in the
team group (12 Dec, 22:38) to update her data part. I prepared the reverse-direction and dev sets,
the FLORES English for step-1 diagnosis, the Turkish and Azerbaijani traps (with one rule revision
after reading the first output), the blank blind bilingual review sheet and the kappa script, and
later confirmed the AI pre-check of 80 traps (below). Details are in her contribution file.

**My part (`src/translate/`).**
- `nllb.py` and `reverse_routes.py`: the reverse direction Turkish → Azerbaijani (bonus) on the frozen
  mirror test set, resumable, with metrics, blinded judge packets for three rounds and audit requests.
- `beyond_bleu.py`: BLEU with the forward signature, spBLEU, chrF, chrF++, optional COMET, paired
  bootstrap, length buckets, the calibration items, pivot step 1 against the FLORES English, and a
  lost-number check (a digit number of the source missing from the output, also when spelled out).
- `finetune_tagged.py` (bonus): a LoRA adapter on the frozen checkpoint, trained with NLLB's tags in
  both directions on OPUS Azerbaijani–Turkish data with every FLORES sentence removed, selected on
  FLORES dev only, and run as a third route.
- `cross_group_test.py` (bonus): language-independent checks any group can run on its pair.
- `colab_p4_member2.ipynb` and `tests/test_translate_p4.py` (fake translator, no download).

**Results (frozen FLORES-200 devtest, 1,012 items per direction).** I ran the reverse direction,
the adapter and all analyses on a Colab T4 on 13 Dec.
- Direct vs pivot: Azerbaijani → Turkish BLEU 12.87 vs 12.63 (paired bootstrap p = 0.24), chrF++
  42.38 vs 41.93 (p = 0.046); Turkish → Azerbaijani BLEU 11.05 vs 10.61 (p = 0.038), chrF++ 38.63 vs
  38.15 (p = 0.015). The direct route is never worse and is significantly better into Azerbaijani;
  into Turkish BLEU cannot separate the two routes, which is why BLEU is only the floor.
- Facts: a digit number of the source is lost on 9 direct vs 18 pivot outputs into Turkish and 16 vs
  22 into Azerbaijani. Where the pivot loses by more than 5 chrF++, its English step is below average
  (step-1 BLEU 23.1 from Azerbaijani vs 36.4 from Turkish), so many pivot errors start in step 1.
- Bonus adapter (LoRA, 1.39% of the parameters, 10,755 OPUS TED2020 pairs, 15 minutes): into
  Azerbaijani chrF++ +1.38 (p < 0.001), BLEU +0.56 (p = 0.013) and 9 instead of 16 lost numbers; into
  Turkish no gain (chrF++ +0.08, BLEU −0.75). Dev scores fell after step 1,000 of 1,345 (over-fitting
  on small out-of-domain data), so step 1,000 was kept. The weights (34.7 MB, sha256 `a577c5e7…`)
  are in `results/p4/adapter/weights/` with a README on loading them on the frozen checkpoint.
- Bonus cross-group test: run on both of our directions and on Arabic → Indonesian (100 items).
- Full tables: `results/p4/beyond_bleu/SCORES.md`; summary: `src/translate/README.md`.

**Hand-off.**
- The reverse direction's judge packets (three rounds) are in `results/p4/reverse_tur_azj/judge/`.
  The private A/B key is not in the repository (`.gitignore`); I sent it only to Asya Oral, who
  decodes the judge answers, on 13 Dec, with the note not to show it to the judge or the reviewers.
- Trap check (Member 1's part): I confirmed the AI pre-check of 80 traps row by row with the AI
  suggestions visible (meaning changed 80/80, grammatical 77/80; rows 24, 32 and 76 are ungrammatical)
  and corrected the AI note on row 24. It is a confirmation, not an independent annotation.

**Problems and how I solved them.**
- The first traps broke grammar (wrong suffix after a changed number, negation next to *hiç/heç*,
  omissions that cut a sentence in half); I tightened the rules and rebuilt them before any check.
- The adapter weights were first only on the Colab runtime; I saved and committed them before closing
  it, so the bonus model can be loaded and checked.
- Installing COMET on Colab clashed with an installed library and stopped that optional cell; the
  committed scores do not use COMET, and I left it out rather than change the environment of the run.

## First version: Turkish → English seq2seq on Tatoeba (2026-12-09 to 12-10, superseded)

This was my part of the first version of the project. After the announcement of 12 Dec it is no longer
used for the Project 4 results; the code stays in `src/seq2seq/` as the first version's work.

### Scope of my work (2026-12-09)

I built the translation model that the whole Judges' Table pipeline starts from: a GRU encoder–decoder
with Bahdanau attention, trained from scratch on Member 1's Tatoeba TR→EN split. Beam search on this
model produces up to 8 candidate translations per test sentence, and those candidates are what
CometKiwi and the decision models (Laya, JEV, …) re-rank and audit. My main deliverable for the team is
`data/tatoeba/candidates.jsonl`, in the format fixed in the file contracts
(`id, tr, candidates, scores, model`).

### Implementation (`src/seq2seq/`)

- **`data.py`:** reads the splits and multi-reference test file, trains a shared SentencePiece BPE model
  (16k vocabulary, Turkish and English together), length-sorted batching and padding.
- **`model.py`:** 2-layer bidirectional GRU encoder (hidden 512, embeddings 256), additive (Bahdanau)
  attention, GRU-cell decoder with a deep output layer, greedy decoding and batched beam search with a
  length penalty ((5 + len) / 6)^0.6. A `--no-attention` switch replaces the attention context with a
  fixed encoder summary, for the ablation. The model has 48.0 M parameters.
- **`train.py`:** Adam (lr 1e-3), label smoothing 0.1, dropout 0.3, gradient clipping 1.0, batch 128,
  mixed precision on GPU. After every epoch it measures greedy BLEU on 2,000 dev sources (all references),
  halves the learning rate when dev BLEU stalls, and keeps the best checkpoint. Checkpoints go to
  Google Drive and `--resume` continues a run after a Colab disconnect.
- **`generate.py`:** beam 8 over all 31,688 test sources, keeping up to 8 unique strings per source;
  resumable, about 17 sentences per second on a T4 (≈ 31 minutes per run).
- **`evaluate.py`:** sacreBLEU BLEU and chrF of the first candidate against all references, overall
  and by source length (1–5, 6–10, 11–15, 16+ words), and mean ± sd over seeds.
- **`plot_attention.py`:** attention heat maps for trap sentences and custom sentences.
- **`colab_seq2seq.ipynb`:** the whole workflow as a Colab notebook.
- **`tests/test_seq2seq.py`:** 5 unit tests (target shifting, batching, output shapes, padding
  invariance, and a copy task the model must learn with beam outputs sorted by score). All 5 pass
  locally and on Colab.

### Runs and results

I trained three attention models (seeds 1, 2, 3; 12 epochs each, about 5.6 minutes per epoch on a T4)
and one model without attention (seed 1).

| Run | Epochs | Best dev BLEU (greedy) |
| --- | --- | --- |
| `attn_seed1` | 12 | 39.49 |
| `attn_seed2` | 12 | 42.58 |
| `attn_seed3` | 12 | 39.51 |
| `noattn_seed1` | 12 | 41.05 |

Test results of `attn_seed1` (beam 8, first candidate, 31,688 sources, multi-reference):

| Source length | Sentences | BLEU | chrF |
| --- | --- | --- | --- |
| all | 31,688 | 47.04 | 62.26 |
| 1–5 | 21,299 | 51.57 | 65.55 |
| 6–10 | 9,833 | 44.07 | 60.38 |
| 11–15 | 493 | 20.10 | 40.36 |
| 16+ | 63 | 8.63 | 27.46 |

Attention seeds (mean ± sd over seeds 1–3) against the model without attention (seed 1), same test set:

| Source length | Attention, 3 seeds BLEU | No attention BLEU | Attention, 3 seeds chrF | No attention chrF |
| --- | --- | --- | --- | --- |
| all | 48.09 ± 1.90 | 48.20 | 63.30 ± 1.66 | 62.39 |
| 1–5 | 52.57 ± 1.78 | 54.66 | 66.56 ± 1.53 | 67.33 |
| 6–10 | 45.22 ± 2.11 | 43.20 | 61.46 ± 1.83 | 58.87 |
| 11–15 | 20.99 ± 1.80 | 14.16 | 41.14 ± 1.55 | 33.86 |
| 16+ | 10.54 ± 2.49 | 6.00 | 29.74 ± 3.26 | 24.15 |

Per seed (all sentences): seed 1 BLEU 47.04 / chrF 62.26, seed 2 50.29 / 65.21, seed 3 46.95 / 62.42.

**Findings**

- **Attention matters for longer sentences, not for short ones.** Overall, the model without attention
  is as good as the attention models (BLEU 48.20 vs 48.09 ± 1.90) and even slightly better on 1–5 word
  sources, which are two thirds of the test set. From 6 words on, attention wins, and the gap grows with
  length: +2.0 BLEU on 6–10, +6.8 on 11–15 and +4.5 on 16+ words (chrF: +2.6, +7.3, +5.6). With a
  fixed-size sentence summary the decoder loses information on long inputs, which is the problem
  attention was designed to solve. The overall score hides this because Tatoeba sentences are short; only 556 of 31,688 test sources
  have more than 10 words, so the long-sentence buckets are small and their numbers are noisy.
- **Quality drops sharply with sentence length.** For the attention models BLEU falls from 52.6 on
  1–5 word sources to 10.5 on 16+ word sources (seed 1: 51.6 to 8.6). Most Tatoeba sentences are short, so the overall score is driven by the short ones.
- **The learning-rate schedule, not the seed, explains most of the gap between seeds.** In seed 2 dev
  BLEU stalled at epochs 6–7, the learning rate was halved (1e-3 → 5e-4), and dev BLEU jumped from 37.6
  to 41.5 in the next epoch. Seeds 1 and 3 kept improving slowly, so their learning rate stayed at
  1e-3 (seed 3 was halved only after its last epoch). On the test set seed 2 is also clearly better
  (BLEU 50.29 vs 47.04 and 46.95). This also means the models were still improving at 12 epochs and are not fully converged;
  a fixed decay schedule or more epochs would probably raise all seeds. The model without
  attention never had its learning rate reduced either and was still gaining at epoch 12
  (dev BLEU 40.5 → 41.0).
- **The baseline makes exactly the kinds of errors the judges should catch.** Examples from the trap
  sources: "Tom Mary'ye onun gerçekten cevap vermek istemediği bir soru sordu." → "Tom asked Mary if she
  really wanted to answer." (the negation is lost), "O, hırsızlık şüphesi altında." → "She's under the
  thief." (meaning changed), "Saat beşte çay molamız var." → "We have tea to five at five." (repetition).
  These are fluent-looking outputs with wrong meaning, which supports the motivation for re-ranking and
  auditing the beam candidates.

### Hand-off to the team

- `data/tatoeba/candidates.jsonl` comes from `attn_seed1`. I fixed the hand-off seed to seed 1 instead
  of selecting the best dev BLEU seed, because seed 1's candidates were ready first and the Colab GPU
  quota ran out before the other runs had finished. Seed 2 is better (dev BLEU 42.58 vs 39.49, test BLEU 50.29 vs 47.04); its
  candidates stay in the team Google Drive (`runs/attn_seed2/test_candidates.jsonl`) for comparison.
- `results/seq2seq_bleu.csv` (BLEU/chrF per run, per length bucket and mean ± sd, with sacreBLEU
  signatures), `results/seq2seq_runs/` (config and per-epoch metrics of every run) and
  `results/attention/` (heat maps).

### Problems and how I solved them

- **Colab disconnects and the free GPU quota.** The quota ran out after seed 1, seed 2 and most of
  seed 3. Because every checkpoint is saved to Google Drive, I continued the remaining runs with
  `--resume` from the last finished epoch (seed 3 resumed from epoch 9) instead of starting again.
- **Seed 2 restart.** Seed 2 was interrupted during its first epoch and restarted from scratch with the
  same seed, which is why its `metrics.jsonl` lists epoch 1 twice.
- **Checking that the model can learn at all.** Before the long runs I trained the model on a small
  copy task; with a fixed learning rate it reproduced 60 / 60 sequences exactly, which confirmed that
  the encoder, attention, decoder and beam search are wired correctly.

The following are not my responsibility and are assigned to other team members: the data pipeline and
trap set (Member 1), the decision-model adapters (Member 3), the evaluation including the E1 trap test
(Member 4), and calibration, order-bias analysis, demo and presentation (Member 5). The final README
and the presentation remain shared deliverables.

## Attribution limitations

Project 4: the code, tests, notebook and this text were prepared with AI assistance under my
direction. I ran the reverse direction, the adapter training and all analyses myself on Google Colab,
checked the logs and outputs against the frozen sets, and committed the work from my own GitHub
account. The trap check is a confirmation of an AI pre-check, not an independent human annotation.
FLORES-200 is a public benchmark and NLLB may have seen related text; the test sets were frozen with
hashes before any output was produced, and the adapter's training data had every FLORES sentence
removed.

First version: the seq2seq code and text were prepared with AI assistance under my direction, and I
ran all training, generation and evaluation myself. The model is a small baseline trained from
scratch on Tatoeba only; it is not meant to compete with pretrained MT systems. Dev BLEU for model
selection uses greedy decoding on 2,000 dev sources, while test results use beam 8, so the two numbers
are not directly comparable. Each configuration was trained for a fixed 12 epochs because of the
limited GPU time.

## Evidence

- Project 4 commits on `main` in `meltemcelik/judges-table`: `ef18911` (Member 1 data part, on
  Meltem's request), `3e39d4c` (tools), `89c7841` (results), `8ddc307` (adapter weights), `919598e`
  (status update), `a8aef5d` and `a23d344` (trap confirmation).
- `src/translate/`, `tests/test_translate_p4.py`, `results/p4/reverse_tur_azj/`, `results/p4/adapter/`,
  `results/p4/beyond_bleu/`, `results/p4/cross_group/` and this file's Git history.
- Reproduce: open `src/translate/colab_p4_member2.ipynb` on a T4 GPU and run the cells in order.
