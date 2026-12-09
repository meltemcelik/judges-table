# src/seq2seq

GRU encoder–decoder with Bahdanau attention: the baseline of Judges' Table and the source of the
8 candidate translations that the decision models and CometKiwi re-rank.

Owner: Member 2 (Berk)

## Files

| File | What it does |
| --- | --- |
| `data.py` | reads the splits, trains/loads the shared SentencePiece BPE model, batching |
| `model.py` | encoder, Bahdanau attention, decoder, greedy decoding, beam search |
| `train.py` | training with label smoothing, early stopping on dev BLEU, checkpoints, `--resume` |
| `generate.py` | beam search (beam 8) → `candidates.jsonl` for Members 3 and 4; resumable |
| `evaluate.py` | BLEU/chrF of the first candidate (multi-reference), by source length, mean ± sd over seeds |
| `plot_attention.py` | attention heat maps, e.g. for negation traps |
| `colab_seq2seq.ipynb` | the whole workflow below as a Colab notebook |
| `../../tests/test_seq2seq.py` | 5 unit tests (batching, padding, shapes, a copy task the model must learn, beam ordering) |

## Model

| Component | Setting |
| --- | --- |
| Tokenisation | shared SentencePiece BPE for Turkish and English, 16k vocabulary |
| Encoder | 2-layer bidirectional GRU, hidden 512, embeddings 256 |
| Decoder | GRU cell (hidden 512) fed with [embedding; context], deep output over [state; context; embedding] |
| Attention | Bahdanau (additive), attention size 512; `--no-attention` uses the encoder summary as a fixed context |
| Training | Adam 1e-3, label smoothing 0.1, dropout 0.3, gradient clip 1.0, batch 128, mixed precision on GPU |
| Model selection | greedy BLEU on 2,000 dev sources (all references); LR halved when it stalls; early stop after 3 epochs without gain |
| Decoding | beam 8, length penalty ((5 + len) / 6)^0.6, unique strings, up to 8 per source |

## Runs

| Run | Command flag | Purpose |
| --- | --- | --- |
| `attn_seed1`, `attn_seed2`, `attn_seed3` | `--seed 1/2/3` | baseline, mean ± sd over seeds |
| `noattn_seed1` | `--no-attention --seed 1` | attention ablation |

`candidates.jsonl` for the team comes from `attn_seed1` (fixed hand-off seed; its candidates were ready first).
Results of all runs are in `results/seq2seq_bleu.csv`; see `contributions/` for the analysis.

## Output contract: `candidates.jsonl`

One line per test source (31,688 lines from `data/tatoeba/test_refs.jsonl`):

```json
{"id": "g123456", "tr": "...", "candidates": ["...", "..."], "scores": [-0.41, -0.57], "model": "attn_seed1"}
```

- `candidates`: up to 8 unique strings in beam order; the first one is the baseline output.
- `scores`: length-normalised log-probabilities (higher is better).

## Colab (GPU)

Runtime → Change runtime type → **T4 GPU**. Checkpoints go to Google Drive so a disconnect does not
lose training.

```python
# 1. Code, data and Drive
!git clone https://github.com/meltemcelik/judges-table.git
%cd judges-table
!pip -q install sentencepiece sacrebleu
from google.colab import drive
drive.mount("/content/drive")
RUNS = "/content/drive/MyDrive/judges-table/runs"
# upload train.tsv (from the team Drive) into data/tatoeba/ before training
```

```python
# 2. Train (add --resume to continue after a disconnect; the "step 500" log line shows the speed)
!python -m src.seq2seq.train --run-dir {RUNS}/attn_seed1 --spm-model {RUNS}/spm/tr_en_bpe16k.model --seed 1
!python -m src.seq2seq.train --run-dir {RUNS}/attn_seed2 --spm-model {RUNS}/spm/tr_en_bpe16k.model --seed 2
!python -m src.seq2seq.train --run-dir {RUNS}/attn_seed3 --spm-model {RUNS}/spm/tr_en_bpe16k.model --seed 3
!python -m src.seq2seq.train --run-dir {RUNS}/noattn_seed1 --spm-model {RUNS}/spm/tr_en_bpe16k.model --seed 1 --no-attention
```

```python
# 3. Candidates for every run (resumable), then evaluation
for run in ["attn_seed1", "attn_seed2", "attn_seed3", "noattn_seed1"]:
    !python -m src.seq2seq.generate --ckpt {RUNS}/{run}/best.pt --out {RUNS}/{run}/test_candidates.jsonl
!python -m src.seq2seq.evaluate --candidates {RUNS}/attn_seed1/test_candidates.jsonl {RUNS}/attn_seed2/test_candidates.jsonl {RUNS}/attn_seed3/test_candidates.jsonl {RUNS}/noattn_seed1/test_candidates.jsonl --out results/seq2seq_bleu.csv
```

```python
# 4. Hand-off file (best attention seed) and attention heat maps
!cp {RUNS}/attn_seed1/test_candidates.jsonl data/tatoeba/candidates.jsonl   # use the best seed
!python -m src.seq2seq.plot_attention --ckpt {RUNS}/attn_seed1/best.pt --traps data/tatoeba/traps.jsonl --types negation role number --per-type 2
!python -m src.seq2seq.plot_attention --ckpt {RUNS}/attn_seed1/best.pt --sentences "Yarın toplantıya katılmayacağım."
```

Commit `data/tatoeba/candidates.jsonl`, `results/seq2seq_bleu.csv`, `results/attention/` and each run's
`config.json` and `metrics.jsonl`. Checkpoints (`*.pt`) stay on Drive.
