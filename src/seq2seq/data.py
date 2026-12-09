"""Data loading, SentencePiece and batching for the seq2seq baseline."""
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def read_tsv(path):
    """Read a prepare_data.py split: header line, then group_id \\t tr \\t en."""
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                rows.append(tuple(parts))
    return rows


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def group_refs(rows):
    """[(gid, tr, en)] -> [(gid, tr, [en, ...])] keeping the first Turkish form per group."""
    groups = defaultdict(list)
    first_tr = {}
    for gid, tr, en in rows:
        first_tr.setdefault(gid, tr)
        if en not in groups[gid]:
            groups[gid].append(en)
    return [(g, first_tr[g], groups[g]) for g in groups]


# --------------------------------------------------------------------------
# SentencePiece: one shared BPE vocabulary for Turkish and English
# --------------------------------------------------------------------------
def train_sentencepiece(rows, model_prefix, vocab_size=16000, sample_size=1_000_000):
    import sentencepiece as spm

    Path(model_prefix).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        for _, tr, en in rows:
            f.write(tr + "\n")
            f.write(en + "\n")
        text_path = f.name
    spm.SentencePieceTrainer.train(
        input=text_path,
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        input_sentence_size=sample_size,
        shuffle_input_sentence=True,
        num_threads=4,
    )
    Path(text_path).unlink(missing_ok=True)


def load_sentencepiece(model_path):
    import sentencepiece as spm

    return spm.SentencePieceProcessor(model_file=str(model_path))


def encode_pairs(sp, rows, max_len=None):
    """Return a list of (src_ids, tgt_ids) as int16 arrays; drop pairs longer than max_len."""
    src = sp.encode([tr for _, tr, _ in rows])
    tgt = sp.encode([en for _, _, en in rows])
    pairs, dropped = [], 0
    for s, t in zip(src, tgt):
        if max_len and (len(s) > max_len or len(t) > max_len):
            dropped += 1
            continue
        pairs.append((np.asarray(s, dtype=np.int16), np.asarray(t, dtype=np.int16)))
    return pairs, dropped


# --------------------------------------------------------------------------
# Batching: batches of similar source length, shuffled every epoch
# --------------------------------------------------------------------------
def make_batches(pairs, batch_size, shuffle=True, seed=0):
    order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i][0]), len(pairs[i][1])))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def collate(pairs, idx, device):
    """Pad one batch. tgt_in = BOS + y, tgt_out = y + EOS."""
    srcs = [pairs[i][0] for i in idx]
    tgts = [pairs[i][1] for i in idx]
    b = len(idx)
    s_len = max(len(s) for s in srcs)
    t_len = max(len(t) for t in tgts) + 1
    src = torch.full((b, s_len), PAD, dtype=torch.long)
    tgt_in = torch.full((b, t_len), PAD, dtype=torch.long)
    tgt_out = torch.full((b, t_len), PAD, dtype=torch.long)
    lens = torch.tensor([len(s) for s in srcs], dtype=torch.long)
    for k, (s, t) in enumerate(zip(srcs, tgts)):
        src[k, :len(s)] = torch.from_numpy(s.astype(np.int64))
        tt = torch.from_numpy(t.astype(np.int64))
        tgt_in[k, 0] = BOS
        tgt_in[k, 1:len(t) + 1] = tt
        tgt_out[k, :len(t)] = tt
        tgt_out[k, len(t)] = EOS
    return src.to(device), lens.to(device), tgt_in.to(device), tgt_out.to(device)


def pad_sources(id_lists, device):
    b = len(id_lists)
    s_len = max(1, max(len(s) for s in id_lists))
    src = torch.full((b, s_len), PAD, dtype=torch.long)
    for k, s in enumerate(id_lists):
        if len(s):
            src[k, :len(s)] = torch.tensor(s, dtype=torch.long)
    lens = torch.tensor([max(1, len(s)) for s in id_lists], dtype=torch.long)
    return src.to(device), lens.to(device)
