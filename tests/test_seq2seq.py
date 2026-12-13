"""Unit tests for the seq2seq baseline (CPU, a few seconds; no data files needed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="seq2seq tests need torch (not in the lightweight judge .venv)")
import torch.nn as nn  # noqa: E402

from src.seq2seq.data import BOS, EOS, PAD, collate, make_batches
from src.seq2seq.model import Seq2Seq

VOCAB = 20


def toy_pairs(n=40, seed=0):
    """Copy task on random token sequences (ids 4..19)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(n):
        seq = rng.integers(4, VOCAB, size=rng.integers(2, 6)).astype(np.int16)
        pairs.append((seq, seq.copy()))
    return pairs


def test_collate_adds_bos_and_eos():
    pairs = [(np.array([5, 6], np.int16), np.array([7, 8, 9], np.int16))]
    src, lens, tgt_in, tgt_out = collate(pairs, [0], "cpu")
    assert src.tolist() == [[5, 6]] and lens.tolist() == [2]
    assert tgt_in.tolist() == [[BOS, 7, 8, 9]]
    assert tgt_out.tolist() == [[7, 8, 9, EOS]]


def test_batches_cover_every_pair_once():
    pairs = toy_pairs(37)
    idx = sorted(i for b in make_batches(pairs, 8, seed=1) for i in b)
    assert idx == list(range(37))


def test_forward_shapes_with_and_without_attention():
    pairs = toy_pairs(6)
    src, lens, tgt_in, _ = collate(pairs, list(range(6)), "cpu")
    for attention in (True, False):
        model = Seq2Seq(VOCAB, emb=8, hid=16, enc_layers=2, att_dim=8, dropout=0.0,
                        use_attention=attention)
        logits = model(src, lens, tgt_in)
        assert logits.shape == (6, tgt_in.size(1), VOCAB)


def test_padding_does_not_change_the_encoding():
    torch.manual_seed(0)
    model = Seq2Seq(VOCAB, emb=8, hid=16, enc_layers=1, att_dim=8, dropout=0.0).eval()
    short = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, PAD, PAD]])
    a, _ = model.encode(short, torch.tensor([3]))
    b, _ = model.encode(padded, torch.tensor([3]))
    assert torch.allclose(a["summary"], b["summary"], atol=1e-6)


def test_model_learns_copy_task_and_beam_is_sorted():
    torch.manual_seed(0)
    pairs = toy_pairs(40)
    model = Seq2Seq(VOCAB, emb=16, hid=32, enc_layers=1, att_dim=16, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    for epoch in range(60):
        for idx in make_batches(pairs, 10, seed=epoch):
            src, lens, tgt_in, tgt_out = collate(pairs, idx, "cpu")
            loss = loss_fn(model(src, lens, tgt_in).reshape(-1, VOCAB), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    correct = 0
    for src_ids, tgt_ids in pairs:
        hyps = model.beam_search(src_ids.tolist(), beam_size=4, n_best=4, return_attention=True)
        scores = [h["score"] for h in hyps]
        assert scores == sorted(scores, reverse=True)
        best = hyps[0]
        assert all(abs(w.sum().item() - 1) < 1e-4 for w in best["attention"])
        correct += best["ids"] == tgt_ids.tolist()
    assert correct >= 36, f"only {correct}/40 copied correctly"
