"""GRU encoder-decoder with Bahdanau (additive) attention, greedy and beam search.

Encoder : bidirectional GRU (enc_layers), outputs of size 2*hid.
Decoder : GRUCell fed with [embedding; context]; deep output over [state; context; embedding].
Attention: Bahdanau et al. (2015), computed from the previous decoder state.
No-attention ablation: the context is the encoder's final summary, the same at every step.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import BOS, EOS, PAD

NEG_INF = -1e4  # large negative that is still safe in float16


class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid, layers, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = nn.GRU(emb, hid, num_layers=layers, bidirectional=True, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.bridge = nn.Linear(2 * hid, hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, src, lens):
        x = self.drop(self.emb(src))
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        summary = torch.cat([h[-2], h[-1]], dim=-1)          # last layer, forward + backward
        init = torch.tanh(self.bridge(summary))               # initial decoder state
        return out, summary, init


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, att_dim):
        super().__init__()
        self.w_enc = nn.Linear(enc_dim, att_dim, bias=False)
        self.w_dec = nn.Linear(dec_dim, att_dim, bias=True)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def project(self, enc_out):
        return self.w_enc(enc_out)

    def forward(self, dec_h, enc_proj, enc_out, mask):
        scores = self.v(torch.tanh(enc_proj + self.w_dec(dec_h).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(~mask, NEG_INF)
        weights = torch.softmax(scores.float(), dim=-1).to(enc_out.dtype)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab, emb, enc_dim, hid, att_dim, dropout, use_attention):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = nn.GRUCell(emb + enc_dim, hid)
        self.attn = BahdanauAttention(enc_dim, hid, att_dim) if use_attention else None
        self.out = nn.Linear(hid + enc_dim + emb, vocab)
        self.drop = nn.Dropout(dropout)

    def step(self, y_prev, h, enc):
        """One decoding step. enc = dict from Seq2Seq.encode (already expanded to the batch)."""
        e = self.drop(self.emb(y_prev))
        if self.attn is not None:
            ctx, weights = self.attn(h, enc["proj"], enc["out"], enc["mask"])
        else:
            ctx, weights = enc["summary"], None
        h = self.rnn(torch.cat([e, ctx], dim=-1), h)
        logits = self.out(self.drop(torch.cat([h, ctx, e], dim=-1)))
        return logits, h, weights


class Seq2Seq(nn.Module):
    def __init__(self, vocab, emb=256, hid=512, enc_layers=2, att_dim=512, dropout=0.3,
                 use_attention=True):
        super().__init__()
        self.config = dict(vocab=vocab, emb=emb, hid=hid, enc_layers=enc_layers,
                           att_dim=att_dim, dropout=dropout, use_attention=use_attention)
        self.encoder = Encoder(vocab, emb, hid, enc_layers, dropout)
        self.decoder = Decoder(vocab, emb, 2 * hid, hid, att_dim, dropout, use_attention)

    def encode(self, src, lens):
        out, summary, init = self.encoder(src, lens)
        enc = {"out": out, "summary": summary, "mask": src != PAD}
        enc["proj"] = self.decoder.attn.project(out) if self.decoder.attn is not None else None
        return enc, init

    def forward(self, src, lens, tgt_in):
        """Teacher-forced logits of shape (batch, tgt_len, vocab)."""
        enc, h = self.encode(src, lens)
        logits = []
        for t in range(tgt_in.size(1)):
            step_logits, h, _ = self.decoder.step(tgt_in[:, t], h, enc)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    # ----------------------------------------------------------------------
    @torch.no_grad()
    def greedy(self, src, lens, max_len=80):
        enc, h = self.encode(src, lens)
        y = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
        outputs, done = [], torch.zeros_like(y, dtype=torch.bool)
        for _ in range(max_len):
            logits, h, _ = self.decoder.step(y, h, enc)
            y = logits.argmax(-1)
            outputs.append(y)
            done |= y == EOS
            if done.all():
                break
        seqs = torch.stack(outputs, dim=1).tolist()
        return [s[:s.index(EOS)] if EOS in s else s for s in seqs]

    @torch.no_grad()
    def beam_search(self, src_ids, beam_size=8, n_best=8, max_len=80, alpha=0.6,
                    return_attention=False):
        """Beam search for one sentence.

        Returns up to n_best hypotheses as dicts {"ids", "score", "attention"} sorted by the
        length-normalised log-probability score / ((5 + len) / 6) ** alpha (Wu et al., 2016).
        """
        device = next(self.parameters()).device
        src = torch.tensor([src_ids or [EOS]], dtype=torch.long, device=device)
        lens = torch.tensor([src.size(1)], dtype=torch.long, device=device)
        enc1, h = self.encode(src, lens)

        def expand(enc, k):
            return {key: (None if v is None else v.expand(k, *v.shape[1:]).contiguous())
                    for key, v in enc.items()}

        lp = lambda n: ((5.0 + n) / 6.0) ** alpha
        tokens = torch.full((1, 1), BOS, dtype=torch.long, device=device)
        scores = torch.zeros(1, device=device)
        attn_hist = [[]]
        finished = []
        vocab = self.config["vocab"]

        for t in range(max_len):
            k = tokens.size(0)
            enc = expand(enc1, k)
            logits, h_new, weights = self.decoder.step(tokens[:, -1], h, enc)
            logp = torch.log_softmax(logits.float(), dim=-1)
            logp[:, 0] = float("-inf")                       # never emit PAD
            cand = (scores.unsqueeze(1) + logp).view(-1)
            top_scores, top_idx = cand.topk(min(2 * beam_size, cand.numel()))
            new_tokens, new_scores, new_h, new_attn = [], [], [], []
            for sc, idx in zip(top_scores.tolist(), top_idx.tolist()):
                b, w = divmod(idx, vocab)
                attn_b = attn_hist[b] + ([weights[b].float().cpu()] if (return_attention and weights is not None) else [])
                if w == EOS:
                    finished.append({"ids": tokens[b, 1:].tolist(), "raw": sc,
                                     "score": sc / lp(t + 1), "attention": attn_b})
                else:
                    new_tokens.append(torch.cat([tokens[b], tokens.new_tensor([w])]))
                    new_scores.append(sc)
                    new_h.append(h_new[b])
                    new_attn.append(attn_b)
                if len(new_tokens) == beam_size:
                    break
            if not new_tokens:
                break
            tokens = torch.stack(new_tokens)
            scores = torch.tensor(new_scores, device=device)
            h = torch.stack(new_h)
            attn_hist = new_attn
            # Stop once enough hypotheses are finished and no live beam can still beat them
            if len(finished) >= 2 * n_best:
                worst = sorted(f["score"] for f in finished)[-n_best]
                if scores.max().item() / lp(max_len) < worst:
                    break

        if len(finished) < n_best:          # fall back to the best unfinished beams
            for b in range(tokens.size(0)):
                finished.append({"ids": tokens[b, 1:].tolist(), "raw": scores[b].item(),
                                 "score": scores[b].item() / lp(tokens.size(1)),
                                 "attention": attn_hist[b]})
        finished.sort(key=lambda f: f["score"], reverse=True)
        return finished
