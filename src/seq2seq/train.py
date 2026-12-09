"""Train the GRU + Bahdanau attention baseline (or the no-attention ablation).

Example (Colab, GPU):
    python -m src.seq2seq.train --data-dir data/tatoeba --run-dir runs/attn_seed1 --seed 1
    python -m src.seq2seq.train --data-dir data/tatoeba --run-dir runs/noattn_seed1 --seed 1 --no-attention

The SentencePiece model is trained once (on the first run) and shared by all runs.
A run can be resumed after a Colab disconnect with --resume.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import (PAD, collate, encode_pairs, group_refs, load_sentencepiece, make_batches,
                   pad_sources, read_tsv, train_sentencepiece)
from .model import Seq2Seq


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dev_bleu(model, sp, dev_groups, device, batch_size=128, max_len=80):
    """Greedy-decoding BLEU on a fixed dev subset (all references per source)."""
    import sacrebleu

    model.eval()
    hyps = []
    for i in range(0, len(dev_groups), batch_size):
        chunk = dev_groups[i:i + batch_size]
        src, lens = pad_sources(sp.encode([tr for _, tr, _ in chunk]), device)
        for ids in model.greedy(src, lens, max_len=max_len):
            hyps.append(sp.decode(ids))
    n_refs = max(len(r) for _, _, r in dev_groups)
    refs = [[(r[k] if k < len(r) else r[0]) for _, _, r in dev_groups] for k in range(n_refs)]
    return sacrebleu.corpus_bleu(hyps, refs).score, hyps


def main():
    ap = argparse.ArgumentParser(description="Train the seq2seq baseline")
    ap.add_argument("--data-dir", default="data/tatoeba")
    ap.add_argument("--run-dir", required=True, help="where checkpoints and logs go")
    ap.add_argument("--spm-model", default="runs/spm/tr_en_bpe16k.model",
                    help="shared SentencePiece model; trained here if it does not exist")
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-attention", action="store_true", help="ablation without attention")
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--hid", type=int, default=512)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--att-dim", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on dev BLEU")
    ap.add_argument("--max-len", type=int, default=64, help="max subword length in training")
    ap.add_argument("--dev-size", type=int, default=2000, help="dev sources used for BLEU")
    ap.add_argument("--max-train", type=int, default=0, help="use only N training pairs (testing)")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--resume", action="store_true")
    args, _ = ap.parse_known_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    print(f"device={device} amp={use_amp} run={run}")

    data = Path(args.data_dir)
    train_rows = read_tsv(data / "train.tsv")
    dev_rows = read_tsv(data / "dev.tsv")
    if args.max_train:
        train_rows = random.Random(0).sample(train_rows, min(args.max_train, len(train_rows)))

    spm_path = Path(args.spm_model)
    if not spm_path.exists():
        print(f"Training SentencePiece ({args.vocab_size}) -> {spm_path}")
        train_sentencepiece(train_rows, spm_path.with_suffix(""), args.vocab_size)
    sp = load_sentencepiece(spm_path)

    train_pairs, dropped = encode_pairs(sp, train_rows, max_len=args.max_len)
    dev_pairs, _ = encode_pairs(sp, dev_rows, max_len=args.max_len)
    dev_groups = group_refs(dev_rows)[: args.dev_size]
    print(f"train pairs={len(train_pairs):,} (dropped {dropped:,} longer than {args.max_len}) "
          f"dev pairs={len(dev_pairs):,} dev BLEU sources={len(dev_groups):,}")

    model = Seq2Seq(sp.get_piece_size(), args.emb, args.hid, args.enc_layers, args.att_dim,
                    args.dropout, use_attention=not args.no_attention).to(device)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,} "
          f"attention={'on' if not args.no_attention else 'off'}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_bleu, bad_epochs = 1, -1.0, 0
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_bleu, bad_epochs = ck["epoch"] + 1, ck["best_bleu"], ck["bad_epochs"]
        print(f"resumed from epoch {ck['epoch']} (best dev BLEU {best_bleu:.2f})")

    (run / "config.json").write_text(json.dumps({**vars(args), "model": model.config,
                                                 "spm_model": str(spm_path)}, indent=2))

    for epoch in range(start_epoch, args.max_epochs + 1):
        model.train()
        t0, total, n_tok = time.time(), 0.0, 0
        batches = make_batches(train_pairs, args.batch_size, shuffle=True, seed=args.seed * 1000 + epoch)
        for step, idx in enumerate(batches, 1):
            src, lens, tgt_in, tgt_out = collate(train_pairs, idx, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(src, lens, tgt_in)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            n = (tgt_out != PAD).sum().item()
            total += loss.item() * n
            n_tok += n
            if step % 500 == 0:
                print(f"  epoch {epoch} step {step}/{len(batches)} loss {total / n_tok:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            dev_loss, dev_tok = 0.0, 0
            for idx in make_batches(dev_pairs, args.batch_size, shuffle=False):
                src, lens, tgt_in, tgt_out = collate(dev_pairs, idx, device)
                logits = model(src, lens, tgt_in)
                n = (tgt_out != PAD).sum().item()
                dev_loss += loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)).item() * n
                dev_tok += n
            bleu, hyps = dev_bleu(model, sp, dev_groups, device)
        sched.step(bleu)

        improved = bleu > best_bleu
        if improved:
            best_bleu, bad_epochs = bleu, 0
            torch.save({"model": model.state_dict(), "config": model.config,
                        "spm_model": str(spm_path), "epoch": epoch, "dev_bleu": bleu}, run / "best.pt")
        else:
            bad_epochs += 1
        record = {"epoch": epoch, "train_loss": total / n_tok, "dev_loss": dev_loss / dev_tok,
                  "dev_ppl": math.exp(min(20, dev_loss / dev_tok)), "dev_bleu_greedy": bleu,
                  "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0)}
        with open(run / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), "(best)" if improved else "")
        print("  example:", dev_groups[0][1], "->", hyps[0])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_bleu": best_bleu,
                    "bad_epochs": bad_epochs, "config": model.config, "spm_model": str(spm_path)},
                   run / "last.pt")
        if bad_epochs >= args.patience:
            print(f"Early stopping after epoch {epoch} (no dev BLEU gain for {args.patience} epochs).")
            break

    print(f"Best dev BLEU (greedy, {len(dev_groups)} sources): {best_bleu:.2f} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
