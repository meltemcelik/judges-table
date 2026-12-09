"""Beam search: write the 8 candidate translations per test source to candidates.jsonl.

Example (Colab, GPU):
    python -m src.seq2seq.generate --ckpt runs/attn_seed1/best.pt \
        --input data/tatoeba/test_refs.jsonl --out data/tatoeba/candidates.jsonl

Output, one JSON object per line (file contract with Members 3 and 4):
    {"id": group_id, "tr": source, "candidates": [8 strings, beam order], "scores": [8 floats],
     "model": run name}
"scores" are length-normalised log-probabilities (higher is better). Candidates are unique
strings; in rare cases the beam finds fewer than 8 distinct ones.
The script appends and skips ids already written, so it can be resumed after a disconnect.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .data import load_sentencepiece, read_jsonl
from .model import Seq2Seq


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    model = Seq2Seq(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def candidates_for(model, sp, tr, beam, n_best, max_len, alpha):
    hyps = model.beam_search(sp.encode(tr), beam_size=beam, n_best=2 * n_best,
                             max_len=max_len, alpha=alpha)
    texts, scores = [], []
    for h in hyps:
        text = sp.decode(h["ids"]).strip()
        if text and text not in texts:
            texts.append(text)
            scores.append(round(h["score"], 4))
        if len(texts) == n_best:
            break
    return texts, scores


def main():
    ap = argparse.ArgumentParser(description="Generate beam candidates")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm-model", default=None, help="defaults to the one stored in the checkpoint")
    ap.add_argument("--input", default="data/tatoeba/test_refs.jsonl",
                    help="jsonl with id and tr (test_refs.jsonl) or a tsv split")
    ap.add_argument("--out", default="data/tatoeba/candidates.jsonl")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--n-best", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=80)
    ap.add_argument("--alpha", type=float, default=0.6, help="length-penalty exponent")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sources (testing)")
    args, _ = ap.parse_known_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    sp = load_sentencepiece(args.spm_model or ck["spm_model"])
    run_name = Path(args.ckpt).parent.name

    if args.input.endswith(".jsonl"):
        sources = [(r["id"], r["tr"]) for r in read_jsonl(args.input)]
    else:
        from .data import group_refs, read_tsv
        sources = [(g, tr) for g, tr, _ in group_refs(read_tsv(args.input))]
    if args.limit:
        sources = sources[: args.limit]

    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8") if line.strip()}
    todo = [s for s in sources if s[0] not in done]
    print(f"device={device} model={run_name} sources={len(sources):,} already done={len(done):,}")

    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, (gid, tr) in enumerate(todo, 1):
            texts, scores = candidates_for(model, sp, tr, args.beam, args.n_best, args.max_len, args.alpha)
            f.write(json.dumps({"id": gid, "tr": tr, "candidates": texts, "scores": scores,
                                "model": run_name}, ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                f.flush()
                rate = i / (time.time() - t0)
                print(f"  {i:,}/{len(todo):,}  {rate:.1f} sent/s  "
                      f"~{(len(todo) - i) / rate / 60:.0f} min left", flush=True)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
