"""Attention heat maps: does the model look at the Turkish negation suffix (-ma/-me)?

Example:
    python -m src.seq2seq.plot_attention --ckpt runs/attn_seed1/best.pt \
        --traps data/tatoeba/traps.jsonl --types negation role --per-type 2 --out-dir results/attention
    python -m src.seq2seq.plot_attention --ckpt runs/attn_seed1/best.pt \
        --sentences "Yarın toplantıya katılmayacağım." "Tom Mary'yi aradı."
"""
import argparse
import json
from pathlib import Path

import torch

from .data import load_sentencepiece, read_jsonl
from .generate import load_model


def plot(src_pieces, tgt_pieces, weights, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_w = max(4, 0.45 * len(src_pieces) + 2)
    fig_h = max(3, 0.35 * len(tgt_pieces) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(weights, cmap="Blues", aspect="auto", vmin=0, vmax=float(weights.max()))
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="attention weight")
    ax.set_xticks(range(len(src_pieces)))
    ax.set_xticklabels(src_pieces, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(tgt_pieces)))
    ax.set_yticklabels(tgt_pieces, fontsize=9)
    ax.set_xlabel("Turkish source (subwords)")
    ax.set_ylabel("English output (subwords)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Plot attention heat maps")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm-model", default=None)
    ap.add_argument("--sentences", nargs="*", default=[])
    ap.add_argument("--traps", default=None, help="traps.jsonl: plot sources of selected trap types")
    ap.add_argument("--types", nargs="*", default=["negation"])
    ap.add_argument("--per-type", type=int, default=2)
    ap.add_argument("--out-dir", default="results/attention")
    args, _ = ap.parse_known_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    if not ck["config"]["use_attention"]:
        raise SystemExit("This checkpoint was trained without attention; nothing to plot.")
    sp = load_sentencepiece(args.spm_model or ck["spm_model"])

    items = [("custom", s) for s in args.sentences]
    if args.traps:
        traps = read_jsonl(args.traps)
        for t in args.types:
            items += [(t, x["tr"]) for x in traps if x["type"] == t][: args.per_type]
    if not items:
        raise SystemExit("Give --sentences or --traps.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for k, (label, tr) in enumerate(items, 1):
        src_ids = sp.encode(tr)
        best = model.beam_search(src_ids, beam_size=8, n_best=1, return_attention=True)[0]
        tgt_ids = best["ids"]
        weights = torch.stack(best["attention"][: len(tgt_ids)]).numpy() if best["attention"] else None
        if weights is None or not len(tgt_ids):
            continue
        translation = sp.decode(tgt_ids)
        path = out / f"attention_{k:02d}_{label}.png"
        plot([sp.id_to_piece(i) for i in src_ids], [sp.id_to_piece(i) for i in tgt_ids],
             weights[:, : len(src_ids)], f"{tr}\n-> {translation}", path)
        index.append({"file": path.name, "type": label, "tr": tr, "output": translation})
        print(f"{path}: {tr} -> {translation}")
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
