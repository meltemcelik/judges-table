"""BLEU / chrF of the first beam candidate (the baseline output), overall and by source length.

Example:
    python -m src.seq2seq.evaluate --refs data/tatoeba/test_refs.jsonl \
        --candidates runs/attn_seed1/test_candidates.jsonl runs/attn_seed2/test_candidates.jsonl \
                     runs/attn_seed3/test_candidates.jsonl runs/noattn_seed1/test_candidates.jsonl \
        --out results/seq2seq_bleu.csv

Uses every English reference of a source (multi-reference BLEU). Runs whose names differ only
in "_seedN" are also summarised as mean +- standard deviation.
"""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .data import read_jsonl

BUCKETS = [(1, 5), (6, 10), (11, 15), (16, 1000)]


def ref_streams(ref_lists):
    """sacreBLEU needs equally long reference streams: pad with the first reference."""
    n = max(len(r) for r in ref_lists)
    return [[(r[k] if k < len(r) else r[0]) for r in ref_lists] for k in range(n)]


def score(hyps, ref_lists):
    import sacrebleu

    streams = ref_streams(ref_lists)
    bleu = sacrebleu.metrics.BLEU()
    chrf = sacrebleu.metrics.CHRF()
    b = bleu.corpus_score(hyps, streams)
    c = chrf.corpus_score(hyps, streams)
    return b.score, c.score, str(bleu.get_signature()), str(chrf.get_signature())


def main():
    ap = argparse.ArgumentParser(description="Evaluate seq2seq baseline outputs")
    ap.add_argument("--refs", default="data/tatoeba/test_refs.jsonl")
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--out", default="results/seq2seq_bleu.csv")
    args, _ = ap.parse_known_args()

    refs = {r["id"]: r for r in read_jsonl(args.refs)}
    rows, by_system = [], defaultdict(list)
    for path in args.candidates:
        cands = [c for c in read_jsonl(path) if c["id"] in refs]
        name = cands[0].get("model", Path(path).stem) if cands else Path(path).stem
        hyps = [c["candidates"][0] if c["candidates"] else "" for c in cands]
        ref_lists = [refs[c["id"]]["refs"] for c in cands]
        b, ch, bsig, csig = score(hyps, ref_lists)
        row = {"run": name, "bucket": "all", "sources": len(cands), "BLEU": round(b, 2),
               "chrF": round(ch, 2), "bleu_signature": bsig, "chrf_signature": csig}
        rows.append(row)
        by_system[re.sub(r"_seed\d+$", "", name)].append(row)
        print(f"{name:20s} all      n={len(cands):6d}  BLEU {b:6.2f}  chrF {ch:6.2f}")
        for lo, hi in BUCKETS:
            sel = [i for i, c in enumerate(cands) if lo <= len(c["tr"].split()) <= hi]
            if not sel:
                continue
            b, ch, _, _ = score([hyps[i] for i in sel], [ref_lists[i] for i in sel])
            label = f"{lo}-{hi}" if hi < 1000 else f"{lo}+"
            rows.append({"run": name, "bucket": f"src_words_{label}", "sources": len(sel),
                         "BLEU": round(b, 2), "chrF": round(ch, 2), "bleu_signature": bsig,
                         "chrf_signature": csig})
            print(f"{'':20s} {label:8s} n={len(sel):6d}  BLEU {b:6.2f}  chrF {ch:6.2f}")

    for system, runs in by_system.items():
        if len(runs) > 1:
            bl = [r["BLEU"] for r in runs]
            cf = [r["chrF"] for r in runs]
            print(f"{system}: BLEU {statistics.mean(bl):.2f} +- {statistics.stdev(bl):.2f}  "
                  f"chrF {statistics.mean(cf):.2f} +- {statistics.stdev(cf):.2f} over {len(runs)} seeds")
            rows.append({"run": f"{system} (mean+-sd, {len(runs)} seeds)", "bucket": "all",
                         "sources": runs[0]["sources"],
                         "BLEU": f"{statistics.mean(bl):.2f} +- {statistics.stdev(bl):.2f}",
                         "chrF": f"{statistics.mean(cf):.2f} +- {statistics.stdev(cf):.2f}",
                         "bleu_signature": runs[0]["bleu_signature"],
                         "chrf_signature": runs[0]["chrf_signature"]})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
