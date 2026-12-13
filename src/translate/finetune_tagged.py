"""Bonus: train a small tagged adapter (LoRA) on the frozen NLLB checkpoint for Azerbaijani <-> Turkish.

The base model stays frozen; only low-rank adapter weights in the attention and feed-forward layers
are trained. Every training pair is used in both directions with NLLB's own tags (source code on the
tokenizer, target code as the first decoder token), so one adapter serves tur_Latn -> azj_Latn and
azj_Latn -> tur_Latn, like the many-to-many base model.

Training data: OPUS TED2020 az-tr (talks), falling back to OPUS WikiMatrix or Tatoeba az-tr, or any
line-aligned pair of files given with --train-tr/--train-az. Any pair whose Turkish or Azerbaijani side matches a
FLORES-200 dev or devtest sentence (after normalisation) is removed, so the frozen test set stays unseen.
Model selection uses FLORES dev only.

Example (Colab, T4, about 30-40 minutes):
    python -m src.translate.finetune_tagged --out /content/runs/lora_az_tr
    python -m src.translate.reverse_routes --adapter /content/runs/lora_az_tr/adapter --run-dir results/p4/adapter/tur_azj

Writes <out>/adapter/ (adapter weights), TRAIN_RECORD.json and dev_scores.json; copy the two JSON
files to results/p4/adapter/ for the report.
"""
import argparse
import datetime as dt
import io
import json
import random
import re
import time
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

from src.eval.evaluate_routes import CHECKPOINT as MODEL

from .nllb import REVISION


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def library_versions():
    import platform
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "sacrebleu"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out

OPUS_URLS = [  # first one that downloads wins
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/az-tr.txt.zip",
    "https://object.pouta.csc.fi/OPUS-WikiMatrix/v1/moses/az-tr.txt.zip",
    "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/az-tr.txt.zip",
]
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]}
DIRECTIONS = [("tur_Latn", "azj_Latn"), ("azj_Latn", "tur_Latn")]


def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def download_opus(cache_dir):
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for url in OPUS_URLS:
        try:
            print(f"downloading {url}")
            data = urllib.request.urlopen(url, timeout=120).read()
        except Exception as e:
            print(f"  failed: {type(e).__name__}")
            continue
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            tr = next(n for n in names if n.endswith(".tr"))
            az = next(n for n in names if n.endswith(".az"))
            return (z.read(tr).decode("utf-8").splitlines(), z.read(az).decode("utf-8").splitlines(), url)
    raise SystemExit("No OPUS download worked: download az-tr (Moses) from opus.nlpl.eu and pass "
                     "--train-tr / --train-az.")


def load_pairs(args, flores_items):
    if args.train_tr and args.train_az:
        tr = Path(args.train_tr).read_text(encoding="utf-8").splitlines()
        az = Path(args.train_az).read_text(encoding="utf-8").splitlines()
        source = f"{args.train_tr} + {args.train_az}"
    else:
        tr, az, source = download_opus(args.cache_dir)
    if len(tr) != len(az):
        raise SystemExit(f"training files are not line-aligned: {len(tr)} vs {len(az)}")

    blocked = {norm(it[lang]) for it in flores_items for lang in ("tur_Latn", "azj_Latn")}
    stats = {"raw": len(tr), "flores_overlap": 0, "length": 0, "duplicate": 0}
    seen, pairs = set(), []
    for t, f in zip(tr, az):
        t, f = " ".join(t.split()), " ".join(f.split())
        nt, nf = norm(t), norm(f)
        if nt in blocked or nf in blocked:
            stats["flores_overlap"] += 1
            continue
        lt, lf = len(t.split()), len(f.split())
        if not (3 <= lt <= 60 and 3 <= lf <= 60) or max(lt, lf) > 3 * min(lt, lf):
            stats["length"] += 1
            continue
        if (nt, nf) in seen:
            stats["duplicate"] += 1
            continue
        seen.add((nt, nf))
        pairs.append((t, f))
    random.Random(args.seed).shuffle(pairs)
    pairs = pairs[:args.max_pairs]
    stats["used"] = len(pairs)
    return pairs, stats, source


def evaluate_dev(model, tok, dev_items, device, max_items, batch_size=16):
    """BLEU / chrF++ on FLORES dev for both directions (model selection only, never devtest)."""
    import torch
    from sacrebleu.metrics import BLEU, CHRF
    items = dev_items[:max_items]
    scores = {}
    model.eval()
    for src, tgt in DIRECTIONS:
        tok.src_lang = src
        bos = tok.convert_tokens_to_ids(tgt)
        hyps = []
        for i in range(0, len(items), batch_size):
            batch = tok([it[src] for it in items[i:i + batch_size]], return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model.generate(**batch, forced_bos_token_id=bos, num_beams=4, max_new_tokens=256)
            hyps += [h.strip() for h in tok.batch_decode(out, skip_special_tokens=True)]
        refs = [it[tgt] for it in items]
        scores[f"{src}-{tgt}"] = {"BLEU": round(BLEU().corpus_score(hyps, [refs]).score, 2),
                                  "chrF++": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2)}
    model.train()
    return scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores-dir", default="data/flores200", help="frozen FLORES files (dev and devtest)")
    ap.add_argument("--train-tr")
    ap.add_argument("--train-az")
    ap.add_argument("--cache-dir", default="/content/cache")
    ap.add_argument("--out", default="/content/runs/lora_az_tr")
    ap.add_argument("--max-pairs", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--dev-items", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    args, _ = ap.parse_known_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fd = Path(args.flores_dir)
    dev_rows = read_jsonl(fd / "azj_tur_dev.jsonl")
    test_rows = read_jsonl(fd / "azj_tur_devtest.jsonl")
    dev_items = [{"azj_Latn": r["source"], "tur_Latn": r["reference"]} for r in dev_rows]
    flores = dev_items + [{"azj_Latn": r["source"], "tur_Latn": r["reference"]} for r in test_rows]
    pairs, data_stats, data_source = load_pairs(args, flores)
    print(json.dumps(data_stats))

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION).to(device)
    revision = REVISION
    model = get_peft_model(base, LoraConfig(task_type="SEQ_2_SEQ_LM", **LORA))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable:,} of {total:,} parameters ({100 * trainable / total:.2f}%)")

    with model.disable_adapter():
        baseline_dev = evaluate_dev(model, tok, dev_items, device, args.dev_items)
    print("dev before training (frozen NLLB):", baseline_dev)

    # each pair in both directions, tagged with NLLB codes
    examples = [(src, tgt, p[0] if src == "tur_Latn" else p[1], p[1] if src == "tur_Latn" else p[0])
                for p in pairs for src, tgt in DIRECTIONS]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_total = args.epochs * (len(examples) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * max(0.0, 1 - s / max(1, steps_total)))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    history, best, step, t0 = [], None, 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(examples)
        for i in range(0, len(examples), args.batch_size):
            chunk = examples[i:i + args.batch_size]
            loss_sum = 0.0
            # group by direction inside the batch: the tokenizer tags one source language at a time
            for src, tgt in DIRECTIONS:
                part = [e for e in chunk if e[0] == src]
                if not part:
                    continue
                tok.src_lang, tok.tgt_lang = src, tgt
                enc = tok([e[2] for e in part], text_target=[e[3] for e in part], return_tensors="pt",
                          padding=True, truncation=True, max_length=args.max_len).to(device)
                enc["labels"][enc["labels"] == tok.pad_token_id] = -100
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    loss = model(**enc).loss * len(part) / len(chunk)
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{steps_total} loss {loss_sum:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if step % args.eval_every == 0 or step == steps_total:
                dev = evaluate_dev(model, tok, dev_items, device, args.dev_items)
                mean_chrf = sum(v["chrF++"] for v in dev.values()) / len(dev)
                history.append({"step": step, "loss": round(loss_sum, 4), "dev": dev})
                print(f"step {step} dev {dev}", flush=True)
                if best is None or mean_chrf > best[0]:
                    best = (mean_chrf, step, dev)
                    model.save_pretrained(out / "adapter")

    record = {"base_model": MODEL, "base_revision": revision, "method": "LoRA adapter on frozen NLLB, tagged both directions",
              "lora": LORA, "trainable_parameters": trainable, "total_parameters": total,
              "data_source": data_source, "data_stats": data_stats, "epochs": args.epochs,
              "batch_size": args.batch_size, "lr": args.lr, "max_len": args.max_len, "seed": args.seed,
              "steps": step, "best_step": best[1], "selection": "mean chrF++ on FLORES dev (first "
              f"{args.dev_items} items), both directions", "dev_before": baseline_dev, "dev_best": best[2],
              "history": history, "minutes": round((time.time() - t0) / 60, 1), "device": device,
              "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
              "versions": library_versions()}
    (out / "TRAIN_RECORD.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (out / "dev_scores.json").write_text(json.dumps({"before": baseline_dev, "best": best[2]}, indent=2) + "\n")
    print(f"best step {best[1]}: {best[2]} (before: {baseline_dev}) -> {out / 'adapter'}")


if __name__ == "__main__":
    main()
