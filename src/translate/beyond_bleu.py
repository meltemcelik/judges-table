"""Beyond the BLEU floor: what differs between the direct and the pivot route, and where.

For each direction (forward azj->tur from src/eval, reverse tur->azj from reverse_routes.py) and for
the bonus adapter route if present, on the frozen test set:

    BLEU (13a, same signature as src/eval), spBLEU (FLORES-200 SentencePiece tokens), chrF and chrF++
    COMET (reference-based, Unbabel/wmt22-comet-da), with --comet
    paired bootstrap (1,000 resamples): direct vs pivot, adapter vs direct
    scores by source length and on the 100 calibration items
    pivot step 1: the generated English against the FLORES English (data/flores200/eng_devtest.jsonl),
        and whether the items where the pivot loses had a worse English step
    facts: share of items where a number written in digits in the source is missing from the output

Usage:
    python -m src.translate.beyond_bleu \
        --run azj_tur=results/p4/overnight_2026-12-13/full/translations.jsonl \
        --run tur_azj=results/p4/reverse_tur_azj/translations.jsonl \
        --adapter azj_tur=results/p4/adapter/azj_tur/translations.jsonl \
        --adapter tur_azj=results/p4/adapter/tur_azj/translations.jsonl --comet
Writes results/p4/beyond_bleu/scores.csv, SCORES.md and sentence_scores.jsonl.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

N_BOOT = 1000
NUM = re.compile(r"\d+(?:(?:[.,:\u00a0\u202f]|\s(?=\d{3}\b))\d+)*")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


UNITS = {  # Turkish, Azerbaijani and English number words
    "bir": 1, "iki": 2, "üç": 3, "dört": 4, "dörd": 4, "beş": 5, "altı": 6, "yedi": 7, "yeddi": 7,
    "sekiz": 8, "səkkiz": 8, "dokuz": 9, "doqquz": 9, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"on": 10, "yirmi": 20, "iyirmi": 20, "otuz": 30, "kırk": 40, "qırx": 40, "elli": 50, "əlli": 50,
        "altmış": 60, "altmış": 60, "yetmiş": 70, "seksen": 80, "səksən": 80, "doksan": 90, "doxsan": 90,
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"yüz": 100, "hundred": 100, "bin": 1000, "min": 1000, "thousand": 1000}
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)?|[^\w\s]|\d+")


def word_numbers(text):
    """Spelled-out numbers ('elli üç', 'fifty-three', 'dört') as digit strings."""
    found, current, total, active = [], 0, 0, False
    for w in [w.lower() for w in WORD.findall(text)] + [""]:
        parts = w.split("-") if w else [""]
        if w and all(p in UNITS or p in TENS or p in SCALES for p in parts):
            for p in parts:
                if p in SCALES:
                    current = max(current, 1) * SCALES[p]
                    if SCALES[p] >= 1000:
                        total, current = total + current, 0
                else:
                    current += UNITS.get(p, 0) + TENS.get(p, 0)
            active = True
        elif active:
            found.append(str(total + current))
            current, total, active = 0, 0, False
    return found


def numbers(text, spelled=False):
    """Numbers written with digits (1,250 / 1.250 / 1 250 -> 1250); with spelled=True also
    spelled-out ones ('elli üç' -> 53). Only digits are read from the source: 'bir' and 'on'
    are also ordinary words, so spelled numbers would give false alarms there."""
    found = [re.sub(r"\D", "", m.group()) for m in NUM.finditer(text)]
    return Counter(found + (word_numbers(text) if spelled else []))


def lost_number(source, output):
    """True if a digit number of the source appears neither as digits nor spelled out in the output."""
    return bool(numbers(source) - numbers(output, spelled=True))


def metrics():
    from sacrebleu.metrics import BLEU, CHRF
    ms = {"BLEU": BLEU(), "chrF": CHRF(), "chrF++": CHRF(word_order=2)}
    try:
        sp = BLEU(tokenize="flores200")
        sp.corpus_score(["a"], [["a"]])
        ms["spBLEU"] = sp
    except Exception as e:  # the SentencePiece model needs internet once
        print(f"spBLEU skipped ({type(e).__name__})")
    return ms


def corpus(metric, hyps, refs):
    return round(metric.corpus_score(hyps, [refs]).score, 2)


def paired_bootstrap(metric, hyp_a, hyp_b, refs, n=N_BOOT, seed=13):
    """(delta a-b, share of resamples where a is not better than b)."""
    import numpy as np
    sa = np.array(metric._extract_corpus_statistics(hyp_a, [refs]), dtype=float)
    sb = np.array(metric._extract_corpus_statistics(hyp_b, [refs]), dtype=float)

    def s(stats, idx):
        return metric._compute_score_from_stats(stats[idx].sum(0).tolist()).score

    full = np.arange(len(refs))
    delta = s(sa, full) - s(sb, full)
    rng = np.random.default_rng(seed)
    worse = sum(s(sa, i) - s(sb, i) <= 0 for i in (rng.integers(0, len(refs), len(refs)) for _ in range(n)))
    return round(delta, 2), round(worse / n, 4)


def comet_scores(rows, routes, batch_size=32):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    gpus = 1 if __import__("torch").cuda.is_available() else 0
    out = {}
    for route in routes:
        data = [{"src": r["source"], "mt": r[route], "ref": r["reference"]} for r in rows]
        res = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=False)
        out[route] = res.scores
    return out


def bucket(n):
    return "1-15" if n <= 15 else "16-25" if n <= 25 else "26+"


def analyse(direction, rows, english, calibration, ms, use_comet):
    routes = [r for r in ("direct", "pivot", "direct_adapter") if r in rows[0]]
    table, sentences = [], []
    chrfpp = ms["chrF++"]
    sent = {route: [chrfpp.sentence_score(r[route], [r["reference"]]).score for r in rows] for route in routes}
    step1 = [chrfpp.sentence_score(r["pivot_en"], [english[r["id"]]]).score for r in rows]
    comet = comet_scores(rows, routes) if use_comet else {}

    subsets = {"test": list(range(len(rows))),
               "calibration": [i for i, r in enumerate(rows) if r["id"] in calibration]}
    for b in ("1-15", "16-25", "26+"):
        subsets[f"source {b} words"] = [i for i, r in enumerate(rows) if bucket(len(r["source"].split())) == b]
    for name, idx in subsets.items():
        if not idx:
            continue
        refs = [rows[i]["reference"] for i in idx]
        for route in routes:
            row = {"direction": direction, "subset": name, "route": route, "n": len(idx)}
            for m, metric in ms.items():
                row[m] = corpus(metric, [rows[i][route] for i in idx], refs)
            if comet:
                row["COMET"] = round(sum(comet[route][i] for i in idx) / len(idx), 4)
            row["lost_number_%"] = round(100 * sum(lost_number(rows[i]["source"], rows[i][route]) for i in idx) / len(idx), 2)
            table.append(row)
    refs = [r["reference"] for r in rows]
    en_refs = [english[r["id"]] for r in rows]
    step = {"direction": direction, "subset": "test", "route": "pivot step 1 (English vs FLORES English)", "n": len(rows)}
    for m, metric in ms.items():
        step[m] = corpus(metric, [r["pivot_en"] for r in rows], en_refs)
    step["lost_number_%"] = round(100 * sum(lost_number(r["source"], r["pivot_en"]) for r in rows) / len(rows), 2)
    table.append(step)
    pairs = [("direct", "pivot")] + ([("direct_adapter", "direct")] if "direct_adapter" in routes else [])
    for a, b in pairs:
        for m in ("BLEU", "chrF++"):
            d, p = paired_bootstrap(ms[m], [r[a] for r in rows], [r[b] for r in rows], refs)
            table.append({"direction": direction, "subset": "test", "route": f"{a} - {b} ({m}, paired bootstrap)",
                          "n": len(rows), m: d, "p_first_not_better": p})

    losses = [i for i in range(len(rows)) if sent["pivot"][i] < sent["direct"][i] - 5]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    localisation = {"direction": direction, "items": len(rows), "pivot_loses_by_5_chrF++": len(losses),
                    "direct_loses_by_5_chrF++": sum(sent["direct"][i] < sent["pivot"][i] - 5 for i in range(len(rows))),
                    "mean_step1_chrF++_all": mean(step1), "mean_step1_chrF++_where_pivot_loses": mean([step1[i] for i in losses])}
    for i, r in enumerate(rows):
        s = {"direction": direction, "id": r["id"], "in_calibration": r["id"] in calibration,
             "step1_chrF++": round(step1[i], 2)}
        for route in routes:
            s[f"chrF++_{route}"] = round(sent[route][i], 2)
            s[f"lost_number_{route}"] = lost_number(r["source"], r[route])
            if comet:
                s[f"COMET_{route}"] = round(comet[route][i], 4)
        s["better_by_chrF++"] = "direct" if sent["direct"][i] > sent["pivot"][i] else "pivot" if sent["pivot"][i] > sent["direct"][i] else "tie"
        sentences.append(s)
    return table, sentences, localisation


def merge_adapter(rows, path):
    extra = {r["id"]: r["direct_adapter"] for r in read_jsonl(path)}
    if set(extra) != {r["id"] for r in rows}:
        raise SystemExit(f"{path}: adapter run does not cover the same IDs")
    for r in rows:
        r["direct_adapter"] = extra[r["id"]]
    return rows


def write_md(path, table, localisation, ms, comet):
    cols = [m for m in ("BLEU", "spBLEU", "chrF", "chrF++") if m in ms] + (["COMET"] if comet else []) + ["lost_number_%"]
    lines = ["# Beyond the BLEU floor", "",
             "Frozen FLORES-200 devtest (1,012 items), NLLB-200-distilled-600M, beam 4. BLEU is the floor; "
             "the judge decides. `lost_number_%`: items where a number in digits from the source is missing.", ""]
    for d in dict.fromkeys(r["direction"] for r in table):
        lines += [f"## {d.replace('_', ' → ')}", "", "| Subset | Route | n | " + " | ".join(cols) + " |",
                  "| --- | --- | ---: | " + " | ".join("---:" for _ in cols) + " |"]
        for r in table:
            if r["direction"] == d and "paired" not in r["route"]:
                lines.append(f"| {r['subset']} | {r['route']} | {r['n']} | " + " | ".join(str(r.get(c, '')) for c in cols) + " |")
        lines.append("")
        for r in table:
            if r["direction"] == d and "paired" in r["route"]:
                m = "BLEU" if "(BLEU" in r["route"] else "chrF++"
                lines.append(f"- {r['route']}: Δ = {r[m]:+.2f}, p(first not better) = {r['p_first_not_better']}")
        loc = localisation[d]
        lines += ["", f"- Pivot loses by more than 5 chrF++ on {loc['pivot_loses_by_5_chrF++']} items, direct on "
                      f"{loc['direct_loses_by_5_chrF++']}. Mean step-1 English chrF++: {loc['mean_step1_chrF++_all']} overall, "
                      f"{loc['mean_step1_chrF++_where_pivot_loses']} where the pivot loses.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="direction=translations.jsonl")
    ap.add_argument("--adapter", action="append", default=[], help="direction=adapter translations.jsonl")
    ap.add_argument("--english", default="data/flores200/eng_devtest.jsonl")
    ap.add_argument("--calibration", default="data/flores200/calibration_ids.jsonl")
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--out", default="results/p4/beyond_bleu")
    args, _ = ap.parse_known_args(argv)

    english = {r["id"]: r["english"] for r in read_jsonl(args.english)}
    calibration = {r["id"] for r in read_jsonl(args.calibration)} if Path(args.calibration).exists() else set()
    adapters = dict(a.split("=", 1) for a in args.adapter)
    ms = metrics()
    table, sentences, localisation = [], [], {}
    for spec in args.run:
        direction, path = spec.split("=", 1)
        rows = read_jsonl(path)
        if direction in adapters:
            rows = merge_adapter(rows, adapters[direction])
        t, s, loc = analyse(direction, rows, english, calibration, ms, args.comet)
        table += t
        sentences += s
        localisation[direction] = loc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["direction", "subset", "route", "n", "BLEU", "spBLEU", "chrF", "chrF++", "COMET", "lost_number_%",
              "p_first_not_better"]
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    with open(out / "sentence_scores.jsonl", "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (out / "localisation.json").write_text(json.dumps(localisation, indent=2) + "\n", encoding="utf-8")
    (out / "metric_signatures.json").write_text(json.dumps({k: str(m.get_signature()) for k, m in ms.items()}, indent=2) + "\n")
    write_md(out / "SCORES.md", table, localisation, ms, args.comet)
    print((out / "SCORES.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
