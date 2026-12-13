"""Bonus: a cross-group test that any Project 4 group can run on its own language pair.

It needs no reference translations of the target language to be correct and no knowledge of either
language: it checks properties that a faithful translation keeps in every language.

    numbers   every number written with digits in the source (e.g. 1,250 / 3.5 / 2019) appears in
              the output, as digits or spelled out (Turkish, Azerbaijani, English number words)
    length    output length (characters) against the FLORES reference: below 0.5x suggests an
              omission, above 2x suggests a hallucination or a loop
    loops     the same 3-word sequence repeated 3+ times in one output
    copy      the output is identical to the source (untranslated)
    pivot drift (pivot only) the English step already lost a source number

Every check is run on both routes, so the report tells a group whether its pivot or its direct
route breaks these properties more often, item by item.

Run it on another group's pair (downloads FLORES-200 and NLLB; about 5 minutes on a T4 for 200 items):
    python -m src.translate.cross_group_test --src arb_Arab --tgt ind_Latn --limit 200
Run it on translations a group already has (our format, see src/translate/README.md):
    python -m src.translate.cross_group_test --translations results/p4/overnight_2026-12-13/full/translations.jsonl
Writes results/p4/cross_group/<name>/report.json, report.md and failures.jsonl.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .beyond_bleu import numbers
from .nllb import REVISION, load, make_translate, route_rows


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

ROUTES = ["direct", "pivot"]
def missing_numbers(source, output):
    """Digit numbers of the source that the output has neither as digits nor spelled out."""
    return sorted((numbers(source) - numbers(output, spelled=True)).elements())


def has_loop(text, n=3, times=3):
    words = text.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return any(c >= times for c in grams.values())


def check_item(row):
    out = {"id": row["id"]}
    ref_len = max(1, len(row["reference"]))
    for route in ROUTES:
        hyp = row[route]
        ratio = len(hyp) / ref_len
        out[route] = {"missing_numbers": missing_numbers(row["source"], hyp),
                      "length_ratio": round(ratio, 2),
                      "too_short": ratio < 0.5, "too_long": ratio > 2.0,
                      "loop": has_loop(hyp), "copy": hyp.strip() == row["source"].strip()}
    out["pivot_drift_numbers"] = missing_numbers(row["source"], row.get("pivot_en", ""))
    return out


def summarise(checks):
    n = len(checks)
    with_numbers = [c for c, row in checks if numbers(row["source"])]
    rep = {"n_items": n, "n_items_with_numbers": len(with_numbers), "routes": {}}
    for route in ROUTES:
        rep["routes"][route] = {
            "number_errors": sum(bool(c[route]["missing_numbers"]) for c, _ in checks),
            "too_short": sum(c[route]["too_short"] for c, _ in checks),
            "too_long": sum(c[route]["too_long"] for c, _ in checks),
            "loops": sum(c[route]["loop"] for c, _ in checks),
            "copies": sum(c[route]["copy"] for c, _ in checks),
        }
        r = rep["routes"][route]
        r["any_failure"] = sum(any([bool(c[route]["missing_numbers"]), c[route]["too_short"],
                                    c[route]["too_long"], c[route]["loop"], c[route]["copy"]]) for c, _ in checks)
        r["number_error_rate"] = round(r["number_errors"] / max(1, len(with_numbers)), 4)
    rep["pivot_number_errors_from_english_step"] = sum(bool(c["pivot_drift_numbers"]) and bool(c["pivot"]["missing_numbers"])
                                                       for c, _ in checks)
    return rep


def write_report(out, direction, rep):
    lines = [f"# Cross-group test: {direction}", "",
             f"{rep['n_items']} items, {rep['n_items_with_numbers']} with digits in the source.", "",
             "| Check | Direct | Pivot |", "| --- | ---: | ---: |"]
    labels = [("number_errors", "items with a lost number"), ("too_short", "output < 0.5x reference length"),
              ("too_long", "output > 2x reference length"), ("loops", "repetition loops"),
              ("copies", "untranslated copies"), ("any_failure", "items failing any check")]
    for key, label in labels:
        lines.append(f"| {label} | {rep['routes']['direct'][key]} | {rep['routes']['pivot'][key]} |")
    lines += ["", f"Pivot number errors already present in the English step: "
                  f"{rep['pivot_number_errors_from_english_step']} of {rep['routes']['pivot']['number_errors']}.",
              "", "Item-level failures are in `failures.jsonl`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


def flores_items(src, tgt, cache_dir, limit):
    """Devtest rows for any FLORES-200 pair, read from the official archive."""
    from data.flores200.build_p4_data import download, lang_file
    root = download(cache_dir)
    s = lang_file(root, src, "devtest").read_text(encoding="utf-8").splitlines()
    t = lang_file(root, tgt, "devtest").read_text(encoding="utf-8").splitlines()
    n = len(s) if limit is None else min(limit, len(s))
    return [{"id": f"flores200-devtest-{i + 1:04d}", "source": s[i], "reference": t[i]} for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--translations", help="existing translations.jsonl (skips translation)")
    ap.add_argument("--name", help="report folder name for --translations")
    ap.add_argument("--src")
    ap.add_argument("--tgt")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--cache-dir", default="/content/cache")
    ap.add_argument("--device", default="cuda", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--out-root", default="results/p4/cross_group")
    args, _ = ap.parse_known_args(argv)

    if args.translations:
        rows = read_jsonl(args.translations)
        direction = args.name or Path(args.translations).parent.name
    else:
        if not (args.src and args.tgt):
            raise SystemExit("give --translations, or --src and --tgt (NLLB codes)")
        items = flores_items(args.src, args.tgt, args.cache_dir, args.limit)
        tokenizer, model = load(REVISION, args.device)
        rows = list(route_rows(items, args.src, args.tgt, make_translate(tokenizer, model, args.device),
                               REVISION, args.device))
        direction = f"{args.src}-{args.tgt}"

    checks = [(check_item(r), r) for r in rows]
    rep = summarise(checks)
    out = Path(args.out_root) / direction
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "failures.jsonl", [
        {**c, "source": r["source"], "direct": r["direct"], "pivot": r["pivot"], "pivot_en": r.get("pivot_en")}
        for c, r in checks
        if any(bool(c[x]["missing_numbers"]) or c[x]["too_short"] or c[x]["too_long"] or c[x]["loop"] or c[x]["copy"]
               for x in ROUTES)])
    write_report(out, direction, rep)
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
