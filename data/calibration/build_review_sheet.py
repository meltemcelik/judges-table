"""Build blind bilingual review sheets for judge calibration (both directions).

The instructor's baseline asks for independent bilingual decisions on held-out items, compared with
the LLM judge by Cohen's kappa. This script turns the 100 calibration IDs that were frozen before
any model output (data/flores200/calibration_ids.jsonl) into a spreadsheet a reviewer can fill in.

The sheet shows exactly what the round-1 judge sees: the source and the two target-language
candidates in round-1 order (A/B). It shows no system names, no reference, no English pivot and no
judge answers, so the human decision is independent of the judge and comparable with round 1.

Usage:
    python data/calibration/build_review_sheet.py --direction azj_tur
    python data/calibration/build_review_sheet.py --direction tur_azj
Writes data/calibration/calibration_review_<direction>.xlsx (one per reviewer: copy and rename it).
"""
import argparse
import json
from pathlib import Path

CHOICES = ["A", "B", "tie", "review"]
FORBIDDEN_PACKET_KEYS = {"reference", "direct", "pivot", "pivot_en", "output_kind", "route"}

DIRECTIONS = {
    "azj_tur": {
        "title": "North Azerbaijani -> Turkish",
        "source_lang": "Azerbaijani",
        "target_lang": "Turkish",
        "round1": "results/p4/overnight_2026-12-13/full/judge/round1.jsonl",
        "out": "data/calibration/calibration_review_azj_tur.xlsx",
        "example_src": "Dünən 3 kitab aldım.",
        "example_a": "Dün 3 kitap aldım.",
        "example_b": "Dün kitap aldım.",
        "example_reason": "B drops the number 3.",
    },
    "tur_azj": {
        "title": "Turkish -> North Azerbaijani",
        "source_lang": "Turkish",
        "target_lang": "Azerbaijani",
        "round1": "results/p4/reverse_tur_azj/judge/round1.jsonl",
        "out": "data/calibration/calibration_review_tur_azj.xlsx",
        "example_src": "Dün 3 kitap aldım.",
        "example_a": "Dünən 3 kitab aldım.",
        "example_b": "Dünən kitab aldım.",
        "example_reason": "B drops the number 3.",
    },
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def review_rows(ids_path, round1_path):
    ids = [r["id"] for r in read_jsonl(ids_path)]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate IDs in calibration IDs file")
    packets = {}
    for row in read_jsonl(round1_path):
        ident = row["id"]
        if ident in packets:
            raise SystemExit(f"duplicate ID {ident} in round-1 packet file")
        packets[ident] = row
    missing = [i for i in ids if i not in packets]
    if missing:
        raise SystemExit(f"{len(missing)} calibration IDs are not in round 1, e.g. {missing[:3]}")
    for i in ids:
        pkt = packets[i]
        leaked = FORBIDDEN_PACKET_KEYS & set(pkt.keys())
        if pkt.get("round") != 1 or leaked:
            raise SystemExit(f"{i}: not a blind round-1 packet (leaked={sorted(leaked)})")
    return [{"id": i, "source": packets[i]["source"], "A": packets[i]["A"], "B": packets[i]["B"]} for i in ids]


def direction_meta(direction, source_lang=None, target_lang=None):
    if direction in DIRECTIONS:
        meta = dict(DIRECTIONS[direction])
    else:
        src = source_lang or direction
        tgt = target_lang or "target"
        meta = {
            "title": f"{src} -> {tgt}",
            "source_lang": src,
            "target_lang": tgt,
            "round1": None,
            "out": f"data/calibration/calibration_review_{direction}.xlsx",
            "example_src": "Source sentence with 3 items.",
            "example_a": "Translation keeping 3 items.",
            "example_b": "Translation dropping the number.",
            "example_reason": "B drops the number 3.",
        }
    if source_lang:
        meta["source_lang"] = source_lang
    if target_lang:
        meta["target_lang"] = target_lang
    if source_lang or target_lang:
        meta["title"] = f"{meta['source_lang']} -> {meta['target_lang']}"
    return meta


def write_sheet(rows, out, direction="azj_tur", source_lang=None, target_lang=None):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    meta = direction_meta(direction, source_lang=source_lang, target_lang=target_lang)
    src_lang = meta["source_lang"]
    tgt_lang = meta["target_lang"]

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill_input = PatternFill("solid", start_color="FFF2CC")
    wb = Workbook()

    info = wb.active
    info.title = "Instructions"
    lines = [
        (f"Bilingual review for judge calibration: {meta['title']}", bold),
        ("", font),
        ("Reviewer name:", bold), ("Date (YYYY-MM-DD):", bold),
        ("", font),
        (f"For each row on the Review sheet, read the {src_lang} source and the two {tgt_lang} translations.", font),
        (f"Choose which translation keeps the meaning of the source better; use {tgt_lang} fluency only to break near-ties.", font),
        ("A = A is better, B = B is better, tie = equally good or equally bad, review = you are not sure.", font),
        ("Work alone. Do not look at the reference, the English pivot, any judge answers or another reviewer's sheet.", font),
        ("Do not try to find out which system produced A or B.", font),
        ("Write a short reason for every choice, e.g. 'B drops the number 4', 'A changes who did it'.", font),
        ("Edit only the yellow cells: reviewer name and date here, Choice and Reason on the Review sheet.", font),
        ("", font),
        (f"Example (not a real item): Source '{meta['example_src']}'  A '{meta['example_a']}'  B '{meta['example_b']}'", font),
        (f"-> Choice: A   Reason: {meta['example_reason']}", font),
    ]
    for r, (text, f) in enumerate(lines, 1):
        c = info.cell(row=r, column=1, value=text)
        c.font = f
    for r in (3, 4):
        info.cell(row=r, column=2).fill = fill_input
        info.cell(row=r, column=2).font = font
    info.column_dimensions["A"].width = 110
    info.column_dimensions["B"].width = 30

    ws = wb.create_sheet("Review")
    header = ["#", "id", f"{src_lang} source", "Translation A", "Translation B", "Choice", "Reason"]
    ws.append(header)
    for c in ws[1]:
        c.font = bold
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for n, r in enumerate(rows, 1):
        ws.append([n, r["id"], r["source"], r["A"], r["B"], None, None])
    dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Choice", error="Use A, B, tie or review.")
    ws.add_data_validation(dv)
    dv.add(f"F2:F{len(rows) + 1}")
    for row in ws.iter_rows(min_row=2, max_row=len(rows) + 1):
        for c in row:
            c.font = font
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[5].fill = fill_input
        row[6].fill = fill_input
    for col, width in zip("ABCDEFG", (5, 24, 55, 55, 55, 10, 40)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direction", default="azj_tur", help="direction key (azj_tur, tur_azj, or custom)")
    ap.add_argument("--source-lang", help="optional source language label override")
    ap.add_argument("--target-lang", help="optional target language label override")
    ap.add_argument("--ids", default="data/flores200/calibration_ids.jsonl")
    ap.add_argument("--round1", help="round-1 blind judge packets JSONL (defaults by --direction)")
    ap.add_argument("--out", help="output .xlsx path (defaults by --direction)")
    args, _ = ap.parse_known_args(argv)
    meta = direction_meta(args.direction, source_lang=args.source_lang, target_lang=args.target_lang)
    round1_path = args.round1 or meta["round1"]
    out_path = args.out or meta["out"]
    if not round1_path:
        raise SystemExit("--round1 is required for custom --direction values")
    rows = review_rows(args.ids, round1_path)
    write_sheet(rows, out_path, direction=args.direction, source_lang=args.source_lang, target_lang=args.target_lang)
    print(f"wrote {out_path} with {len(rows)} items ({meta['title']})")


if __name__ == "__main__":
    main()
