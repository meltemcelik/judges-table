"""Build the blind bilingual review sheet for judge calibration (Azerbaijani -> Turkish).

The instructor's baseline asks for independent bilingual decisions on held-out items, compared with
the LLM judge by Cohen's kappa. This script turns the 100 calibration IDs that were frozen before
any model output (data/flores200/calibration_ids.jsonl) into a spreadsheet a reviewer can fill in.

The sheet shows exactly what the round-1 judge sees: the Azerbaijani source and the two Turkish
candidates in round-1 order (A/B). It shows no system names, no reference, no English pivot and no
judge answers, so the human decision is independent of the judge and comparable with round 1.

Usage:
    python data/calibration/build_review_sheet.py
Writes data/calibration/calibration_review_azj_tur.xlsx (one per reviewer: copy and rename it).
"""
import argparse
import json
from pathlib import Path

CHOICES = ["A", "B", "tie", "review"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def review_rows(ids_path, round1_path):
    ids = [r["id"] for r in read_jsonl(ids_path)]
    packets = {r["id"]: r for r in read_jsonl(round1_path)}
    missing = [i for i in ids if i not in packets]
    if missing:
        raise SystemExit(f"{len(missing)} calibration IDs are not in round 1, e.g. {missing[:3]}")
    for i in ids:
        if packets[i].get("round") != 1 or "reference" in packets[i]:
            raise SystemExit(f"{i}: not a blind round-1 packet")
    return [{"id": i, "source": packets[i]["source"], "A": packets[i]["A"], "B": packets[i]["B"]} for i in ids]


def write_sheet(rows, out):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill_input = PatternFill("solid", start_color="FFF2CC")
    wb = Workbook()

    info = wb.active
    info.title = "Instructions"
    lines = [
        ("Bilingual review for judge calibration: North Azerbaijani -> Turkish", bold),
        ("", font),
        ("Reviewer name:", bold), ("Date (YYYY-MM-DD):", bold),
        ("", font),
        ("For each row on the Review sheet, read the Azerbaijani source and the two Turkish translations.", font),
        ("Choose which translation keeps the meaning of the source better; use Turkish fluency only to break near-ties.", font),
        ("A = A is better, B = B is better, tie = equally good or equally bad, review = you are not sure.", font),
        ("Work alone. Do not look at the reference, the English pivot, any judge answers or another reviewer's sheet.", font),
        ("Do not try to find out which system produced A or B.", font),
        ("Write a short reason for every choice, e.g. 'B drops the number 4', 'A changes who did it'.", font),
        ("Edit only the yellow cells: reviewer name and date here, Choice and Reason on the Review sheet.", font),
        ("", font),
        ("Example (not a real item): Source 'Dünən 3 kitab aldım.'  A 'Dün 3 kitap aldım.'  B 'Dün kitap aldım.'", font),
        ("-> Choice: A   Reason: B drops the number 3.", font),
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
    header = ["#", "id", "Azerbaijani source", "Translation A", "Translation B", "Choice", "Reason"]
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
    ap.add_argument("--ids", default="data/flores200/calibration_ids.jsonl")
    ap.add_argument("--round1", default="results/p4/overnight_2026-12-13/full/judge/round1.jsonl")
    ap.add_argument("--out", default="data/calibration/calibration_review_azj_tur.xlsx")
    args, _ = ap.parse_known_args(argv)
    rows = review_rows(args.ids, args.round1)
    write_sheet(rows, args.out)
    print(f"wrote {args.out} with {len(rows)} items")


if __name__ == "__main__":
    main()
