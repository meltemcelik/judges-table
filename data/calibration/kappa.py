"""Cohen's kappa between bilingual reviewers and the round-1 LLM judge on the calibration items.

Policy (frozen in data/flores200/calibration_manifest.jsonl): decisions are compared with judge
round 1 only, in round-1 A/B space; `tie` is a category; an item where either side answered
`review` is unresolved and excluded from the kappa denominator, and the coverage is reported.

Usage:
    python data/calibration/kappa.py --human data/calibration/review_ASYA.xlsx \
        --judge results/p4/judge_answers/round1.jsonl --out results/p4/calibration
    # two reviewers: also reports human-human agreement
    python data/calibration/kappa.py --human review_1.xlsx review_2.xlsx --judge round1.jsonl

Judge answers are JSONL rows {"id", "round": 1, "choice": "A|B|tie|review", "reason"}.
Writes kappa.json, disagreements.jsonl and KAPPA.md to --out.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

CHOICES = ("A", "B", "tie", "review")
LABELS = ("A", "B", "tie")


def norm_choice(value, where):
    v = str(value or "").strip()
    low = v.lower()
    for c in CHOICES:
        if low == c.lower():
            return c
    raise SystemExit(f"{where}: invalid or empty choice {value!r} (use A, B, tie or review)")


def read_human(path):
    """Return {id: (choice, reason)} from a filled review sheet (.xlsx) or a CSV with id,choice,reason."""
    path = Path(path)
    out = {}
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, data_only=True)["Review"]
        header = [c.value for c in ws[1]]
        i_id, i_choice, i_reason = header.index("id"), header.index("Choice"), header.index("Reason")
        rows = [(r[i_id], r[i_choice], r[i_reason]) for r in ws.iter_rows(min_row=2, values_only=True) if r[i_id]]
    else:
        import csv
        with open(path, encoding="utf-8") as f:
            rows = [(r["id"], r["choice"], r.get("reason")) for r in csv.DictReader(f)]
    for ident, choice, reason in rows:
        out[ident] = (norm_choice(choice, f"{path.name} {ident}"), reason or "")
    return out


def read_judge(path, ids):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"judge answers miss {len(missing)} calibration items, e.g. {missing[:3]}")
    out = {}
    for i in ids:
        if rows[i].get("round") != 1:
            raise SystemExit(f"{i}: judge answer is not from round 1")
        out[i] = (norm_choice(rows[i].get("choice"), f"judge {i}"), rows[i].get("reason", ""))
    return out


def cohen_kappa(a, b, labels=LABELS):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def compare(first, second, ids):
    resolved = [i for i in ids if "review" not in (first[i][0], second[i][0])]
    a, b = [first[i][0] for i in resolved], [second[i][0] for i in resolved]
    k = cohen_kappa(a, b)
    confusion = {x: {y: sum(1 for p, q in zip(a, b) if p == x and q == y) for y in LABELS} for x in LABELS}
    return {"items": len(ids), "resolved": len(resolved), "unresolved_review": len(ids) - len(resolved),
            "coverage": round(len(resolved) / len(ids), 4) if ids else None,
            "observed_agreement": round(sum(p == q for p, q in zip(a, b)) / len(a), 4) if a else None,
            "cohen_kappa": round(k, 4) if k is not None else None, "confusion_rows_first_cols_second": confusion,
            "disagreement_ids": [i for i in resolved if first[i][0] != second[i][0]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", nargs="+", required=True, help="filled review sheet(s)")
    ap.add_argument("--judge", required=True, help="round-1 judge answers (JSONL)")
    ap.add_argument("--ids", default="data/flores200/calibration_ids.jsonl")
    ap.add_argument("--round1", default="results/p4/overnight_2026-12-13/full/judge/round1.jsonl")
    ap.add_argument("--out", default="results/p4/calibration")
    args, _ = ap.parse_known_args(argv)

    with open(args.ids, encoding="utf-8") as f:
        ids = [json.loads(l)["id"] for l in f if l.strip()]
    packets = {}
    with open(args.round1, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                packets[r["id"]] = r
    humans = []
    for path in args.human:
        h = read_human(path)
        missing = [i for i in ids if i not in h]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} calibration items have no choice, e.g. {missing[:3]}")
        humans.append((Path(path).stem, h))
    judge = read_judge(args.judge, ids)

    report = {"policy": "round-1 A/B space; tie is a category; review excluded from the denominator",
              "human_vs_judge": {}, "human_vs_human": {}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dis_rows = []
    for name, h in humans:
        res = compare(h, judge, ids)
        report["human_vs_judge"][name] = res
        for i in res["disagreement_ids"]:
            dis_rows.append({"id": i, "reviewer": name, "human": h[i][0], "human_reason": h[i][1],
                             "judge": judge[i][0], "judge_reason": judge[i][1],
                             "source": packets[i]["source"], "A": packets[i]["A"], "B": packets[i]["B"]})
    for x in range(len(humans)):
        for y in range(x + 1, len(humans)):
            report["human_vs_human"][f"{humans[x][0]} vs {humans[y][0]}"] = compare(humans[x][1], humans[y][1], ids)

    (out / "kappa.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out / "disagreements.jsonl", "w", encoding="utf-8") as f:
        for r in dis_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = ["# Judge calibration: bilingual reviewer vs LLM judge (round 1)", "",
             f"{len(ids)} calibration items frozen before any output. {report['policy']}.", "",
             "| Comparison | Resolved / items | Agreement | Cohen's kappa |", "| --- | ---: | ---: | ---: |"]
    for group in ("human_vs_judge", "human_vs_human"):
        for name, r in report[group].items():
            label = f"{name} vs judge" if group == "human_vs_judge" else name
            lines.append(f"| {label} | {r['resolved']} / {r['items']} | {r['observed_agreement']} | {r['cohen_kappa']} |")
    lines += ["", f"Disagreements to read before trusting the score: `disagreements.jsonl` ({len(dis_rows)} rows)."]
    (out / "KAPPA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
