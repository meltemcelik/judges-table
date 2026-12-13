"""Direction-specific Cohen's kappa between bilingual human reviewers and round-1 LLM judge.

Primary metric (frozen policy, data/flores200/calibration_manifest.jsonl): resolved three-category
agreement and Cohen's kappa over ("A", "B", "tie") in Round-1 A/B candidate space. `tie` is a category;
`review` is unresolved and excluded from the kappa denominator, with coverage reported.
Additional metrics reported explicitly with sample coverage:
  - four_category_supplementary: all items over ("A", "B", "tie", "review")
  - decisive_ab_only: items where both raters chose "A" or "B"

Degenerate/undefined kappa cases (empty sample or zero variance where p_e == 1.0) return None
with an explicit reason; numerical kappa values are never fabricated.

Usage:
    python data/calibration/kappa.py --direction azj_tur \
        --human data/calibration/review_azj_tur_NAME.xlsx \
        --judge results/p4/judge_runs/azj_tur/<model>/round1/round1_answers.jsonl
    python data/calibration/kappa.py --direction tur_azj \
        --human data/calibration/review_tur_azj_NAME.xlsx \
        --judge results/p4/judge_runs/tur_azj/<model>/round1/round1_answers.jsonl

Writes kappa.json, confusion_matrix.csv, disagreements.jsonl, and KAPPA.md to --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHOICES: tuple[str, ...] = ("A", "B", "tie", "review")
LABELS: tuple[str, ...] = ("A", "B", "tie")
DECISIVE_LABELS: tuple[str, ...] = ("A", "B")

DIRECTION_DEFAULTS: dict[str, dict[str, str]] = {
    "azj_tur": {
        "round1": "results/p4/overnight_2026-12-13/full/judge/round1.jsonl",
        "out": "results/p4/calibration/azj_tur",
        "source_header": "Azerbaijani source",
        "instruction_token": "Turkish",
    },
    "tur_azj": {
        "round1": "results/p4/reverse_tur_azj/judge/round1.jsonl",
        "out": "results/p4/calibration/tur_azj",
        "source_header": "Turkish source",
        "instruction_token": "Azerbaijani",
    },
}

FORBIDDEN_AI_REVIEWER_TOKENS: frozenset[str] = frozenset(
    {"ai", "llm", "gpt", "mock", "synthetic", "bot", "judge", "auto"}
)


def norm_choice(value: Any, where: str) -> str:
    v = str(value or "").strip()
    low = v.lower()
    for c in CHOICES:
        if low == c.lower():
            return c
    raise SystemExit(f"{where}: invalid or empty choice {value!r} (use A, B, tie or review)")


def _check_not_ai_reviewer(name: str, path: Path) -> None:
    tokens = {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}
    bad = tokens & FORBIDDEN_AI_REVIEWER_TOKENS
    if bad:
        raise SystemExit(
            f"{path.name}: reviewer identity {name!r} looks non-human ({sorted(bad)}); "
            "AI-generated annotations cannot be used as independent human calibration"
        )


def read_ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ident = row.get("id")
            if not isinstance(ident, str) or not ident.strip():
                raise SystemExit(f"{path}:{line_no}: missing calibration id")
            if ident in seen:
                raise SystemExit(f"{path}:{line_no}: duplicate calibration id {ident!r}")
            seen.add(ident)
            ids.append(ident)
    if not ids:
        raise SystemExit(f"{path}: calibration IDs file is empty")
    return ids


def read_round1_packets(path: Path, ids: list[str], *, direction: str | None = None) -> dict[str, dict[str, Any]]:
    packets: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ident = row.get("id")
            if not isinstance(ident, str) or not ident.strip():
                raise SystemExit(f"{path}:{line_no}: missing packet id")
            if ident in packets:
                raise SystemExit(f"{path}:{line_no}: duplicate packet id {ident!r}")
            if row.get("round") != 1:
                raise SystemExit(f"{path}:{line_no} ({ident}): packet is not round 1")
            if "reference" in row:
                raise SystemExit(f"{path}:{line_no} ({ident}): blind round-1 packet contains reference")
            packets[ident] = row

    missing = [i for i in ids if i not in packets]
    if missing:
        raise SystemExit(f"{path}: missing {len(missing)} calibration IDs in round-1 packets, e.g. {missing[:3]}")

    if direction in DIRECTION_DEFAULTS:
        expected_tok = DIRECTION_DEFAULTS[direction]["instruction_token"]
        other_tok = "Azerbaijani" if expected_tok == "Turkish" else "Turkish"
        for i in ids:
            instr = str(packets[i].get("instruction", ""))
            if other_tok in instr and expected_tok not in instr:
                raise SystemExit(
                    f"{path} ({i}): round-1 packet instruction appears to belong to the opposite direction "
                    f"(expected {expected_tok!r} for direction {direction!r})"
                )
    return packets


def read_human(
    path: str | Path,
    *,
    packets: dict[str, dict[str, Any]] | None = None,
    direction: str | None = None,
    return_meta: bool = False,
) -> Any:
    """Return {id: (choice, reason)} (or (rows, meta) if return_meta=True) with duplicate & alignment checks."""
    path = Path(path)
    out: dict[str, tuple[str, str]] = {}
    reviewer_name = ""
    review_date = ""

    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(path, data_only=True)
        if "Review" not in wb.sheetnames:
            raise SystemExit(f"{path.name}: missing 'Review' worksheet")
        if "Instructions" in wb.sheetnames:
            info = wb["Instructions"]
            reviewer_name = str(info["B3"].value or "").strip()
            review_date = str(info["B4"].value or "").strip()
        ws = wb["Review"]
        header = [c.value for c in ws[1]]
        if direction in DIRECTION_DEFAULTS:
            expected_src_header = DIRECTION_DEFAULTS[direction]["source_header"]
            if expected_src_header not in header:
                raise SystemExit(
                    f"{path.name}: source column {expected_src_header!r} not found in header {header} "
                    f"for direction {direction!r}"
                )
        try:
            i_id = header.index("id")
            i_choice = header.index("Choice")
            i_reason = header.index("Reason")
        except ValueError as exc:
            raise SystemExit(f"{path.name}: missing required column in header {header}: {exc}") from exc

        i_src = next((idx for idx, h in enumerate(header) if isinstance(h, str) and h.endswith(" source")), None)
        i_a = header.index("Translation A") if "Translation A" in header else None
        i_b = header.index("Translation B") if "Translation B" in header else None

        rows = []
        for row_num, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
            if r[i_id] is None and r[i_choice] is None:
                continue
            ident = str(r[i_id] or "").strip()
            if not ident:
                raise SystemExit(f"{path.name} row {row_num}: missing id")
            if packets is not None and ident in packets:
                pkt = packets[ident]
                if i_src is not None and r[i_src] != pkt["source"]:
                    raise SystemExit(f"{path.name} ({ident}): source text does not match round-1 packet")
                if i_a is not None and r[i_a] != pkt["A"]:
                    raise SystemExit(f"{path.name} ({ident}): Translation A does not match round-1 order")
                if i_b is not None and r[i_b] != pkt["B"]:
                    raise SystemExit(f"{path.name} ({ident}): Translation B does not match round-1 order")
            rows.append((ident, r[i_choice], r[i_reason]))
    else:
        with open(path, encoding="utf-8") as f:
            rows = [(str(r["id"]).strip(), r["choice"], r.get("reason")) for r in csv.DictReader(f)]

    for ident, choice, reason in rows:
        if ident in out:
            raise SystemExit(f"{path.name}: duplicate id {ident!r}")
        out[ident] = (norm_choice(choice, f"{path.name} {ident}"), str(reason or "").strip())

    if reviewer_name:
        _check_not_ai_reviewer(reviewer_name, path)

    meta = {
        "reviewer_name": reviewer_name or path.stem,
        "review_date": review_date,
        "file": str(path),
    }
    return (out, meta) if return_meta else out


def read_judge(
    path: str | Path,
    ids: list[str],
    *,
    direction: str | None = None,
    allow_synthetic: bool = False,
) -> dict[str, tuple[str, str]]:
    path = Path(path)
    meta_path = path.parent / "run_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("is_mock") or meta.get("output_kind") == "synthetic_mock") and not allow_synthetic:
            raise SystemExit(
                f"{path}: synthetic/mock judge answers detected; cannot report real human-judge calibration "
                "(pass --allow-synthetic only for offline pipeline verification)"
            )
        if direction is not None and meta.get("direction"):
            mdir = str(meta["direction"])
            if mdir != direction and not (allow_synthetic and mdir.startswith(f"{direction}_")):
                raise SystemExit(
                    f"{path}: judge run_metadata direction {mdir!r} disagrees with --direction {direction!r}"
                )

    rows: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            ident = r.get("id")
            if not isinstance(ident, str) or not ident.strip():
                raise SystemExit(f"{path}:{line_no}: missing judge item id")
            if ident in rows:
                raise SystemExit(f"{path}:{line_no}: duplicate judge item id {ident!r}")
            reason = str(r.get("reason", ""))
            if not allow_synthetic and (
                "SYNTHETIC MOCK JUDGMENT" in reason or "SIMULATED software smoke check" in reason
            ):
                raise SystemExit(f"{path}:{line_no} ({ident}): synthetic/simulated judge output detected")
            rows[ident] = r

    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"judge answers miss {len(missing)} calibration items, e.g. {missing[:3]}")
    out: dict[str, tuple[str, str]] = {}
    for i in ids:
        if rows[i].get("round") != 1 or isinstance(rows[i].get("round"), bool):
            raise SystemExit(f"{i}: judge answer is not from round 1")
        out[i] = (norm_choice(rows[i].get("choice"), f"judge {i}"), str(rows[i].get("reason", "")).strip())
    return out


def cohen_kappa_stats(a: list[str], b: list[str], labels: tuple[str, ...] = CHOICES) -> dict[str, Any]:
    """Compute observed agreement, expected agreement, and Cohen's kappa without fabricating undefined values."""
    if len(a) != len(b):
        raise ValueError("rating sequences must have equal length")
    n = len(a)
    if n == 0:
        return {
            "items": 0,
            "observed_agreement": None,
            "expected_agreement_pe": None,
            "cohen_kappa": None,
            "kappa_undefined_reason": "empty_sample",
        }
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return {
            "items": n,
            "observed_agreement": round(po, 4),
            "expected_agreement_pe": round(pe, 4),
            "cohen_kappa": None,
            "kappa_undefined_reason": "degenerate_zero_variance_pe_equals_1",
        }
    k = (po - pe) / (1.0 - pe)
    return {
        "items": n,
        "observed_agreement": round(po, 4),
        "expected_agreement_pe": round(pe, 4),
        "cohen_kappa": round(k, 4),
        "kappa_undefined_reason": None,
    }


def cohen_kappa(a: list[str], b: list[str], labels: tuple[str, ...] = CHOICES) -> float | None:
    """Return unrounded Cohen's kappa or None when undefined (empty or p_e == 1)."""
    if len(a) != len(b):
        raise ValueError("rating sequences must have equal length")
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def _confusion(a: list[str], b: list[str], labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    return {x: {y: sum(1 for p, q in zip(a, b) if p == x and q == y) for y in labels} for x in labels}


def _distribution(xs: list[str], labels: tuple[str, ...]) -> dict[str, int]:
    c = Counter(xs)
    return {l: c.get(l, 0) for l in labels}


def _scope_block(first: dict[str, tuple[str, str]], second: dict[str, tuple[str, str]], subset_ids: list[str], total_items: int, labels: tuple[str, ...]) -> dict[str, Any]:
    a = [first[i][0] for i in subset_ids]
    b = [second[i][0] for i in subset_ids]
    stats = cohen_kappa_stats(a, b, labels=labels)
    return {
        **stats,
        "coverage": round(len(subset_ids) / total_items, 4) if total_items else None,
        "confusion_rows_first_cols_second": _confusion(a, b, labels),
        "first_distribution": _distribution(a, labels),
        "second_distribution": _distribution(b, labels),
        "disagreement_ids": [i for i in subset_ids if first[i][0] != second[i][0]],
    }


def compare(first: dict[str, tuple[str, str]], second: dict[str, tuple[str, str]], ids: list[str]) -> dict[str, Any]:
    """Compare two rating sets: resolved 3-cat primary result (review excluded) plus 4-cat & decisive A/B analyses."""
    total = len(ids)
    four_cat = _scope_block(first, second, ids, total, CHOICES)

    resolved_ids = [i for i in ids if "review" not in (first[i][0], second[i][0])]
    resolved_block = _scope_block(first, second, resolved_ids, total, LABELS)
    resolved_block["resolved"] = len(resolved_ids)
    resolved_block["unresolved_review"] = total - len(resolved_ids)
    primary = resolved_block

    decisive_ids = [i for i in ids if first[i][0] in DECISIVE_LABELS and second[i][0] in DECISIVE_LABELS]
    decisive_block = _scope_block(first, second, decisive_ids, total, DECISIVE_LABELS)

    return {
        "primary_scope": "resolved_three_category",
        "items": total,
        "coverage": primary["coverage"],
        "observed_agreement": primary["observed_agreement"],
        "expected_agreement_pe": primary["expected_agreement_pe"],
        "cohen_kappa": primary["cohen_kappa"],
        "kappa_undefined_reason": primary["kappa_undefined_reason"],
        "confusion_rows_first_cols_second": primary["confusion_rows_first_cols_second"],
        "distributions": {
            "first": primary["first_distribution"],
            "second": primary["second_distribution"],
        },
        "all_disagreement_ids": four_cat["disagreement_ids"],
        "resolved": len(resolved_ids),
        "unresolved_review": total - len(resolved_ids),
        "resolved_coverage": resolved_block["coverage"],
        "disagreement_ids": resolved_block["disagreement_ids"],
        "resolved_three_category": resolved_block,
        "four_category_supplementary": four_cat,
        "decisive_ab_only": decisive_block,
    }


def _classify_disagreement(c1: str, c2: str) -> str:
    if c1 in DECISIVE_LABELS and c2 in DECISIVE_LABELS:
        return "decisive_ab"
    if "review" in (c1, c2):
        return "review_transition"
    return "tie_transition"


def write_confusion_csv(path: Path, report: dict[str, Any]) -> None:
    fields = ["group", "comparison", "scope", "row_label", "col_A", "col_B", "col_tie", "col_review"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for group in ("human_vs_judge", "human_vs_human"):
            for comp_name, res in report[group].items():
                for scope_key, labels in (
                    ("resolved_three_category", LABELS),
                    ("four_category_supplementary", CHOICES),
                    ("decisive_ab_only", DECISIVE_LABELS),
                ):
                    cm = res[scope_key]["confusion_rows_first_cols_second"]
                    for row_label in labels:
                        row = {
                            "group": group,
                            "comparison": comp_name,
                            "scope": scope_key,
                            "row_label": row_label,
                            "col_A": cm[row_label].get("A", ""),
                            "col_B": cm[row_label].get("B", ""),
                            "col_tie": cm[row_label].get("tie", ""),
                            "col_review": cm[row_label].get("review", ""),
                        }
                        w.writerow(row)


def _fmt_kappa(block: dict[str, Any]) -> str:
    if block["cohen_kappa"] is None:
        return f"undefined ({block['kappa_undefined_reason']})"
    return str(block["cohen_kappa"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direction", default="azj_tur", help="Translation direction (azj_tur, tur_azj, or custom)")
    ap.add_argument("--human", nargs="+", required=True, help="Filled bilingual review sheet(s) (.xlsx or .csv)")
    ap.add_argument("--judge", required=True, help="Round-1 judge answers JSONL")
    ap.add_argument("--ids", default="data/flores200/calibration_ids.jsonl")
    ap.add_argument("--round1", help="Round-1 blind packets JSONL (defaults by --direction)")
    ap.add_argument("--out", help="Output directory (defaults to results/p4/calibration/<direction>)")
    ap.add_argument(
        "--allow-human-superset",
        action="store_true",
        help="Allow a completed 100-item human workbook to be evaluated on a frozen subset of --ids",
    )
    ap.add_argument("--allow-synthetic", action="store_true", help="Permit synthetic/mock judge answers for offline testing only")
    args, _ = ap.parse_known_args(argv)

    defaults = DIRECTION_DEFAULTS.get(args.direction, {})
    round1_path = Path(args.round1 or defaults.get("round1", ""))
    out_dir = Path(args.out or defaults.get("out", f"results/p4/calibration/{args.direction}"))
    if not str(round1_path):
        raise SystemExit("--round1 is required for custom --direction values")

    ids = read_ids(Path(args.ids))
    expected_set = set(ids)
    packets = read_round1_packets(round1_path, ids, direction=args.direction)

    humans: list[tuple[str, dict[str, tuple[str, str]], dict[str, Any]]] = []
    seen_reviewers: set[str] = set()
    human_total_rows: dict[str, int] = {}
    for path_str in args.human:
        h, meta = read_human(path_str, packets=packets, direction=args.direction, return_meta=True)
        missing = [i for i in ids if i not in h]
        extra = [i for i in h if i not in expected_set]
        if missing or (extra and not args.allow_human_superset):
            raise SystemExit(
                f"{path_str}: calibration ID mismatch ({len(missing)} missing, {len(extra)} unexpected)"
            )
        reviewer_key = meta["reviewer_name"]
        if reviewer_key in seen_reviewers:
            raise SystemExit(
                f"{path_str}: duplicate reviewer identity {reviewer_key!r}; assign distinct reviewer names"
            )
        seen_reviewers.add(reviewer_key)
        human_total_rows[reviewer_key] = len(h)
        humans.append((reviewer_key, h, meta))

    judge = read_judge(args.judge, ids, direction=args.direction, allow_synthetic=args.allow_synthetic)

    is_subset = bool(args.allow_human_superset and any(v > len(ids) for v in human_total_rows.values()))
    report: dict[str, Any] = {
        "direction": args.direction,
        "items": len(ids),
        "is_subset": is_subset,
        "human_workbook_items": human_total_rows,
        "is_synthetic_judge": args.allow_synthetic,
        "policy": (
            "Primary (frozen manifest policy): resolved 3-category (A, B, tie) in Round-1 A/B space; "
            "tie is a category, review is unresolved and excluded from the kappa denominator with coverage reported. "
            "Supplementary: 4-category (A, B, tie, review) over all items and decisive A/B-only, "
            "each with explicit sample coverage. Undefined kappa (empty or p_e == 1) is null."
        ),
        "reviewers": [m for _, _, m in humans],
        "human_vs_judge": {},
        "human_vs_human": {},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    dis_rows: list[dict[str, Any]] = []
    for name, h, _ in humans:
        res = compare(h, judge, ids)
        report["human_vs_judge"][name] = res
        for i in res["all_disagreement_ids"]:
            dis_rows.append(
                {
                    "id": i,
                    "direction": args.direction,
                    "reviewer": name,
                    "human": h[i][0],
                    "human_reason": h[i][1],
                    "judge": judge[i][0],
                    "judge_reason": judge[i][1],
                    "includes_review": "review" in (h[i][0], judge[i][0]),
                    "disagreement_type": _classify_disagreement(h[i][0], judge[i][0]),
                    "source": packets[i]["source"],
                    "A": packets[i]["A"],
                    "B": packets[i]["B"],
                }
            )

    for x in range(len(humans)):
        for y in range(x + 1, len(humans)):
            pair_name = f"{humans[x][0]} vs {humans[y][0]}"
            report["human_vs_human"][pair_name] = compare(humans[x][1], humans[y][1], ids)

    (out_dir / "kappa.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_confusion_csv(out_dir / "confusion_matrix.csv", report)
    with open(out_dir / "disagreements.jsonl", "w", encoding="utf-8") as f:
        for r in dis_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    subset_note = (
        f"\n> **REDUCED SUBSET CALIBRATION ({len(ids)} items evaluated from larger human workbook).** "
        "Small sample size yields wide confidence intervals for Cohen's kappa; interpret as proof-of-concept diagnostics only.\n"
        if is_subset
        else ""
    )
    lines = [
        f"# Judge Calibration ({args.direction}): Bilingual Reviewer vs LLM Judge (Round 1)",
        "",
        subset_note.strip(),
        f"{len(ids)} calibration items frozen before any model output. {report['policy']}",
        "",
        "## Primary Result — Resolved Three-Category Agreement (`A`, `B`, `tie`; `review` excluded)",
        "",
        "| Comparison | Resolved Items (Coverage) | Unresolved `review` | Observed Agreement | Cohen's Kappa |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for group in ("human_vs_judge", "human_vs_human"):
        for name, r in report[group].items():
            label = f"{name} vs judge" if group == "human_vs_judge" else name
            r3 = r["resolved_three_category"]
            lines.append(
                f"| {label} | {r3['resolved']} / {r['items']} ({r3['coverage']}) | {r3['unresolved_review']} "
                f"| {r3['observed_agreement']} | {_fmt_kappa(r3)} |"
            )

    lines += [
        "",
        "## Supplementary Results (Explicit Coverage — Do Not Replace Primary Result)",
        "",
        "| Comparison | Four-Category (all items) | Four-Category κ | Decisive A/B-Only | Decisive A/B κ |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for group in ("human_vs_judge", "human_vs_human"):
        for name, r in report[group].items():
            label = f"{name} vs judge" if group == "human_vs_judge" else name
            p4 = r["four_category_supplementary"]
            d2 = r["decisive_ab_only"]
            lines.append(
                f"| {label} | {p4['items']} / {r['items']} ({p4['coverage']}) | {_fmt_kappa(p4)} "
                f"| {d2['items']} / {r['items']} ({d2['coverage']}) | {_fmt_kappa(d2)} |"
            )

    lines += [
        "",
        "## Artifacts",
        "",
        f"- `kappa.json`: full structured metrics, category distributions, and confusion matrices",
        f"- `confusion_matrix.csv`: tabular confusion matrices for all scopes",
        f"- `disagreements.jsonl`: {len(dis_rows)} item-level human-vs-judge disagreements to inspect before reporting",
    ]
    (out_dir / "KAPPA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
