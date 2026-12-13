"""P4-06 error audit: route-decoded judge decisions, conflict dossier and automatic error screen.

Run only after all judge decisions are recorded (the A/B -> route mapping is revealed here).

1. Route decoding: maps each Round 1/2/3 judge answer (and the team review choice) from
   A/B slots to `direct` / `pivot` by matching candidate text against translations.jsonl.
2. Conflict dossier: every judge conflict with source, both routes, the English pivot string,
   the reference and the judge's reasons per round.
3. Automatic error screen over all items per route (heuristics, not human judgments):
   - lost_number: a digit number of the source appears neither as digits nor spelled out in the output
     (same definition as src/translate/beyond_bleu.py); for the pivot
     route the loss is attributed to step 1 (source -> English) or step 2 (English -> target)
   - short_output / long_output: output/source character ratio < 0.5 or > 2.0

Usage:
    python src/eval/error_audit.py --out results/p4/error_audit
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.translate.beyond_bleu import numbers as _bb_numbers  # noqa: E402

JUDGE_MODEL = "gemini__gemma-4-26b-a4b-it"
DIRECTIONS: dict[str, dict[str, str]] = {
    "azj_tur": {
        "label": "AZ→TR",
        "translations": "results/p4/overnight_2026-12-13/full/translations.jsonl",
        "packets": "results/p4/overnight_2026-12-13/full/judge",
        "answers": f"results/p4/reduced_eval/azj_tur/{JUDGE_MODEL}",
        "conflicts": "results/p4/reduced_eval/analysis/azj_tur/conflicts_all_available.jsonl",
        "team": "data/calibration/team_review/review_azj_tur_team.xlsx",
    },
    "tur_azj": {
        "label": "TR→AZ",
        "translations": "results/p4/reverse_tur_azj/translations.jsonl",
        "packets": "results/p4/reverse_tur_azj/judge",
        "answers": f"results/p4/reduced_eval/tur_azj/{JUDGE_MODEL}",
        "conflicts": "results/p4/reduced_eval/analysis/tur_azj/conflicts_all_available.jsonl",
        "team": "data/calibration/team_review/review_tur_azj_team.xlsx",
    },
}
ROUTES = ("direct", "pivot")


def read_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def lost_numbers(source: str, output: str) -> list[str]:
    """Digit numbers of the source missing from the output (digits or spelled out), as in beyond_bleu."""
    return sorted((_bb_numbers(source) - _bb_numbers(output, spelled=True)).elements())


def slot_to_route(choice: str | None, packet: dict[str, Any], tr: dict[str, Any]) -> str | None:
    """Map an A/B choice in this packet's slot order to direct/pivot; tie/review pass through."""
    if choice is None:
        return None
    if choice in ("tie", "review"):
        return choice
    text = packet[choice]
    hits = [r for r in ROUTES if tr[r] == text]
    if len(hits) != 1:
        return "identical_outputs" if len(hits) == 2 else "unmatched"
    return hits[0]


def read_team(path: str | Path) -> dict[str, tuple[str, str]]:
    p = Path(path)
    if not p.is_file():
        return {}
    from openpyxl import load_workbook

    ws = load_workbook(p, read_only=True)["Review"]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    i_id, i_c, i_r = header.index("id"), header.index("Choice"), header.index("Reason")
    out = {}
    for r in rows:
        if r[i_id] and r[i_c]:
            c = str(r[i_c]).strip()
            out[str(r[i_id])] = (c.upper() if c.lower() in ("a", "b") else c.lower(), str(r[i_r] or ""))
    return out


def decode_direction(direction: str) -> dict[str, Any]:
    cfg = DIRECTIONS[direction]
    tr = read_jsonl(cfg["translations"])
    packets = {k: read_jsonl(f"{cfg['packets']}/round{k}.jsonl") for k in (1, 2, 3)}
    answers = {k: read_jsonl(f"{cfg['answers']}/round{k}/round{k}_answers.jsonl") for k in (1, 2, 3)}
    team = read_team(cfg["team"])
    ids = sorted(set().union(*(a.keys() for a in answers.values())))
    items = []
    for i in ids:
        row: dict[str, Any] = {"id": i}
        for k in (1, 2, 3):
            a = answers[k].get(i)
            row[f"round{k}"] = slot_to_route(a["choice"], packets[k][i], tr[i]) if a else None
        tc = team.get(i)
        row["team"] = slot_to_route(tc[0], packets[1][i], tr[i]) if tc else None
        items.append(row)
    counts = {
        key: dict(Counter(r[key] for r in items if r[key] is not None))
        for key in ("round1", "round2", "round3", "team")
    }
    return {"direction": direction, "items": items, "counts": counts}


def conflict_dossier(direction: str, decoded: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = DIRECTIONS[direction]
    tr = read_jsonl(cfg["translations"])
    dec = {r["id"]: r for r in decoded["items"]}
    out = []
    for i, c in read_jsonl(cfg["conflicts"]).items():
        t = tr[i]
        out.append(
            {
                "id": i,
                "direction": direction,
                "conflict_types": c.get("conflict_types", []),
                "judge_routes": {f"round{k}": dec[i][f"round{k}"] for k in (1, 2, 3)},
                "team_route": dec[i]["team"],
                "source": t["source"],
                "direct": t["direct"],
                "pivot_en": t["pivot_en"],
                "pivot": t["pivot"],
                "reference": t["reference"],
                "judge_reasons": c.get("reasons", {}),
            }
        )
    return out


def screen_direction(direction: str) -> dict[str, Any]:
    tr = read_jsonl(DIRECTIONS[direction]["translations"])
    flags: dict[str, list[dict[str, Any]]] = {
        "lost_number_direct": [],
        "lost_number_pivot": [],
        "short_output_direct": [],
        "short_output_pivot": [],
        "long_output_direct": [],
        "long_output_pivot": [],
    }
    step = Counter()
    for i, t in tr.items():
        src = t["source"]
        for r in ROUTES:
            lost = lost_numbers(src, t[r])
            if lost:
                rec = {"id": i, "lost": lost}
                if r == "pivot":
                    lost_en = lost_numbers(src, t["pivot_en"])
                    in_step1 = [n for n in lost if n in lost_en]
                    rec["lost_at"] = "step1_source_to_english" if in_step1 else "step2_english_to_target"
                    step[rec["lost_at"]] += 1
                flags[f"lost_number_{r}"].append(rec)
            ratio = len(t[r]) / max(1, len(src))
            if ratio < 0.5:
                flags[f"short_output_{r}"].append({"id": i, "ratio": round(ratio, 2)})
            elif ratio > 2.0:
                flags[f"long_output_{r}"].append({"id": i, "ratio": round(ratio, 2)})
    return {
        "direction": direction,
        "items": len(tr),
        "counts": {k: len(v) for k, v in flags.items()},
        "pivot_number_loss_by_step": dict(step),
        "flags": flags,
    }


def _ex(tr: dict[str, Any], rec: dict[str, Any], route: str) -> str:
    t = tr[rec["id"]]
    extra = f" (lost {', '.join(rec['lost'])}" + (f"; {rec['lost_at']}" if "lost_at" in rec else "") + ")" if "lost" in rec else ""
    lines = [f"- `{rec['id']}`{extra}", f"  - source: {t['source']}"]
    if route == "pivot":
        lines.append(f"  - English pivot: {t['pivot_en']}")
    lines.append(f"  - {route}: {t[route]}")
    return "\n".join(lines)


def render_markdown(decoded: dict[str, Any], dossiers: dict[str, list], screens: dict[str, Any]) -> str:
    L = [
        "# P4-06 Error Audit",
        "",
        "Generated by `src/eval/error_audit.py`. The A/B → route mapping is revealed here; all judge decisions",
        "were recorded before this step. Automatic flags are heuristics for locating errors, not human judgments.",
        "",
        "## 1. Judge decisions decoded to routes",
        "",
        "| Direction | Rater | direct | pivot | tie | review | n |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d, res in decoded.items():
        for key, name in (("round1", "Gemma R1 (blind)"), ("round2", "Gemma R2 (A/B swapped)"),
                          ("round3", "Gemma R3 (reference shown)"), ("team", "Team review (non-blind)")):
            c = res["counts"][key]
            L.append(f"| {DIRECTIONS[d]['label']} | {name} | {c.get('direct', 0)} | {c.get('pivot', 0)} "
                     f"| {c.get('tie', 0)} | {c.get('review', 0)} | {sum(c.values())} |")
    L += ["", "Per item (`—` = missing judgment, API failure):", ""]
    for d, res in decoded.items():
        L += [f"**{DIRECTIONS[d]['label']}**", "", "| id | R1 | R2 | R3 | Team |", "| --- | --- | --- | --- | --- |"]
        for r in res["items"]:
            L.append(f"| `{r['id']}` | {r['round1'] or '—'} | {r['round2'] or '—'} | {r['round3'] or '—'} | {r['team'] or '—'} |")
        L.append("")
    L += ["## 2. Conflict dossier (judge self-conflicts, routes revealed)", ""]
    for d, items in dossiers.items():
        for c in items:
            jr = c["judge_routes"]
            L += [
                f"### {DIRECTIONS[d]['label']} `{c['id']}` — {', '.join(c['conflict_types'])}",
                "",
                f"- Judge: R1 **{jr['round1'] or '—'}**, R2 **{jr['round2'] or '—'}**, R3 **{jr['round3'] or '—'}**; team: **{c['team_route'] or '—'}**",
                f"- Source: {c['source']}",
                f"- Direct: {c['direct']}",
                f"- English pivot: {c['pivot_en']}",
                f"- Pivot: {c['pivot']}",
                f"- Reference: {c['reference']}",
            ]
            for k, v in c["judge_reasons"].items():
                L.append(f"- Judge reason ({k}): {v}")
            L.append("")
    L += [
        "## 3. Automatic error screen (all items per direction)",
        "",
        "| Direction | n | lost number (direct) | lost number (pivot) | pivot loss at step 1 / step 2 | short output direct / pivot | long output direct / pivot |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for d, s in screens.items():
        c, st = s["counts"], s["pivot_number_loss_by_step"]
        L.append(
            f"| {DIRECTIONS[d]['label']} | {s['items']} | {c['lost_number_direct']} | {c['lost_number_pivot']} "
            f"| {st.get('step1_source_to_english', 0)} / {st.get('step2_english_to_target', 0)} "
            f"| {c['short_output_direct']} / {c['short_output_pivot']} | {c['long_output_direct']} / {c['long_output_pivot']} |"
        )
    L += ["", "Step 1 = number already missing in the English pivot string; step 2 = present in English, lost in the target.", ""]
    for d, s in screens.items():
        tr = read_jsonl(DIRECTIONS[d]["translations"])
        L += [f"### {DIRECTIONS[d]['label']} examples", ""]
        for key, route in (("lost_number_pivot", "pivot"), ("lost_number_direct", "direct")):
            L += [f"**{key}** (first 3)", ""]
            L += [_ex(tr, rec, route) for rec in s["flags"][key][:3]] or ["- none"]
            L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/p4/error_audit")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    decoded = {d: decode_direction(d) for d in DIRECTIONS}
    dossiers = {d: conflict_dossier(d, decoded[d]) for d in DIRECTIONS}
    screens = {d: screen_direction(d) for d in DIRECTIONS}
    dump = lambda name, obj: (out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dump("route_decoded_judgments.json", decoded)
    dump("conflict_dossier.json", dossiers)
    dump("error_screen.json", screens)
    (out / "ERROR_AUDIT.md").write_text(render_markdown(decoded, dossiers, screens), encoding="utf-8")
    print(f"wrote {out}/ERROR_AUDIT.md")


if __name__ == "__main__":
    main()
