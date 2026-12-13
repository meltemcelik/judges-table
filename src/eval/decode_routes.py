"""Isolated analyst-only post-judgment route decoder (A/B -> direct/pivot).

Route mapping is NOT required for order-consistency analysis or A/B human
calibration. Use this module only AFTER all independent LLM judge rounds and
independent bilingual human reviews are finalized, with an explicitly supplied
private mapping file kept strictly outside judge-facing contexts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analyze_judge_rounds import (
    _check_synthetic_guard,
    _direction_meta,
    _rate,
    _resolve_answer_paths,
    load_and_validate_answers,
    load_and_validate_packets,
)
from .evaluate_e1 import check_coverage, index_rows
from .prepare_e1_traps import read_jsonl

VALID_ROUTES: frozenset[str] = frozenset({"direct", "pivot"})
DECODED_CATEGORIES: tuple[str, ...] = ("direct", "pivot", "tie", "review")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_and_validate_route_key(
    key_path: Path,
    *,
    expected_ids: dict[str, Any],
    r3_alignment: dict[str, str],
) -> dict[int, dict[str, dict[str, str]]]:
    """Load an explicit analyst-supplied route key and verify symmetry & coverage."""
    key_path = Path(key_path)
    if not key_path.is_file():
        raise ValueError(f"route key file not found: {key_path}")

    raw_rows = list(read_jsonl(key_path))
    if not raw_rows:
        raise ValueError(f"empty route key file: {key_path}")

    by_round: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    for idx, row in enumerate(raw_rows, 1):
        r_id = row.get("round")
        if isinstance(r_id, bool) or r_id not in (1, 2, 3):
            raise ValueError(f"{key_path} row {idx}: invalid round {r_id!r}")
        a_val, b_val = row.get("A"), row.get("B")
        if {a_val, b_val} != VALID_ROUTES:
            raise ValueError(
                f"{key_path} row {idx} ({row.get('id')}): invalid mapping A={a_val!r}, B={b_val!r}; "
                "must be a permutation of ('direct', 'pivot')"
            )
        by_round[r_id].append(row)

    indexed: dict[int, dict[str, dict[str, str]]] = {}
    for r_id in (1, 2, 3):
        round_map = index_rows(by_round[r_id], f"route key round {r_id}")
        check_coverage(round_map, expected_ids, f"route key round {r_id}")
        indexed[r_id] = {
            ident: {"A": row["A"], "B": row["B"]}
            for ident, row in round_map.items()
        }

    # Verify key ordering matches frozen Round 1 <-> Round 2 swap and Round 3 alignment.
    for ident in expected_ids:
        k1, k2, k3 = indexed[1][ident], indexed[2][ident], indexed[3][ident]
        if k1["A"] != k2["B"] or k1["B"] != k2["A"]:
            raise ValueError(
                f"{ident}: route key round 2 is not the exact swap of round 1 "
                f"(r1={k1}, r2={k2})"
            )
        expected_k3 = k1 if r3_alignment[ident] == "same" else k2
        if k3 != expected_k3:
            raise ValueError(
                f"{ident}: route key round 3 ({k3}) disagrees with frozen round 3 alignment "
                f"({r3_alignment[ident]!r}, expected {expected_k3})"
            )

    return indexed


def verify_key_against_translations(
    translations_path: Path,
    *,
    packets_r1: dict[str, dict[str, Any]],
    key_r1: dict[str, dict[str, str]],
) -> None:
    """Optional check verifying frozen candidate strings match the mapped direct/pivot outputs."""
    rows = list(read_jsonl(Path(translations_path)))
    trans = index_rows(rows, "frozen translations")
    check_coverage(trans, packets_r1, "translations vs frozen judge packets")
    for ident, pkt in packets_r1.items():
        tr = trans[ident]
        if tr.get("source") != pkt["source"]:
            raise ValueError(f"{ident}: translation source disagrees with frozen round 1 packet")
        route_a, route_b = key_r1[ident]["A"], key_r1[ident]["B"]
        if pkt["A"] != tr.get(route_a) or pkt["B"] != tr.get(route_b):
            raise ValueError(
                f"{ident}: route key mapping ({route_a}/{route_b}) does not match frozen candidate text"
            )


def decode_three_round_preferences(
    *,
    key_path: Path,
    judge_dir: Path,
    answer_paths: dict[int, Path],
    direction: str,
    translations_path: Path | None = None,
    allow_synthetic: bool = False,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Decode validated A/B judge answers into direct/pivot preferences."""
    packets, ordered_ids, r3_alignment = load_and_validate_packets(judge_dir, direction)
    answers = load_and_validate_answers(answer_paths, packets[1])
    is_synthetic, identity = _check_synthetic_guard(
        answer_paths,
        answers,
        allow_synthetic=allow_synthetic,
        out_dir=out_dir,
    )
    if identity.get("direction"):
        meta_dir = str(identity["direction"])
        if meta_dir != direction and not (allow_synthetic and meta_dir.startswith(f"{direction}_")):
            raise ValueError(
                f"direction mismatch: requested={direction!r}, run_metadata={meta_dir!r}"
            )

    key_by_round = load_and_validate_route_key(
        key_path,
        expected_ids=packets[1],
        r3_alignment=r3_alignment,
    )
    if translations_path is not None:
        verify_key_against_translations(
            translations_path,
            packets_r1=packets[1],
            key_r1=key_by_round[1],
        )

    decoded_rows: list[dict[str, Any]] = []
    per_round_decoded: dict[int, list[str]] = {1: [], 2: [], 3: []}
    unanimous_direct = 0
    unanimous_pivot = 0
    unanimous_tie = 0
    unanimous_review = 0

    for ident in ordered_ids:
        dec: dict[int, str] = {}
        for r_id in (1, 2, 3):
            choice = answers[r_id][ident]["choice"]
            mapped = key_by_round[r_id][ident].get(choice, choice)
            dec[r_id] = mapped
            per_round_decoded[r_id].append(mapped)

        if dec[1] == dec[2] == dec[3]:
            if dec[1] == "direct":
                unanimous_direct += 1
            elif dec[1] == "pivot":
                unanimous_pivot += 1
            elif dec[1] == "tie":
                unanimous_tie += 1
            elif dec[1] == "review":
                unanimous_review += 1

        decoded_rows.append(
            {
                "id": ident,
                "direction": direction,
                "round1_route_preference": dec[1],
                "round2_route_preference": dec[2],
                "round3_route_preference": dec[3],
                "unanimous": dec[1] == dec[2] == dec[3],
            }
        )

    n = len(ordered_ids)
    per_round_summary: dict[str, Any] = {}
    for r_id in (1, 2, 3):
        counts = Counter(per_round_decoded[r_id])
        decisive = counts["direct"] + counts["pivot"]
        per_round_summary[f"round{r_id}"] = {
            "counts": {c: counts.get(c, 0) for c in DECISIVE_AND_OTHER()},
            "rates": {c: _rate(counts.get(c, 0), n) for c in DECISIVE_AND_OTHER()},
            "decisive_count": decisive,
            "direct_win_rate_of_decisive": _rate(counts["direct"], decisive),
            "pivot_win_rate_of_decisive": _rate(counts["pivot"], decisive),
        }

    summary = {
        "direction": direction,
        "examples": n,
        "is_synthetic": is_synthetic,
        "output_kind": "synthetic_mock" if is_synthetic else "llm_judge",
        "model_identity": identity,
        "verified_against_translations": translations_path is not None,
        "per_round": per_round_summary,
        "three_round_unanimous": {
            "direct": unanimous_direct,
            "pivot": unanimous_pivot,
            "tie": unanimous_tie,
            "review": unanimous_review,
            "total_unanimous": unanimous_direct + unanimous_pivot + unanimous_tie + unanimous_review,
        },
        "decoded_at": _now_utc(),
    }
    return summary, decoded_rows


def DECISIVE_AND_OTHER() -> tuple[str, ...]:
    return DECODED_CATEGORIES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", required=True, help="Translation direction (azj_tur, tur_azj)")
    parser.add_argument("--key", type=Path, required=True, help="Analyst-supplied PRIVATE_route_key.jsonl")
    parser.add_argument("--judge-dir", type=Path, help="Frozen judge packets dir (defaults by --direction)")
    parser.add_argument("--answers-root", type=Path, help="Runner output root containing round{1,2,3}/round{1,2,3}_answers.jsonl")
    parser.add_argument("--round1", type=Path)
    parser.add_argument("--round2", type=Path)
    parser.add_argument("--round3", type=Path)
    parser.add_argument("--translations", type=Path, help="Optional frozen translations.jsonl to verify candidate text")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for decoded route preferences")
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args(argv)

    judge_dir = args.judge_dir or Path(_direction_meta(args.direction)["judge_dir"])
    if not str(judge_dir):
        raise SystemExit("--judge-dir is required for custom directions")
    answer_paths = _resolve_answer_paths(args)

    summary, decoded_rows = decode_three_round_preferences(
        key_path=args.key,
        judge_dir=judge_dir,
        answer_paths=answer_paths,
        direction=args.direction,
        translations_path=args.translations,
        allow_synthetic=args.allow_synthetic,
        out_dir=args.out_dir,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "route_preferences.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (args.out_dir / "decoded_decisions.jsonl").open("w", encoding="utf-8") as stream:
        for row in decoded_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
