"""Three-round blinded judge analyzer, conflict detector, and bilingual review I/O.

Supports both translation directions (azj_tur, tur_azj) without needing private
route keys. Normalizes Round 1, Round 2, and Round 3 decisions into Round-1 A/B
candidate order before computing order consistency, position-bias indicators,
reference-induced changes, three-round agreement, and conflict flags.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .evaluate_e1 import check_coverage, index_rows
from .prepare_e1_traps import read_jsonl

VALID_CHOICES: tuple[str, ...] = ("A", "B", "tie", "review")
DECISIVE_CHOICES: frozenset[str] = frozenset({"A", "B"})

DIRECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "azj_tur": {
        "title": "North Azerbaijani -> Turkish",
        "source_lang": "Azerbaijani",
        "target_lang": "Turkish",
        "judge_dir": "results/p4/overnight_2026-12-13/full/judge",
        "expected_instruction_token": "Turkish",
        "is_dev_pilot": False,
    },
    "tur_azj": {
        "title": "Turkish -> North Azerbaijani",
        "source_lang": "Turkish",
        "target_lang": "Azerbaijani",
        "judge_dir": "results/p4/reverse_tur_azj/judge",
        "expected_instruction_token": "Azerbaijani",
        "is_dev_pilot": False,
    },
    "azj_tur_pilot": {
        "title": "North Azerbaijani -> Turkish (DEVELOPMENT PILOT)",
        "source_lang": "Azerbaijani",
        "target_lang": "Turkish",
        "judge_dir": "results/p4/overnight_2026-12-13/pilot/judge",
        "expected_instruction_token": "Turkish",
        "is_dev_pilot": True,
    },
    "tur_azj_pilot": {
        "title": "Turkish -> North Azerbaijani (DEVELOPMENT PILOT)",
        "source_lang": "Turkish",
        "target_lang": "Azerbaijani",
        "judge_dir": "results/p4/dev_pilots/tur_azj_dev_traps/judge",
        "expected_instruction_token": "Azerbaijani",
        "is_dev_pilot": True,
    },
}

SYNTHETIC_REASON_MARKERS: tuple[str, ...] = (
    "SYNTHETIC MOCK JUDGMENT",
    "SIMULATED software smoke check",
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _swap_choice(choice: str) -> str:
    if choice == "A":
        return "B"
    if choice == "B":
        return "A"
    return choice


def _direction_meta(direction: str) -> dict[str, Any]:
    if direction in DIRECTION_DEFAULTS:
        return dict(DIRECTION_DEFAULTS[direction])
    return {
        "title": direction,
        "source_lang": direction,
        "target_lang": "target",
        "judge_dir": "",
        "expected_instruction_token": "",
        "is_dev_pilot": "pilot" in direction.lower(),
    }


def _check_synthetic_guard(
    answer_paths: dict[int, Path],
    answers_by_round: dict[int, dict[str, dict[str, Any]]],
    *,
    allow_synthetic: bool,
    out_dir: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Verify run_metadata consistency and block synthetic artifacts in real mode."""
    meta_records: dict[int, dict[str, Any]] = {}
    is_synthetic = False

    for r_id, path in answer_paths.items():
        if "mock" in str(path).lower() or "simulated" in path.name.lower():
            is_synthetic = True
        meta_path = path.parent / "run_metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_records[r_id] = meta
            if meta.get("is_mock") or meta.get("output_kind") == "synthetic_mock":
                is_synthetic = True

        for row in answers_by_round[r_id].values():
            reason = str(row.get("reason", ""))
            if any(marker in reason for marker in SYNTHETIC_REASON_MARKERS):
                is_synthetic = True
                break

    # Verify cross-round model/provider/direction/is_mock consistency when metadata exists.
    identity: dict[str, Any] = {}
    if meta_records:
        shared_keys = ("direction", "provider", "model", "prompt_version", "is_mock")
        first_round = next(iter(meta_records))
        first_meta = meta_records[first_round]
        for key in shared_keys:
            values = {m.get(key) for m in meta_records.values()}
            if len(values) > 1:
                raise ValueError(
                    f"inconsistent run_metadata across rounds for {key!r}: {sorted(values, key=str)}"
                )
            identity[key] = first_meta.get(key)

    if is_synthetic and not allow_synthetic:
        raise ValueError(
            "synthetic/mock judge artifacts detected; pass --allow-synthetic only for offline checks"
        )

    if out_dir is not None:
        parts = out_dir.resolve().parts
        p4_tail: tuple[str, ...] = ()
        for idx in range(len(parts) - 1):
            if parts[idx] == "results" and parts[idx + 1] == "p4":
                p4_tail = parts[idx + 2 :]
                break
        if is_synthetic and p4_tail and not any("mock" in s.lower() or "smoke" in s.lower() for s in p4_tail):
            raise ValueError(
                f"refusing to write synthetic analysis into real results/p4 directory: {out_dir}"
            )
        if not is_synthetic and any("mock" in s.lower() or s.lower() == "smoke" for s in p4_tail):
            raise ValueError(
                f"refusing to write real analysis into mock/smoke directory: {out_dir}"
            )

    return is_synthetic, identity


def load_and_validate_packets(judge_dir: Path, direction: str) -> tuple[dict[int, dict[str, dict[str, Any]]], list[str], dict[str, str]]:
    """Load Round 1-3 judge packets, verify blind/reference rules, swap, and R3 alignment."""
    judge_dir = Path(judge_dir)
    packets: dict[int, dict[str, dict[str, Any]]] = {}
    ordered_ids: list[str] = []
    meta = _direction_meta(direction)
    expected_token = meta.get("expected_instruction_token", "")

    for r_id in (1, 2, 3):
        p = judge_dir / f"round{r_id}.jsonl"
        if not p.is_file():
            raise ValueError(f"missing judge packet file: {p}")
        rows = list(read_jsonl(p))
        if not rows:
            raise ValueError(f"empty judge packet file: {p}")
        if r_id == 1:
            ordered_ids = [r["id"] for r in rows]
        indexed = index_rows(rows, f"round{r_id} packets")
        for ident, row in indexed.items():
            if row.get("round") != r_id:
                raise ValueError(f"{p}: {ident} has round={row.get('round')!r}, expected {r_id}")
            for req_field in ("source", "A", "B", "instruction"):
                if not isinstance(row.get(req_field), str) or not row[req_field].strip():
                    raise ValueError(f"{p}: {ident} missing non-empty {req_field!r}")
            if r_id in (1, 2) and "reference" in row:
                raise ValueError(f"{p}: blind round {r_id} packet {ident} contains leaked 'reference'")
            if r_id == 3 and (not isinstance(row.get("reference"), str) or not row["reference"].strip()):
                raise ValueError(f"{p}: round 3 packet {ident} missing non-empty 'reference'")
            if expected_token and expected_token not in row["instruction"]:
                raise ValueError(
                    f"{p}: {ident} instruction does not match direction {direction!r} "
                    f"(expected {expected_token!r} in instruction)"
                )
        packets[r_id] = indexed

    check_coverage(packets[2], packets[1], "round2 packets vs round1")
    check_coverage(packets[3], packets[1], "round3 packets vs round1")

    r3_alignment: dict[str, str] = {}
    for ident in ordered_ids:
        p1, p2, p3 = packets[1][ident], packets[2][ident], packets[3][ident]
        if p1["source"] != p2["source"] or p1["source"] != p3["source"]:
            raise ValueError(f"{ident}: source mismatch across rounds")
        if p1["A"] != p2["B"] or p1["B"] != p2["A"]:
            raise ValueError(f"{ident}: round 2 candidates are not an exact swap of round 1")
        if p3["A"] == p1["A"] and p3["B"] == p1["B"]:
            r3_alignment[ident] = "same"
        elif p3["A"] == p1["B"] and p3["B"] == p1["A"]:
            r3_alignment[ident] = "swapped"
        else:
            raise ValueError(f"{ident}: round 3 candidates match neither round 1 nor swapped round 1 order")

    return packets, ordered_ids, r3_alignment


def load_and_validate_answers(
    answer_paths: dict[int, Path],
    expected_ids: dict[str, Any],
) -> dict[int, dict[str, dict[str, Any]]]:
    """Load Round 1-3 answer JSONLs, checking unique IDs, exact coverage, round, and choices."""
    answers: dict[int, dict[str, dict[str, Any]]] = {}
    for r_id in (1, 2, 3):
        path = Path(answer_paths[r_id])
        if not path.is_file():
            raise ValueError(f"missing round {r_id} answers file: {path}")
        rows = list(read_jsonl(path))
        indexed = index_rows(rows, f"round{r_id} answers")
        check_coverage(indexed, expected_ids, f"round{r_id} answers")
        for ident, row in indexed.items():
            if row.get("round") != r_id or isinstance(row.get("round"), bool):
                raise ValueError(f"{path}: {ident} has invalid round {row.get('round')!r} (expected {r_id})")
            choice = row.get("choice")
            if not isinstance(choice, str) or choice not in VALID_CHOICES:
                raise ValueError(f"{path}: {ident} has invalid choice {choice!r} (allowed: {VALID_CHOICES})")
            reason = row.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{path}: {ident} missing non-empty 'reason'")
        answers[r_id] = indexed
    return answers


def normalize_round_choices(
    raw_r1: str,
    raw_r2: str,
    raw_r3: str,
    *,
    r3_alignment: str,
) -> tuple[str, str, str]:
    """Normalize Round 1, 2, and 3 decisions into Round-1 candidate A/B ordering."""
    n1 = raw_r1
    n2 = _swap_choice(raw_r2)
    n3 = raw_r3 if r3_alignment == "same" else _swap_choice(raw_r3)
    return n1, n2, n3


def classify_transition(c1: str, c2: str) -> str:
    """Classify a pair of normalized decisions between two rounds."""
    if c1 == c2:
        return "agree"
    if c1 in DECISIVE_CHOICES and c2 in DECISIVE_CHOICES:
        return "decisive_ab_reversal"
    if "review" in (c1, c2):
        return "review_transition"
    return "tie_transition"


def _dist_block(values: list[str]) -> dict[str, Any]:
    n = len(values)
    counts = Counter(values)
    return {
        "counts": {c: counts.get(c, 0) for c in VALID_CHOICES},
        "rates": {c: _rate(counts.get(c, 0), n) for c in VALID_CHOICES},
    }


def _pairwise_block(xs: list[str], ys: list[str]) -> dict[str, Any]:
    n = len(xs)
    agree_all = sum(x == y for x, y in zip(xs, ys))
    resolved = [(x, y) for x, y in zip(xs, ys) if "review" not in (x, y)]
    resolved_agree = sum(x == y for x, y in resolved)
    decisive = [(x, y) for x, y in zip(xs, ys) if x in DECISIVE_CHOICES and y in DECISIVE_CHOICES]
    decisive_agree = sum(x == y for x, y in decisive)
    transitions = Counter(classify_transition(x, y) for x, y in zip(xs, ys))
    return {
        "examples": n,
        "all_four_category": {
            "agree": agree_all,
            "rate": _rate(agree_all, n),
        },
        "resolved_excluding_review": {
            "resolved": len(resolved),
            "coverage": _rate(len(resolved), n),
            "agree": resolved_agree,
            "rate": _rate(resolved_agree, len(resolved)),
        },
        "decisive_ab_only": {
            "decisive_items": len(decisive),
            "coverage": _rate(len(decisive), n),
            "agree": decisive_agree,
            "rate": _rate(decisive_agree, len(decisive)),
            "decisive_ab_reversals": transitions["decisive_ab_reversal"],
            "decisive_ab_reversal_rate_of_all": _rate(transitions["decisive_ab_reversal"], n),
            "decisive_ab_reversal_rate_of_decisive": _rate(transitions["decisive_ab_reversal"], len(decisive)),
        },
        "transitions": {
            "agree": transitions["agree"],
            "decisive_ab_reversal": transitions["decisive_ab_reversal"],
            "tie_transition": transitions["tie_transition"],
            "review_transition": transitions["review_transition"],
        },
    }


def analyze_three_rounds(
    *,
    judge_dir: Path,
    answer_paths: dict[int, Path],
    direction: str,
    allow_synthetic: bool = False,
    out_dir: Path | None = None,
    subset_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run full 3-round normalization, consistency, position-bias, and conflict analysis."""
    packets, ordered_ids, r3_alignment = load_and_validate_packets(judge_dir, direction)
    full_population_size = len(ordered_ids)
    is_subset = subset_ids is not None
    if subset_ids is not None:
        if not subset_ids or len(set(subset_ids)) != len(subset_ids):
            raise ValueError("subset_ids must be a non-empty list of unique IDs")
        missing_sub = [i for i in subset_ids if i not in packets[1]]
        if missing_sub:
            raise ValueError(f"subset_ids contains {len(missing_sub)} IDs not in frozen packets, e.g. {missing_sub[:3]}")
        ordered_ids = list(subset_ids)
        packets = {r: {i: packets[r][i] for i in ordered_ids} for r in (1, 2, 3)}
        r3_alignment = {i: r3_alignment[i] for i in ordered_ids}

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
                f"direction mismatch: CLI/requested direction={direction!r}, "
                f"run_metadata direction={meta_dir!r}"
            )

    n = len(ordered_ids)
    raw_lists = {1: [], 2: [], 3: []}
    norm_lists = {1: [], 2: [], 3: []}
    conflicts: list[dict[str, Any]] = []
    conflict_type_counts: Counter[str] = Counter()

    always_first_slot_a = 0
    always_second_slot_b = 0
    r3_changed_after_blind_consensus = 0
    r3_resolved_blind_conflict = 0
    unanimous_non_review = 0
    unanimous_review = 0

    for ident in ordered_ids:
        raw1 = answers[1][ident]["choice"]
        raw2 = answers[2][ident]["choice"]
        raw3 = answers[3][ident]["choice"]
        n1, n2, n3 = normalize_round_choices(raw1, raw2, raw3, r3_alignment=r3_alignment[ident])

        for r_id, rv, nv in ((1, raw1, n1), (2, raw2, n2), (3, raw3, n3)):
            raw_lists[r_id].append(rv)
            norm_lists[r_id].append(nv)

        if raw1 == "A" and raw2 == "A":
            always_first_slot_a += 1
        elif raw1 == "B" and raw2 == "B":
            always_second_slot_b += 1

        if n1 == n2 == n3:
            if n1 == "review":
                unanimous_review += 1
            else:
                unanimous_non_review += 1

        if n1 == n2 and n1 != "review" and n3 != n1:
            r3_changed_after_blind_consensus += 1
        if (n1 != n2 or "review" in (n1, n2)) and n3 in ("A", "B", "tie"):
            r3_resolved_blind_conflict += 1

        t12 = classify_transition(n1, n2)
        t13 = classify_transition(n1, n3)
        t23 = classify_transition(n2, n3)
        has_disagreement = len({n1, n2, n3}) > 1
        has_review = "review" in (n1, n2, n3)

        flags: list[str] = []
        if t12 == "decisive_ab_reversal":
            flags.append("decisive_ab_reversal_r1_r2")
        if t13 == "decisive_ab_reversal" or t23 == "decisive_ab_reversal":
            flags.append("reference_decisive_ab_flip")
        if "tie_transition" in (t12, t13, t23):
            flags.append("tie_transition")
        if "review_transition" in (t12, t13, t23):
            flags.append("review_transition")
        if has_review:
            flags.append("explicit_review_flag")
            if n1 == n2 == n3 == "review":
                flags.append("unanimous_review")

        if has_disagreement or has_review:
            for fl in flags:
                conflict_type_counts[fl] += 1
            p1 = packets[1][ident]
            p3 = packets[3][ident]
            conflicts.append(
                {
                    "id": ident,
                    "direction": direction,
                    "round3_alignment": r3_alignment[ident],
                    "conflict_types": flags,
                    "has_cross_round_disagreement": has_disagreement,
                    "has_explicit_review": has_review,
                    "raw_choices": {"round1": raw1, "round2": raw2, "round3": raw3},
                    "normalized_choices_round1_order": {"round1": n1, "round2": n2, "round3": n3},
                    "reasons": {
                        "round1": answers[1][ident]["reason"],
                        "round2": answers[2][ident]["reason"],
                        "round3": answers[3][ident]["reason"],
                    },
                    "source": p1["source"],
                    "A": p1["A"],
                    "B": p1["B"],
                    "reference": p3["reference"],
                }
            )

    r1_r2 = _pairwise_block(norm_lists[1], norm_lists[2])
    r1_r3 = _pairwise_block(norm_lists[1], norm_lists[3])
    r2_r3 = _pairwise_block(norm_lists[2], norm_lists[3])

    raw_a_r1 = raw_lists[1].count("A")
    raw_b_r1 = raw_lists[1].count("B")
    raw_a_r2 = raw_lists[2].count("A")
    raw_b_r2 = raw_lists[2].count("B")

    align_values = set(r3_alignment.values())
    r3_align_summary = next(iter(align_values)) if len(align_values) == 1 else "mixed"

    is_dev_pilot = bool(_direction_meta(direction).get("is_dev_pilot")) or all(
        ident.startswith("flores200-dev-") for ident in ordered_ids
    )
    split_scope = (
        "development_pilot"
        if is_dev_pilot
        else ("calibration_subset_fallback" if is_subset else "held_out_devtest")
    )

    metrics: dict[str, Any] = {
        "direction": direction,
        "examples": n,
        "full_population_size": full_population_size,
        "is_subset": is_subset,
        "subset_coverage_of_population": _rate(n, full_population_size),
        "is_dev_pilot": is_dev_pilot,
        "split_scope": split_scope,
        "is_synthetic": is_synthetic,
        "output_kind": "synthetic_mock" if is_synthetic else "llm_judge",
        "model_identity": identity,
        "round3_alignment": r3_align_summary,
        "normalization_policy": (
            "Round 1 preserved; Round 2 A<->B swapped back to Round 1 order; "
            "Round 3 aligned per verified packet text; tie and review preserved."
        ),
        "methodological_note": (
            "Order consistency measures sensitivity to A/B slot order only. "
            "High consistency does not prove a judge is unbiased or semantically correct; "
            "independent bilingual human calibration (Cohen's kappa) and conflict review remain required."
        ),
        "decision_distributions_raw": {f"round{r}": _dist_block(raw_lists[r]) for r in (1, 2, 3)},
        "decision_distributions_normalized": {f"round{r}": _dist_block(norm_lists[r]) for r in (1, 2, 3)},
        "r1_vs_r2_order_consistency": r1_r2,
        "position_bias_indicators": {
            "raw_first_slot_A_count_r1": raw_a_r1,
            "raw_second_slot_B_count_r1": raw_b_r1,
            "raw_first_slot_A_count_r2": raw_a_r2,
            "raw_second_slot_B_count_r2": raw_b_r2,
            "raw_first_slot_A_rate_r1": _rate(raw_a_r1, n),
            "raw_second_slot_B_count_diff_r1_minus_r2": raw_b_r1 - raw_b_r2,
            "mean_first_slot_A_rate_blind": _rate(raw_a_r1 + raw_a_r2, 2 * n),
            "mean_second_slot_B_rate_blind": _rate(raw_b_r1 + raw_b_r2, 2 * n),
            "always_first_slot_A_reversals": always_first_slot_a,
            "always_first_slot_A_rate": _rate(always_first_slot_a, n),
            "always_second_slot_B_reversals": always_second_slot_b,
            "always_second_slot_B_rate": _rate(always_second_slot_b, n),
        },
        "reference_induced_changes": {
            "r1_to_r3": r1_r3["transitions"],
            "r2_to_r3": r2_r3["transitions"],
            "r1_to_r3_change_count": n - r1_r3["transitions"]["agree"],
            "r1_to_r3_change_rate": _rate(n - r1_r3["transitions"]["agree"], n),
            "r2_to_r3_change_count": n - r2_r3["transitions"]["agree"],
            "r2_to_r3_change_rate": _rate(n - r2_r3["transitions"]["agree"], n),
            "r3_changes_after_blind_consensus": r3_changed_after_blind_consensus,
            "r3_changes_after_blind_consensus_rate": _rate(r3_changed_after_blind_consensus, n),
            "r3_resolves_blind_conflict_or_review": r3_resolved_blind_conflict,
        },
        "three_round_agreement": {
            "unanimous_all_three": unanimous_non_review + unanimous_review,
            "unanimous_all_three_rate": _rate(unanimous_non_review + unanimous_review, n),
            "unanimous_non_review": unanimous_non_review,
            "unanimous_non_review_rate": _rate(unanimous_non_review, n),
            "unanimous_review": unanimous_review,
            "unanimous_review_rate": _rate(unanimous_review, n),
        },
        "pairwise_agreement": {
            "r1_r2": r1_r2,
            "r1_r3": r1_r3,
            "r2_r3": r2_r3,
        },
        "tie_and_review_rates": {
            "per_round": {
                f"round{r}": {
                    "tie_count": norm_lists[r].count("tie"),
                    "tie_rate": _rate(norm_lists[r].count("tie"), n),
                    "review_count": norm_lists[r].count("review"),
                    "review_rate": _rate(norm_lists[r].count("review"), n),
                }
                for r in (1, 2, 3)
            },
            "any_round_tie_count": sum("tie" in triple for triple in zip(norm_lists[1], norm_lists[2], norm_lists[3])),
            "any_round_review_count": sum("review" in triple for triple in zip(norm_lists[1], norm_lists[2], norm_lists[3])),
            "all_three_review_count": unanimous_review,
        },
        "conflicts": {
            "flagged_count": len(conflicts),
            "flagged_rate": _rate(len(conflicts), n),
            "unflagged_unanimous_non_review_count": unanimous_non_review,
            "by_type": dict(sorted(conflict_type_counts.items())),
        },
        "analyzed_at": _now_utc(),
    }

    conflict_summary = {
        "direction": direction,
        "examples": n,
        "full_population_size": full_population_size,
        "is_subset": is_subset,
        "is_dev_pilot": is_dev_pilot,
        "split_scope": split_scope,
        "is_synthetic": is_synthetic,
        "flagged_for_bilingual_review": len(conflicts),
        "flagged_rate": _rate(len(conflicts), n),
        "cross_round_disagreements": sum(1 for c in conflicts if c["has_cross_round_disagreement"]),
        "explicit_review_items": sum(1 for c in conflicts if c["has_explicit_review"]),
        "unanimous_non_review_items": unanimous_non_review,
        "by_conflict_type": dict(sorted(conflict_type_counts.items())),
        "flagged_ids": [c["id"] for c in conflicts],
        "generated_at": _now_utc(),
    }

    return metrics, conflicts, conflict_summary


def write_conflict_review_workbook(conflicts: list[dict[str, Any]], out_path: Path, direction: str) -> None:
    """Write a blind bilingual conflict-review workbook with NO judge decisions or route keys."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    meta = _direction_meta(direction)
    src_lang = meta["source_lang"]
    tgt_lang = meta["target_lang"]

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill_input = PatternFill("solid", start_color="FFF2CC")

    wb = Workbook()
    info = wb.active
    info.title = "Instructions"
    lines = [
        (f"Independent bilingual conflict review: {meta['title']} ({direction})", bold),
        ("", font),
        ("Reviewer name:", bold),
        ("Date (YYYY-MM-DD):", bold),
        ("", font),
        (f"For each item on the ConflictReview sheet, read the {src_lang} source, Candidate A, Candidate B, and the {tgt_lang} reference.", font),
        ("Candidates A and B are shown in original Round 1 order. No system names, route labels, or judge answers are included.", font),
        ("Prioritize meaning preservation (facts, negation, numbers, entities, roles, omissions) over fluency.", font),
        ("Choose exactly one: A = Candidate A is better, B = Candidate B is better, tie = equivalent, review = still unclear.", font),
        ("Work independently. Do not look at judge answers, conflict tags, route keys, or English pivot text.", font),
        ("Edit only the yellow cells: Reviewer name and Date here, Reviewer Decision and Reviewer Explanation on ConflictReview.", font),
    ]
    for r, (text, f) in enumerate(lines, 1):
        info.cell(row=r, column=1, value=text).font = f
    for r in (3, 4):
        info.cell(row=r, column=2).fill = fill_input
        info.cell(row=r, column=2).font = font
    info.column_dimensions["A"].width = 110
    info.column_dimensions["B"].width = 30

    ws = wb.create_sheet("ConflictReview")
    header = [
        "Sample ID",
        "Direction",
        f"{src_lang} Source",
        "Candidate A (Round 1 order)",
        "Candidate B (Round 1 order)",
        f"{tgt_lang} Reference",
        "Reviewer Decision",
        "Reviewer Explanation",
    ]
    ws.append(header)
    for c in ws[1]:
        c.font = bold
        c.alignment = Alignment(wrap_text=True, vertical="top")

    for row in conflicts:
        ws.append(
            [
                row["id"],
                direction,
                row["source"],
                row["A"],
                row["B"],
                row["reference"],
                None,
                None,
            ]
        )

    if conflicts:
        dv = DataValidation(
            type="list",
            formula1='"' + ",".join(VALID_CHOICES) + '"',
            allow_blank=True,
            showErrorMessage=True,
            errorTitle="Reviewer Decision",
            error="Use A, B, tie or review.",
        )
        ws.add_data_validation(dv)
        dv.add(f"G2:G{len(conflicts) + 1}")
        for row_cells in ws.iter_rows(min_row=2, max_row=len(conflicts) + 1):
            for c in row_cells:
                c.font = font
                c.alignment = Alignment(wrap_text=True, vertical="top")
            row_cells[6].fill = fill_input
            row_cells[7].fill = fill_input

    for col, width in zip("ABCDEFGH", (24, 12, 48, 48, 48, 48, 16, 40)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def import_conflict_review(
    path: Path,
    *,
    expected_ids: list[str] | None = None,
    expected_direction: str | None = None,
    require_explanation: bool = True,
) -> dict[str, Any]:
    """Import and strictly validate a completed human conflict-review workbook (.xlsx or .csv)."""
    path = Path(path)
    reviewer_name = ""
    review_date = ""
    raw_rows: list[tuple[Any, Any, Any, Any]] = []

    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(path, data_only=True)
        if "ConflictReview" not in wb.sheetnames:
            raise ValueError(f"{path}: missing 'ConflictReview' worksheet")
        if "Instructions" in wb.sheetnames:
            info = wb["Instructions"]
            reviewer_name = str(info["B3"].value or "").strip()
            review_date = str(info["B4"].value or "").strip()
        ws = wb["ConflictReview"]
        header = [c.value for c in ws[1]]
        try:
            i_id = header.index("Sample ID")
            i_dir = header.index("Direction")
            i_dec = header.index("Reviewer Decision")
            i_exp = header.index("Reviewer Explanation")
        except ValueError as exc:
            raise ValueError(f"{path}: unexpected ConflictReview header {header}") from exc
        for r in ws.iter_rows(min_row=2, values_only=True):
            if r[i_id] is None and r[i_dec] is None:
                continue
            raw_rows.append((r[i_id], r[i_dir], r[i_dec], r[i_exp]))
    else:
        with path.open("r", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                raw_rows.append(
                    (
                        r.get("Sample ID") or r.get("id"),
                        r.get("Direction") or r.get("direction"),
                        r.get("Reviewer Decision") or r.get("decision") or r.get("choice"),
                        r.get("Reviewer Explanation") or r.get("explanation") or r.get("reason"),
                    )
                )

    decisions: dict[str, dict[str, Any]] = {}
    for idx, (ident, row_dir, dec, exp) in enumerate(raw_rows, 1):
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError(f"{path} row {idx}: missing Sample ID")
        ident = ident.strip()
        if ident in decisions:
            raise ValueError(f"{path}: duplicate Sample ID {ident!r}")
        row_dir_str = str(row_dir or "").strip()
        if expected_direction is not None and row_dir_str != expected_direction:
            raise ValueError(
                f"{path} ({ident}): direction {row_dir_str!r} does not match expected {expected_direction!r}"
            )
        dec_raw = str(dec or "").strip()
        matched_choice = next((c for c in VALID_CHOICES if dec_raw.lower() == c.lower()), None)
        if matched_choice is None:
            raise ValueError(
                f"{path} ({ident}): invalid or blank Reviewer Decision {dec!r}; use {VALID_CHOICES}"
            )
        exp_str = str(exp or "").strip()
        if require_explanation and not exp_str:
            raise ValueError(f"{path} ({ident}): Reviewer Explanation is required")
        decisions[ident] = {
            "id": ident,
            "direction": row_dir_str,
            "decision": matched_choice,
            "explanation": exp_str,
        }

    if expected_ids is not None:
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError("expected_ids contains duplicates")
        expected_map = {i: True for i in expected_ids}
        check_coverage(decisions, expected_map, f"human conflict review {path.name}")

    return {
        "source_file": str(path),
        "reviewer_name": reviewer_name or path.stem,
        "review_date": review_date,
        "count": len(decisions),
        "decision_counts": dict(sorted(Counter(d["decision"] for d in decisions.values()).items())),
        "decisions": [decisions[i] for i in (expected_ids if expected_ids is not None else decisions)],
    }


def render_analysis_markdown(metrics: dict[str, Any], conflict_summary: dict[str, Any]) -> str:
    """Render concise Markdown summary of 3-round consistency and conflicts."""
    banner_parts: list[str] = []
    if metrics["is_synthetic"]:
        banner_parts.append(
            "> **SYNTHETIC / MOCK OUTPUT — SOFTWARE CHECK ONLY.** Do not report as real LLM judge quality."
        )
    if metrics.get("is_dev_pilot"):
        banner_parts.append(
            "> **DEVELOPMENT PILOT RESULT (FLORES `dev` split).** Diagnostic verification only; not a held-out `devtest` evaluation result."
        )
    elif metrics.get("is_subset"):
        banner_parts.append(
            f"> **CALIBRATION SUBSET FALLBACK ({metrics['examples']} / {metrics['full_population_size']} frozen `devtest` items).** "
            "Subset result only — report explicitly alongside coverage and do not conflate with full-population evaluation."
        )
    banner = "\n>\n".join(banner_parts)
    n = metrics["examples"]
    r12 = metrics["r1_vs_r2_order_consistency"]
    pb = metrics["position_bias_indicators"]
    ref = metrics["reference_induced_changes"]
    tri = metrics["three_round_agreement"]

    lines = [
        f"# Three-Round Judge Evaluation Analysis ({metrics['direction']})",
        "",
        banner.rstrip(),
        f"- **Examples:** {n}",
        f"- **Output kind:** `{metrics['output_kind']}`",
        f"- **Round 3 alignment:** `{metrics['round3_alignment']}`",
        f"- **Normalization:** {metrics['normalization_policy']}",
        "",
        "## Normalized Decision Distributions (Round 1 Candidate Order)",
        "",
        "| Round | A | B | tie | review |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in (1, 2, 3):
        c = metrics["decision_distributions_normalized"][f"round{r}"]["counts"]
        lines.append(f"| Round {r} | {c['A']} | {c['B']} | {c['tie']} | {c['review']} |")

    lines += [
        "",
        "## Round 1 vs Round 2 Order Consistency & Position Bias",
        "",
        f"- **All 4 categories agreement:** {r12['all_four_category']['agree']} / {n} ({r12['all_four_category']['rate']})",
        f"- **Resolved (excluding `review`):** {r12['resolved_excluding_review']['agree']} / {r12['resolved_excluding_review']['resolved']} "
        f"(coverage {r12['resolved_excluding_review']['coverage']}, rate {r12['resolved_excluding_review']['rate']})",
        f"- **Decisive A/B only:** {r12['decisive_ab_only']['agree']} / {r12['decisive_ab_only']['decisive_items']} "
        f"(coverage {r12['decisive_ab_only']['coverage']}, rate {r12['decisive_ab_only']['rate']}; "
        f"decisive A/B reversals: {r12['decisive_ab_only']['decisive_ab_reversals']})",
        f"- **Transitions:** tie transitions = {r12['transitions']['tie_transition']}, review transitions = {r12['transitions']['review_transition']}",
        f"- **Position bias indicators:** mean raw first-slot (A) rate = {pb['mean_first_slot_A_rate_blind']}, "
        f"mean raw second-slot (B) rate = {pb['mean_second_slot_B_rate_blind']}; "
        f"always-slot-A reversals = {pb['always_first_slot_A_reversals']}, always-slot-B reversals = {pb['always_second_slot_B_reversals']}",
        "",
        "> **Methodological caveat:** Order consistency alone does not prove a judge is unbiased or semantically correct; "
        "human calibration (Cohen's kappa) and bilingual conflict review are still required.",
        "",
        "## Reference-Induced Changes (Round 3 vs Blind Rounds)",
        "",
        f"- **Round 1 -> Round 3 changes:** {ref['r1_to_r3_change_count']} / {n} ({ref['r1_to_r3_change_rate']}) "
        f"(decisive A/B flips: {ref['r1_to_r3']['decisive_ab_reversal']}, tie transitions: {ref['r1_to_r3']['tie_transition']}, review transitions: {ref['r1_to_r3']['review_transition']})",
        f"- **Round 2 -> Round 3 changes:** {ref['r2_to_r3_change_count']} / {n} ({ref['r2_to_r3_change_rate']}) "
        f"(decisive A/B flips: {ref['r2_to_r3']['decisive_ab_reversal']}, tie transitions: {ref['r2_to_r3']['tie_transition']}, review transitions: {ref['r2_to_r3']['review_transition']})",
        f"- **Round 3 changed after blind consensus (non-review):** {ref['r3_changes_after_blind_consensus']} / {n} ({ref['r3_changes_after_blind_consensus_rate']})",
        f"- **Three-round unanimous agreement:** {tri['unanimous_all_three']} / {n} ({tri['unanimous_all_three_rate']}) "
        f"[non-review: {tri['unanimous_non_review']}, unanimous review: {tri['unanimous_review']}]",
        "",
        "## Conflicts Flagged for Independent Bilingual Review",
        "",
        f"- **Total flagged items:** {conflict_summary['flagged_for_bilingual_review']} / {n} ({conflict_summary['flagged_rate']})",
        f"- **Cross-round disagreements:** {conflict_summary['cross_round_disagreements']}",
        f"- **Items containing explicit `review`:** {conflict_summary['explicit_review_items']}",
        f"- **By conflict type:** `{json.dumps(conflict_summary['by_conflict_type'], sort_keys=True)}`",
        "",
        "Artifacts: `conflicts.jsonl` (analyst-only), `conflict_summary.json`, `conflict_review.xlsx` (blind human review), `consistency_metrics.json`.",
    ]
    return "\n".join(line for line in lines if line is not None) + "\n"


def write_analysis_artifacts(
    out_dir: Path,
    *,
    metrics: dict[str, Any],
    conflicts: list[dict[str, Any]],
    conflict_summary: dict[str, Any],
) -> None:
    """Write all required P4-02 analysis and blind conflict-review artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "conflicts.jsonl").open("w", encoding="utf-8") as stream:
        for row in conflicts:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "conflict_summary.json").write_text(
        json.dumps(conflict_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "consistency_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_conflict_review_workbook(conflicts, out_dir / "conflict_review.xlsx", metrics["direction"])
    (out_dir / "ANALYSIS.md").write_text(
        render_analysis_markdown(metrics, conflict_summary),
        encoding="utf-8",
    )


def _resolve_answer_paths(args: argparse.Namespace) -> dict[int, Path]:
    if args.answers_root is not None:
        root = Path(args.answers_root)
        return {r: root / f"round{r}" / f"round{r}_answers.jsonl" for r in (1, 2, 3)}
    if not (args.round1 and args.round2 and args.round3):
        raise SystemExit("provide --answers-root OR all three of --round1, --round2, --round3")
    return {1: Path(args.round1), 2: Path(args.round2), 3: Path(args.round3)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    an = sub.add_parser("analyze", help="Analyze Round 1-3 judge responses and export conflict artifacts.")
    an.add_argument("--direction", required=True, help="Translation direction (azj_tur, tur_azj, or custom)")
    an.add_argument("--judge-dir", type=Path, help="Frozen judge packets dir (defaults by --direction)")
    an.add_argument("--answers-root", type=Path, help="Runner output root containing round{1,2,3}/round{1,2,3}_answers.jsonl")
    an.add_argument("--round1", type=Path, help="Round 1 answers JSONL")
    an.add_argument("--round2", type=Path, help="Round 2 answers JSONL")
    an.add_argument("--round3", type=Path, help="Round 3 answers JSONL")
    an.add_argument("--out-dir", type=Path, required=True, help="Output directory for analysis artifacts")
    an.add_argument("--subset-ids", type=Path, help="Optional frozen subset IDs JSONL (e.g. calibration_ids.jsonl) for explicit fallback subset analysis")
    an.add_argument("--allow-synthetic", action="store_true", help="Permit synthetic/mock artifacts (isolated dirs only)")

    imp = sub.add_parser("import-review", help="Validate and import a completed human conflict_review.xlsx.")
    imp.add_argument("--workbook", type=Path, required=True, help="Completed conflict_review.xlsx or .csv")
    imp.add_argument("--conflicts", type=Path, help="Optional conflicts.jsonl to verify exact ID coverage")
    imp.add_argument("--direction", help="Expected direction identifier")
    imp.add_argument("--out", type=Path, help="Optional JSON output path for validated human conflict decisions")
    imp.add_argument("--allow-empty-explanation", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "analyze":
        judge_dir = args.judge_dir or Path(_direction_meta(args.direction)["judge_dir"])
        if not str(judge_dir):
            raise SystemExit("--judge-dir is required for custom directions")
        answer_paths = _resolve_answer_paths(args)
        sub_ids = [r["id"] for r in read_jsonl(args.subset_ids)] if args.subset_ids else None
        metrics, conflicts, summary = analyze_three_rounds(
            judge_dir=judge_dir,
            answer_paths=answer_paths,
            direction=args.direction,
            allow_synthetic=args.allow_synthetic,
            out_dir=args.out_dir,
            subset_ids=sub_ids,
        )
        write_analysis_artifacts(
            args.out_dir,
            metrics=metrics,
            conflicts=conflicts,
            conflict_summary=summary,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    expected_ids = [r["id"] for r in read_jsonl(args.conflicts)] if args.conflicts else None
    imported = import_conflict_review(
        args.workbook,
        expected_ids=expected_ids,
        expected_direction=args.direction,
        require_explanation=not args.allow_empty_explanation,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(imported, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in imported.items() if k != "decisions"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
