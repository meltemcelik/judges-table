"""Unit tests for 3-round judge analysis, conflict review, route decoding, and provider config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.deciders import (
    GenerationSettings,
    InputValidationError,
    ProviderConfig,
    RawProviderResult,
    RunConfig,
    UsageMetadata,
    run_round,
)
from src.eval.analyze_judge_rounds import (
    analyze_three_rounds,
    import_conflict_review,
    main as analyze_main,
    normalize_round_choices,
    write_analysis_artifacts,
)
from src.eval.decode_routes import (
    decode_three_round_preferences,
    main as decode_main,
)
from src.eval.evaluate_routes import blind


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _make_synthetic_experiment(tmp_path: Path, n: int = 7, direction: str = "azj_tur", swap_r3: bool = False):
    inputs = [
        {"id": f"flores200-dev-{i:04d}", "source": f"Source {i}.", "reference": f"Reference {i}."}
        for i in range(1, n + 1)
    ]
    outputs = [
        {
            **r,
            "direct": f"Candidate alpha {r['id']}",
            "pivot_en": f"English intermediate {r['id']}",
            "pivot": f"Candidate beta {r['id']}",
            "output_kind": "synthetic_fixture",
        }
        for r in inputs
    ]
    packets, keys = blind(inputs, outputs)
    if direction == "tur_azj":
        for rows in packets.values():
            for row in rows:
                row["instruction"] = row["instruction"].replace("Turkish fluency", "Azerbaijani fluency")
    if swap_r3:
        for row in packets[3]:
            row["A"], row["B"] = row["B"], row["A"]
        for k in keys:
            if k["round"] == 3:
                k["A"], k["B"] = k["B"], k["A"]

    judge_dir = tmp_path / "judge"
    for r_id in (1, 2, 3):
        _write_jsonl(judge_dir / f"round{r_id}.jsonl", packets[r_id])
    key_path = _write_jsonl(tmp_path / "synthetic_route_key.jsonl", keys)
    trans_path = _write_jsonl(tmp_path / "translations.jsonl", outputs)
    return inputs, packets, keys, judge_dir, key_path, trans_path


def _write_answers(ans_root: Path, ids: list[str], triples: list[tuple[str, str, str]], *, reason_prefix: str = "Judge rationale") -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for r_id in (1, 2, 3):
        rows = [
            {"id": ident, "round": r_id, "choice": triple[r_id - 1], "reason": f"{reason_prefix} r{r_id} {ident}"}
            for ident, triple in zip(ids, triples)
        ]
        paths[r_id] = _write_jsonl(ans_root / f"round{r_id}" / f"round{r_id}_answers.jsonl", rows)
    return paths


def test_normalization_and_full_conflict_taxonomy(tmp_path):
    assert normalize_round_choices("A", "B", "A", r3_alignment="same") == ("A", "A", "A")
    assert normalize_round_choices("A", "B", "B", r3_alignment="swapped") == ("A", "A", "A")
    assert normalize_round_choices("tie", "review", "tie", r3_alignment="same") == ("tie", "review", "tie")

    inputs, _, _, judge_dir, _, _ = _make_synthetic_experiment(tmp_path, n=7, direction="azj_tur")
    ids = [r["id"] for r in inputs]
    # Raw (r1, r2, r3) choices where r2 is swapped and r3 matches r1:
    # 1: consistent A across all 3 -> raw (A, B, A) -> norm (A, A, A) -> UNFLAGGED
    # 2: consistent tie across all 3 -> raw (tie, tie, tie) -> norm (tie, tie, tie) -> UNFLAGGED
    # 3: always first slot A (position bias reversal) -> raw (A, A, A) -> norm (A, B, A) -> FLAGGED
    # 4: always second slot B (position bias reversal) -> raw (B, B, B) -> norm (B, A, B) -> FLAGGED
    # 5: blind consensus flipped by reference -> raw (A, B, B) -> norm (A, A, B) -> FLAGGED
    # 6: tie transition -> raw (A, tie, A) -> norm (A, tie, A) -> FLAGGED
    # 7: unanimous review -> raw (review, review, review) -> norm (review, review, review) -> FLAGGED!
    triples = [
        ("A", "B", "A"),
        ("tie", "tie", "tie"),
        ("A", "A", "A"),
        ("B", "B", "B"),
        ("A", "B", "B"),
        ("A", "tie", "A"),
        ("review", "review", "review"),
    ]
    ans_paths = _write_answers(tmp_path / "answers", ids, triples)
    out_dir = tmp_path / "analysis"

    metrics, conflicts, summary = analyze_three_rounds(
        judge_dir=judge_dir,
        answer_paths=ans_paths,
        direction="azj_tur",
        allow_synthetic=False,
        out_dir=out_dir,
    )
    assert metrics["examples"] == 7
    assert metrics["round3_alignment"] == "same"
    # R1 vs R2 normalized: agree on items 1, 2, 5, 7 -> 4/7
    assert metrics["r1_vs_r2_order_consistency"]["all_four_category"]["agree"] == 4
    # Resolved (excl review item 7): 6 items, agree on 1, 2, 5 -> 3/6
    assert metrics["r1_vs_r2_order_consistency"]["resolved_excluding_review"]["resolved"] == 6
    assert metrics["r1_vs_r2_order_consistency"]["resolved_excluding_review"]["agree"] == 3
    # Decisive A/B only (items 1, 3, 4, 5): agree on 1, 5 -> 2/4; decisive reversals = 2 (items 3, 4)
    assert metrics["r1_vs_r2_order_consistency"]["decisive_ab_only"]["decisive_items"] == 4
    assert metrics["r1_vs_r2_order_consistency"]["decisive_ab_only"]["decisive_ab_reversals"] == 2
    assert metrics["r1_vs_r2_order_consistency"]["transitions"]["tie_transition"] == 1
    assert metrics["position_bias_indicators"]["always_first_slot_A_reversals"] == 1
    assert metrics["position_bias_indicators"]["always_second_slot_B_reversals"] == 1
    assert metrics["reference_induced_changes"]["r3_changes_after_blind_consensus"] == 1
    assert metrics["three_round_agreement"]["unanimous_non_review"] == 2
    assert metrics["three_round_agreement"]["unanimous_review"] == 1

    # Flagged items: 3, 4, 5, 6, 7 (5 items); unanimous non-review items 1, 2 unflagged.
    assert summary["flagged_ids"] == ids[2:]
    by_id = {c["id"]: c for c in conflicts}
    assert "decisive_ab_reversal_r1_r2" in by_id[ids[2]]["conflict_types"]
    assert "reference_decisive_ab_flip" in by_id[ids[4]]["conflict_types"]
    assert "tie_transition" in by_id[ids[5]]["conflict_types"]
    assert "unanimous_review" in by_id[ids[6]]["conflict_types"]

    write_analysis_artifacts(out_dir, metrics=metrics, conflicts=conflicts, conflict_summary=summary)
    for fname in ("conflicts.jsonl", "conflict_summary.json", "conflict_review.xlsx", "consistency_metrics.json", "ANALYSIS.md"):
        assert (out_dir / fname).is_file()

    # Verify blind conflict_review.xlsx contains NO judge choices, conflict tags, or route keys.
    from openpyxl import load_workbook

    wb = load_workbook(out_dir / "conflict_review.xlsx")
    assert wb.sheetnames == ["Instructions", "ConflictReview"]
    ws = wb["ConflictReview"]
    assert [c.value for c in ws[1]] == [
        "Sample ID",
        "Direction",
        "Azerbaijani Source",
        "Candidate A (Round 1 order)",
        "Candidate B (Round 1 order)",
        "Turkish Reference",
        "Reviewer Decision",
        "Reviewer Explanation",
    ]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    assert len(rows) == 5
    assert [r[0] for r in rows] == ids[2:]
    assert all(r[6] is None and r[7] is None for r in rows)
    sheet_text = " ".join(str(v) for r in ws.iter_rows(min_row=2, values_only=True) for v in r if v is not None)
    for forbidden in ("Judge rationale", "decisive_ab_reversal", "direct", "pivot", "PRIVATE_route_key", "English intermediate"):
        assert forbidden.lower() not in sheet_text.lower()
    dvs = list(ws.data_validations.dataValidation)
    assert len(dvs) == 1 and dvs[0].formula1 == '"A,B,tie,review"'

    # Fill out the conflict workbook and test human annotation import.
    wb["Instructions"]["B3"] = "Asya"
    wb["Instructions"]["B4"] = "2026-12-13"
    human_decisions = ["A", "B", "tie", "A", "review"]
    for row_idx, dec in enumerate(human_decisions, 2):
        ws.cell(row=row_idx, column=7, value=dec)
        ws.cell(row=row_idx, column=8, value=f"Human explanation {row_idx}")
    filled = tmp_path / "conflict_review_filled.xlsx"
    wb.save(filled)

    imported = import_conflict_review(filled, expected_ids=summary["flagged_ids"], expected_direction="azj_tur")
    assert imported["reviewer_name"] == "Asya"
    assert imported["review_date"] == "2026-12-13"
    assert imported["count"] == 5
    assert [d["decision"] for d in imported["decisions"]] == human_decisions

    # Wrong direction on import fails loudly.
    with pytest.raises(ValueError, match="direction"):
        import_conflict_review(filled, expected_ids=summary["flagged_ids"], expected_direction="tur_azj")


def test_swapped_round3_alignment_and_reverse_direction(tmp_path):
    inputs, _, _, judge_dir, _, _ = _make_synthetic_experiment(tmp_path, n=2, direction="tur_azj", swap_r3=True)
    ids = [r["id"] for r in inputs]
    # When r2 AND r3 are swapped relative to r1: raw (A, B, B) -> norm (A, A, A) = unanimous!
    ans_paths = _write_answers(tmp_path / "ans", ids, [("A", "B", "B"), ("B", "A", "A")])
    metrics, conflicts, _ = analyze_three_rounds(
        judge_dir=judge_dir,
        answer_paths=ans_paths,
        direction="tur_azj",
    )
    assert metrics["round3_alignment"] == "swapped"
    assert metrics["three_round_agreement"]["unanimous_non_review"] == 2
    assert conflicts == []


def test_validation_rejects_missing_duplicate_invalid_direction_and_synthetic_leak(tmp_path):
    inputs, _, _, judge_dir, _, _ = _make_synthetic_experiment(tmp_path, n=3, direction="azj_tur")
    ids = [r["id"] for r in inputs]
    ans_paths = _write_answers(tmp_path / "ans", ids, [("A", "B", "A")] * 3)

    # Direction collision: azj_tur packets passed with --direction tur_azj.
    with pytest.raises(ValueError, match="does not match direction"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths=ans_paths, direction="tur_azj")

    # Missing ID in round 2 answers.
    short_r2 = _write_jsonl(
        tmp_path / "short_r2.jsonl",
        [{"id": ids[0], "round": 2, "choice": "B", "reason": "ok"}],
    )
    with pytest.raises(ValueError, match="missing IDs"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths={1: ans_paths[1], 2: short_r2, 3: ans_paths[3]}, direction="azj_tur")

    # Duplicate ID in round 1 answers.
    dup_r1 = _write_jsonl(
        tmp_path / "dup_r1.jsonl",
        [{"id": ids[0], "round": 1, "choice": "A", "reason": "ok"}] * 2,
    )
    with pytest.raises(ValueError, match="duplicate ID"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths={1: dup_r1, 2: ans_paths[2], 3: ans_paths[3]}, direction="azj_tur")

    # Invalid decision & wrong round rejected.
    bad_choice = _write_jsonl(
        tmp_path / "bad_choice.jsonl",
        [{"id": i, "round": 1, "choice": "direct", "reason": "bad"} for i in ids],
    )
    with pytest.raises(ValueError, match="invalid choice"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths={1: bad_choice, 2: ans_paths[2], 3: ans_paths[3]}, direction="azj_tur")

    bad_round = _write_jsonl(
        tmp_path / "bad_round.jsonl",
        [{"id": i, "round": 2, "choice": "A", "reason": "wrong round"} for i in ids],
    )
    with pytest.raises(ValueError, match="invalid round"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths={1: bad_round, 2: ans_paths[2], 3: ans_paths[3]}, direction="azj_tur")

    # Synthetic artifacts rejected in real mode, and blocked from real results/p4 dir even with --allow-synthetic.
    mock_paths = _write_answers(tmp_path / "mock_ans", ids, [("A", "B", "A")] * 3, reason_prefix="SYNTHETIC MOCK JUDGMENT")
    with pytest.raises(ValueError, match="synthetic/mock"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths=mock_paths, direction="azj_tur", allow_synthetic=False)
    with pytest.raises(ValueError, match="real results/p4 directory"):
        analyze_three_rounds(
            judge_dir=judge_dir,
            answer_paths=mock_paths,
            direction="azj_tur",
            allow_synthetic=True,
            out_dir=tmp_path / "results" / "p4" / "judge_analysis" / "azj_tur",
        )


def test_analyst_only_route_decoding_with_synthetic_key(tmp_path):
    inputs, _, keys, judge_dir, key_path, trans_path = _make_synthetic_experiment(tmp_path, n=3, direction="azj_tur")
    ids = [r["id"] for r in inputs]
    # Construct answers that pick whichever letter maps to "direct" in every round for item 0,
    # "pivot" in every round for item 1, and "tie" in every round for item 2.
    key_lookup = {(k["id"], k["round"]): k for k in keys}
    triples = []
    for r_idx, ident in enumerate(ids):
        t = []
        for r_id in (1, 2, 3):
            k = key_lookup[(ident, r_id)]
            if r_idx == 0:
                t.append("A" if k["A"] == "direct" else "B")
            elif r_idx == 1:
                t.append("A" if k["A"] == "pivot" else "B")
            else:
                t.append("tie")
        triples.append(tuple(t))

    ans_paths = _write_answers(tmp_path / "ans", ids, triples)
    out_dir = tmp_path / "decoded"
    rc = decode_main(
        [
            "--direction",
            "azj_tur",
            "--key",
            str(key_path),
            "--judge-dir",
            str(judge_dir),
            "--answers-root",
            str(tmp_path / "ans"),
            "--translations",
            str(trans_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    pref = json.loads((out_dir / "route_preferences.json").read_text(encoding="utf-8"))
    assert pref["verified_against_translations"] is True
    assert pref["three_round_unanimous"] == {"direct": 1, "pivot": 1, "tie": 1, "review": 0, "total_unanimous": 3}
    assert pref["per_round"]["round1"]["counts"] == {"direct": 1, "pivot": 1, "tie": 1, "review": 0}

    # Tampered key (swapped A/B against frozen translations) must raise.
    bad_keys = [dict(k, A=k["B"], B=k["A"]) for k in keys]
    bad_key_path = _write_jsonl(tmp_path / "bad_key.jsonl", bad_keys)
    with pytest.raises(ValueError, match="does not match frozen candidate text"):
        decode_three_round_preferences(
            key_path=bad_key_path,
            judge_dir=judge_dir,
            answer_paths=ans_paths,
            direction="azj_tur",
            translations_path=trans_path,
        )

    # Invalid mapping permutation (direct/direct) must raise.
    dup_route_keys = [dict(k, A="direct", B="direct") for k in keys]
    dup_key_path = _write_jsonl(tmp_path / "dup_route_key.jsonl", dup_route_keys)
    with pytest.raises(ValueError, match="permutation of"):
        decode_three_round_preferences(
            key_path=dup_key_path,
            judge_dir=judge_dir,
            answer_paths=ans_paths,
            direction="azj_tur",
        )


def test_provider_config_and_usage_metadata_rollup(tmp_path):
    cfg = ProviderConfig(
        provider="example_llm",
        model="example-model-2026-01",
        api_base_url="https://api.example.invalid/v1",
        api_key_env="EXAMPLE_API_KEY",
        timeout_seconds=45.0,
        settings=GenerationSettings(temperature=0.0, max_tokens=256),
        request_limit=100,
        max_retries=2,
        retry_budget=20,
    )
    safe = cfg.to_safe_dict()
    assert safe["api_key_env"] == "EXAMPLE_API_KEY" and safe["timeout_seconds"] == 45.0

    # Raw secret-like string in api_key_env must be rejected.
    with pytest.raises(InputValidationError, match="uppercase env var"):
        ProviderConfig(provider="p", model="m", api_key_env="sk-live-secret-12345")

    # Verify runner rolls up UsageMetadata into run_summary.json.
    from src.deciders.base import JudgeProvider

    class MeteredProvider(JudgeProvider):
        provider_name = "metered"
        model_name = "m1"
        is_mock = True

        def judge(self, payload, settings):
            return RawProviderResult(
                parsed={"id": payload.id, "round": payload.round, "choice": "A", "reason": "SYNTHETIC metered check"},
                usage=UsageMetadata(input_tokens=100, output_tokens=25, total_tokens=125, estimated_cost_usd=0.0015, latency_ms=120.0),
            )

    pkt = _write_jsonl(
        tmp_path / "r1.jsonl",
        [
            {"id": "x-1", "round": 1, "source": "s1", "A": "a1", "B": "b1", "instruction": "Compare"},
            {"id": "x-2", "round": 1, "source": "s2", "A": "a2", "B": "b2", "instruction": "Compare"},
        ],
    )
    summary = run_round(
        input_path=pkt,
        provider=MeteredProvider(),
        config=RunConfig(direction="azj_tur", retry_backoff_seconds=0.0),
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
    )
    assert summary["usage_totals"] == {
        "calls_with_usage": 2,
        "input_tokens": 200,
        "output_tokens": 50,
        "total_tokens": 250,
        "estimated_cost_usd": 0.003,
    }


def test_analyze_cli_on_isolated_mock_pilot_artifacts(tmp_path):
    pilot_judge = Path("results/p4/overnight_2026-12-13/pilot/judge")
    mock_answers = Path("results/p4/mock_judge/azj_tur_pilot/mock__deterministic-mock-v1")
    out_dir = tmp_path / "mock_analysis"
    rc = analyze_main(
        [
            "analyze",
            "--direction",
            "azj_tur",
            "--judge-dir",
            str(pilot_judge),
            "--answers-root",
            str(mock_answers),
            "--out-dir",
            str(out_dir),
            "--allow-synthetic",
        ]
    )
    assert rc == 0
    metrics = json.loads((out_dir / "consistency_metrics.json").read_text(encoding="utf-8"))
    assert metrics["is_synthetic"] is True and metrics["examples"] == 3
    assert "SYNTHETIC / MOCK OUTPUT" in (out_dir / "ANALYSIS.md").read_text(encoding="utf-8")


def test_calibration_subset_fallback_analysis_distinguishes_subset_from_full(tmp_path):
    inputs, _, _, judge_dir, _, _ = _make_synthetic_experiment(tmp_path, n=5, direction="azj_tur")
    # Convert IDs to devtest-style to test held-out subset vs full labeling cleanly.
    for r_id in (1, 2, 3):
        p = judge_dir / f"round{r_id}.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["id"] = row["id"].replace("flores200-dev-", "flores200-devtest-")
        _write_jsonl(p, rows)

    subset_ids = ["flores200-devtest-0002", "flores200-devtest-0004"]
    sub_file = _write_jsonl(tmp_path / "subset_ids.jsonl", [{"id": i} for i in subset_ids])
    ans_paths = _write_answers(tmp_path / "sub_ans", subset_ids, [("A", "B", "A"), ("B", "A", "B")])

    # Without --subset-ids, partial answers MUST fail full-population coverage check.
    with pytest.raises(ValueError, match="missing IDs"):
        analyze_three_rounds(judge_dir=judge_dir, answer_paths=ans_paths, direction="azj_tur")

    # With --subset-ids, analysis succeeds and explicitly marks calibration_subset_fallback.
    out_dir = tmp_path / "sub_analysis"
    rc = analyze_main(
        [
            "analyze",
            "--direction",
            "azj_tur",
            "--judge-dir",
            str(judge_dir),
            "--answers-root",
            str(tmp_path / "sub_ans"),
            "--subset-ids",
            str(sub_file),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    metrics = json.loads((out_dir / "consistency_metrics.json").read_text(encoding="utf-8"))
    assert metrics["is_subset"] is True
    assert metrics["examples"] == 2 and metrics["full_population_size"] == 5
    assert metrics["split_scope"] == "calibration_subset_fallback"
    assert "CALIBRATION SUBSET FALLBACK (2 / 5" in (out_dir / "ANALYSIS.md").read_text(encoding="utf-8")

