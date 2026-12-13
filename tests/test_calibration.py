"""Tests for the bilingual calibration sheet and the kappa script (no real decisions)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "data" / "calibration" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sheet, kappa = load("build_review_sheet"), load("kappa")


def test_kappa_values():
    assert kappa.cohen_kappa(list("AABB"), list("AABB")) == 1.0
    assert abs(kappa.cohen_kappa(list("AABB"), list("ABAB"))) < 1e-9
    assert kappa.cohen_kappa([], []) is None


def write_fixture(tmp_path, n=6):
    ids = [f"flores200-devtest-{i:04d}" for i in range(1, n + 1)]
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    (tmp_path / "round1.jsonl").write_text("".join(
        json.dumps({"id": i, "round": 1, "source": f"src {i}", "A": f"a {i}", "B": f"b {i}", "instruction": "x"}) + "\n"
        for i in ids))
    return ids


def test_sheet_is_blind_and_kappa_follows_policy(tmp_path):
    ids = write_fixture(tmp_path)
    rows = sheet.review_rows(tmp_path / "ids.jsonl", tmp_path / "round1.jsonl")
    out = tmp_path / "review.xlsx"
    sheet.write_sheet(rows, out)

    from openpyxl import load_workbook
    wb = load_workbook(out)
    ws = wb["Review"]
    header = [c.value for c in ws[1]]
    assert header == ["#", "id", "Azerbaijani source", "Translation A", "Translation B", "Choice", "Reason"]
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value)
    assert "direct" not in text and "pivot" not in text and "reference" not in text.lower()

    human_choices = ["A", "B", "tie", "A", "review", "b"]          # lower case is accepted
    for r, choice in enumerate(human_choices, 2):
        ws.cell(row=r, column=6, value=choice)
        ws.cell(row=r, column=7, value="reason")
    wb.save(out)
    judge = [{"id": i, "round": 1, "choice": c, "reason": "j"} for i, c in zip(ids, ["A", "B", "tie", "B", "A", "B"])]
    (tmp_path / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judge))

    kappa.main(["--human", str(out), "--judge", str(tmp_path / "judge.jsonl"), "--ids", str(tmp_path / "ids.jsonl"),
                "--round1", str(tmp_path / "round1.jsonl"), "--out", str(tmp_path / "cal")])
    rep = json.loads((tmp_path / "cal" / "kappa.json").read_text())["human_vs_judge"]["review"]
    assert rep["items"] == 6 and rep["resolved"] == 5 and rep["unresolved_review"] == 1
    assert rep["disagreement_ids"] == ["flores200-devtest-0004"]
    dis = [json.loads(l) for l in open(tmp_path / "cal" / "disagreements.jsonl")]
    assert dis[0]["human"] == "A" and dis[0]["judge"] == "B" and dis[0]["source"] == "src flores200-devtest-0004"


def test_reverse_direction_sheet_generation_and_repo_workbook_alignment(tmp_path):
    ids = write_fixture(tmp_path)
    out = tmp_path / "review_tur_azj.xlsx"
    sheet.main(
        [
            "--direction",
            "tur_azj",
            "--ids",
            str(tmp_path / "ids.jsonl"),
            "--round1",
            str(tmp_path / "round1.jsonl"),
            "--out",
            str(out),
        ]
    )
    from openpyxl import load_workbook

    wb = load_workbook(out)
    assert "Turkish -> North Azerbaijani" in wb["Instructions"]["A1"].value
    ws = wb["Review"]
    assert [c.value for c in ws[1]] == ["#", "id", "Turkish source", "Translation A", "Translation B", "Choice", "Reason"]
    assert [r[1] for r in ws.iter_rows(min_row=2, values_only=True)] == ids

    # Verify the generated repository reverse calibration workbook against frozen IDs & reverse round1.
    repo_wb_path = ROOT / "data" / "calibration" / "calibration_review_tur_azj.xlsx"
    cal_ids_path = ROOT / "data" / "flores200" / "calibration_ids.jsonl"
    rev_r1_path = ROOT / "results" / "p4" / "reverse_tur_azj" / "judge" / "round1.jsonl"
    assert repo_wb_path.is_file()

    repo_wb = load_workbook(repo_wb_path)
    assert repo_wb.sheetnames == ["Instructions", "Review"]
    assert "Turkish -> North Azerbaijani" in repo_wb["Instructions"]["A1"].value
    assert repo_wb["Instructions"]["B3"].value is None
    assert repo_wb["Instructions"]["B4"].value is None

    rws = repo_wb["Review"]
    assert [c.value for c in rws[1]] == ["#", "id", "Turkish source", "Translation A", "Translation B", "Choice", "Reason"]
    cal_ids = [json.loads(l)["id"] for l in cal_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    r1_map = {r["id"]: r for r in (json.loads(l) for l in rev_r1_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    rows = list(rws.iter_rows(min_row=2, values_only=True))
    assert len(rows) == 100
    assert [r[1] for r in rows] == cal_ids
    for idx, (num, ident, src, a, b, choice, reason) in enumerate(rows, 1):
        assert num == idx
        assert src == r1_map[ident]["source"]
        assert a == r1_map[ident]["A"]
        assert b == r1_map[ident]["B"]
        assert choice is None and reason is None
    review_text = " ".join(str(v) for r in rws.iter_rows(values_only=True) for v in r if v is not None)
    assert "direct" not in review_text.lower() and "pivot" not in review_text.lower() and "reference" not in review_text.lower()
    dvs = list(rws.data_validations.dataValidation)
    assert len(dvs) == 1 and dvs[0].formula1 == '"A,B,tie,review"' and str(dvs[0].sqref) == "F2:F101"


def test_kappa_hardening_four_category_degenerate_duplicate_direction_and_multi_reviewer(tmp_path):
    # Degenerate zero-variance case (p_e == 1.0) MUST return None, never fabricated 1.0.
    assert kappa.cohen_kappa(["A", "A", "A"], ["A", "A", "A"]) is None
    deg = kappa.cohen_kappa_stats(["A", "A", "A"], ["A", "A", "A"])
    assert deg["cohen_kappa"] is None and deg["kappa_undefined_reason"] == "degenerate_zero_variance_pe_equals_1"

    # Known 4-category calculation:
    # a = [A, B, tie, review, A, B], b = [A, B, tie, A, A, A]
    # n = 6, po = 4/6 = 2/3
    # ca = {A:2, B:2, tie:1, review:1}, cb = {A:4, B:1, tie:1, review:0}
    # pe = (2*4 + 2*1 + 1*1 + 1*0) / 36 = 11/36
    # kappa = (24/36 - 11/36) / (1 - 11/36) = 13/25 = 0.52
    a = ["A", "B", "tie", "review", "A", "B"]
    b = ["A", "B", "tie", "A", "A", "A"]
    assert abs(kappa.cohen_kappa(a, b) - 0.52) < 1e-9

    # Multi-reviewer reverse-direction calibration run writing confusion_matrix.csv, kappa.json, KAPPA.md.
    ids = write_fixture(tmp_path, n=6)
    from openpyxl import load_workbook

    rev_sheets = []
    for reviewer, choices in (("ReviewerOne", a), ("ReviewerTwo", ["A", "B", "tie", "review", "B", "B"])):
        out = tmp_path / f"rev_{reviewer}.xlsx"
        rows = sheet.review_rows(tmp_path / "ids.jsonl", tmp_path / "round1.jsonl")
        sheet.write_sheet(rows, out, direction="tur_azj")
        wb = load_workbook(out)
        wb["Instructions"]["B3"] = reviewer
        wb["Instructions"]["B4"] = "2026-12-13"
        ws = wb["Review"]
        for r_idx, ch in enumerate(choices, 2):
            ws.cell(row=r_idx, column=6, value=ch)
            ws.cell(row=r_idx, column=7, value=f"reason {r_idx}")
        wb.save(out)
        rev_sheets.append(out)

    judge = [{"id": i, "round": 1, "choice": c, "reason": "j"} for i, c in zip(ids, b)]
    jpath = tmp_path / "judge.jsonl"
    jpath.write_text("".join(json.dumps(r) + "\n" for r in judge), encoding="utf-8")

    cal_out = tmp_path / "cal_tur_azj"
    kappa.main(
        [
            "--direction",
            "tur_azj",
            "--human",
            str(rev_sheets[0]),
            str(rev_sheets[1]),
            "--judge",
            str(jpath),
            "--ids",
            str(tmp_path / "ids.jsonl"),
            "--round1",
            str(tmp_path / "round1.jsonl"),
            "--out",
            str(cal_out),
        ]
    )
    rep = json.loads((cal_out / "kappa.json").read_text(encoding="utf-8"))
    assert rep["direction"] == "tur_azj"
    r1 = rep["human_vs_judge"]["ReviewerOne"]
    # Frozen manifest policy: `review` is excluded from the kappa denominator -> primary = resolved 3-category.
    # Resolved items (no `review` on either side): a = [A, B, tie, A, B], b = [A, B, tie, A, A]
    # po = 4/5; pe = (2*3 + 2*1 + 1*1) / 25 = 9/25; kappa = (20/25 - 9/25) / (16/25) = 11/16 = 0.6875
    assert r1["primary_scope"] == "resolved_three_category"
    assert r1["cohen_kappa"] == 0.6875 == r1["resolved_three_category"]["cohen_kappa"]
    assert r1["items"] == 6 and r1["resolved"] == 5 and r1["coverage"] == round(5 / 6, 4)
    assert r1["four_category_supplementary"]["cohen_kappa"] == 0.52
    assert "primary_four_category" not in r1
    assert r1["decisive_ab_only"]["items"] == 4 and r1["decisive_ab_only"]["coverage"] == round(4 / 6, 4)
    assert "ReviewerOne vs ReviewerTwo" in rep["human_vs_human"]
    assert (cal_out / "confusion_matrix.csv").is_file()
    md = (cal_out / "KAPPA.md").read_text(encoding="utf-8")
    assert "Primary Result — Resolved Three-Category" in md and "Four-Category" in md
    assert "Primary Result — Four-Category" not in md

    # Direction mismatch (tur_azj workbook passed with --direction azj_tur) must fail.
    try:
        kappa.main(
            [
                "--direction",
                "azj_tur",
                "--human",
                str(rev_sheets[0]),
                "--judge",
                str(jpath),
                "--ids",
                str(tmp_path / "ids.jsonl"),
                "--round1",
                str(tmp_path / "round1.jsonl"),
                "--out",
                str(tmp_path / "bad_dir"),
            ]
        )
    except SystemExit as exc:
        assert "Azerbaijani source" in str(exc)
    else:
        raise AssertionError("expected SystemExit on direction mismatch")

    # Duplicate IDs in judge answers must fail.
    dup_j = tmp_path / "dup_judge.jsonl"
    dup_j.write_text("".join(json.dumps(r) + "\n" for r in [*judge, judge[0]]), encoding="utf-8")
    try:
        kappa.read_judge(dup_j, ids)
    except SystemExit as exc:
        assert "duplicate judge item id" in str(exc)
    else:
        raise AssertionError("expected SystemExit on duplicate judge ID")

    # AI-labeled reviewer must be rejected.
    ai_sheet = tmp_path / "ai_rev.xlsx"
    wb = load_workbook(rev_sheets[0])
    wb["Instructions"]["B3"] = "GPT AI Judge"
    wb.save(ai_sheet)
    try:
        kappa.read_human(ai_sheet, direction="tur_azj")
    except SystemExit as exc:
        assert "non-human" in str(exc)
    else:
        raise AssertionError("expected SystemExit on AI reviewer name")

    # --allow-human-superset permits evaluating a 3-ID reduced subset against a 6-ID human sheet.
    sub_ids_file = tmp_path / "sub3.jsonl"
    sub_ids_file.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids[:3]), encoding="utf-8")
    sub_judge = tmp_path / "sub_judge.jsonl"
    sub_judge.write_text("".join(json.dumps(r) + "\n" for r in judge[:3]), encoding="utf-8")
    sub_out = tmp_path / "cal_sub3"
    kappa.main(
        [
            "--direction",
            "tur_azj",
            "--human",
            str(rev_sheets[0]),
            "--judge",
            str(sub_judge),
            "--ids",
            str(sub_ids_file),
            "--round1",
            str(tmp_path / "round1.jsonl"),
            "--out",
            str(sub_out),
            "--allow-human-superset",
        ]
    )
    sub_rep = json.loads((sub_out / "kappa.json").read_text(encoding="utf-8"))
    assert sub_rep["is_subset"] is True and sub_rep["items"] == 3
    assert "REDUCED SUBSET CALIBRATION (3 items" in (sub_out / "KAPPA.md").read_text(encoding="utf-8")



