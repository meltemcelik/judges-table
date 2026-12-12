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
