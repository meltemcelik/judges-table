"""Tests for src/translate (Member 2, Project 4) with a fake translator: no model download."""
import json
from types import SimpleNamespace

from src.eval.evaluate_routes import digest
from src.translate import beyond_bleu, cross_group_test, finetune_tagged, nllb, reverse_routes


def fake_translate(text, source, target):
    return f"[{source}>{target}] {text}", {"input_tokens": 3, "output_tokens": 5, "hit_length_cap": False}


def frozen_inputs(tmp_path, n=12):
    rows = [{"id": f"flores200-devtest-{i:04d}", "source": f"Bugün {i} kişi geldi.", "reference": f"Bu gün {i} nəfər gəldi."}
            for i in range(1, n + 1)]
    path = tmp_path / "tur_azj_devtest.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "tur_azj_devtest.jsonl.manifest.jsonl").write_text(json.dumps({"inputs_sha256": digest(path)}) + "\n")
    return path, rows


def test_route_rows_direct_pivot_and_adapter():
    row = {"id": "x", "source": "Merhaba", "reference": "Salam"}
    out = next(nllb.route_rows([row], "tur_Latn", "azj_Latn", fake_translate, "rev", "cpu"))
    assert out["direct"] == "[tur_Latn>azj_Latn] Merhaba"
    assert out["pivot_en"] == "[tur_Latn>eng_Latn] Merhaba"
    assert out["pivot"] == "[eng_Latn>azj_Latn] [tur_Latn>eng_Latn] Merhaba"
    assert out["source_lang"] == "tur_Latn" and out["output_kind"] == "nllb"
    ad = next(nllb.route_rows([row], "tur_Latn", "azj_Latn", fake_translate, "rev", "cpu", adapter="a"))
    assert ad["direct_adapter"].startswith("[tur_Latn>azj_Latn]") and "pivot" not in ad


def test_reverse_run_writes_scores_and_blind_packets(tmp_path, monkeypatch):
    path, rows = frozen_inputs(tmp_path)
    monkeypatch.setattr(reverse_routes, "load", lambda *a, **k: (None, None))
    monkeypatch.setattr(reverse_routes, "make_translate", lambda *a, **k: fake_translate)
    run = tmp_path / "run"
    reverse_routes.main(["--inputs", str(path), "--run-dir", str(run), "--device", "cpu"])
    out = [json.loads(l) for l in open(run / "translations.jsonl", encoding="utf-8")]
    assert [r["id"] for r in out] == [r["id"] for r in rows]
    assert {json.loads(l)["route"] for l in open(run / "metrics.jsonl")} == {"direct", "pivot"}
    r1 = [json.loads(l) for l in open(run / "judge" / "round1.jsonl", encoding="utf-8")]
    assert "Azerbaijani fluency" in r1[0]["instruction"] and "reference" not in r1[0]
    assert "direct" not in json.dumps(r1) and (run / "judge" / "PRIVATE_route_key.jsonl").exists()
    # resume: a second call translates nothing new and keeps the file
    before = (run / "translations.jsonl").read_bytes()
    reverse_routes.main(["--inputs", str(path), "--run-dir", str(run), "--device", "cpu"])
    assert (run / "translations.jsonl").read_bytes() == before


def test_numbers_and_lost_number():
    assert beyond_bleu.numbers("2013'te 1.250 kişi, saat 20:30") == beyond_bleu.numbers("2013 1 250 20.30")
    assert beyond_bleu.word_numbers("elli üç yaşında, fifty-three, dört milyon") == ["53", "53", "4"]
    assert not beyond_bleu.lost_number("4 milyondan çox", "dört milyondan fazla")
    assert beyond_bleu.lost_number("2013-cü ildə", "sonra satışlar arttı")
    assert not beyond_bleu.lost_number("bir on gün", "")          # spelled source words are not counted


def test_beyond_bleu_analysis(tmp_path):
    rows = [{"id": f"flores200-devtest-{i:04d}", "source": f"Bu gün {i} nəfər gəldi.", "reference": f"Bugün {i} kişi geldi.",
             "direct": f"Bugün {i} kişi geldi.", "pivot": "Bugün kişiler geldi.", "pivot_en": "People came today."}
            for i in range(1, 31)]
    english = {r["id"]: f"Today {i} people came." for i, r in enumerate(rows, 1)}
    ms = beyond_bleu.metrics()
    table, sentences, loc = beyond_bleu.analyse("azj_tur", rows, english, {rows[0]["id"]}, ms, use_comet=False)
    test_direct = next(t for t in table if t["subset"] == "test" and t["route"] == "direct")
    test_pivot = next(t for t in table if t["subset"] == "test" and t["route"] == "pivot")
    assert test_direct["BLEU"] == 100.0 and test_pivot["lost_number_%"] == 100.0
    assert any("paired bootstrap" in t["route"] for t in table)
    assert loc["pivot_loses_by_5_chrF++"] == 30 and sentences[0]["in_calibration"] is True


def test_cross_group_report(tmp_path):
    rows = [{"id": "x1", "source": "Saat 5'te 12 kişi geldi.", "reference": "Saat 5-də 12 nəfər gəldi.",
             "direct": "Saat 5-də 12 nəfər gəldi.", "pivot": "12 nəfər gəldi.", "pivot_en": "12 people came."}]
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    cross_group_test.main(["--translations", str(p), "--name", "demo", "--out-root", str(tmp_path / "cg")])
    rep = json.loads((tmp_path / "cg" / "demo" / "report.json").read_text())
    assert rep["routes"]["direct"]["number_errors"] == 0 and rep["routes"]["pivot"]["number_errors"] == 1
    assert rep["pivot_number_errors_from_english_step"] == 1


def test_adapter_training_data_excludes_flores(tmp_path):
    flores = [{"tur_Latn": "Bu bir FLORES cümlesi.", "azj_Latn": "Bu bir FLORES cümləsidir."}]
    tr = ["Bu bir FLORES cümlesi.", "Kedi masanın üstünde uyuyor.", "Kedi masanın üstünde uyuyor.", "Kısa."]
    az = ["Burada başqa bir şey var.", "Pişik masanın üstündə yatır.", "Pişik masanın üstündə yatır.", "Qısa."]
    (tmp_path / "t.tr").write_text("\n".join(tr), encoding="utf-8")
    (tmp_path / "t.az").write_text("\n".join(az), encoding="utf-8")
    args = SimpleNamespace(train_tr=str(tmp_path / "t.tr"), train_az=str(tmp_path / "t.az"),
                           cache_dir=str(tmp_path), seed=13, max_pairs=100)
    pairs, stats, _ = finetune_tagged.load_pairs(args, flores)
    assert pairs == [("Kedi masanın üstünde uyuyor.", "Pişik masanın üstündə yatır.")]
    assert stats == {"raw": 4, "flores_overlap": 1, "length": 1, "duplicate": 1, "used": 1}
