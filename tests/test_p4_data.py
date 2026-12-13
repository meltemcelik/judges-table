"""Tests for data/flores200/build_p4_data.py on a fake FLORES archive with the real line counts."""
import json

from data.flores200 import build_p4_data as bp
from data.flores200 import traps
from src.eval.evaluate_routes import digest, freeze, save

AZ = ["Əli gəlmir.", "Burada 3 kitab var.", "Bu vacib deyil.", "Şimal bölgəsi soyuqdur, amma cənub bölgəsi çox istidir."]
TR = ["Ali gelmiyor.", "Burada 3 kitap var.", "Bu önemli değil.", "Kuzey bölgesi soğuk, ama güney bölgesi çok sıcak."]
EN = ["Ali is not coming.", "There are 3 books here.", "This is not important.", "The north is cold, but the south is very hot."]


def fake_archive(tmp_path):
    root = tmp_path / "flores200_dataset"
    for split, n in (("dev", 997), ("devtest", 1012)):
        (root / split).mkdir(parents=True)
        for lang, base in (("azj_Latn", AZ), ("tur_Latn", TR), ("eng_Latn", EN)):
            lines = [base[i % 4][:-1] + f" {i}." for i in range(n)]
            (root / split / f"{lang}.{split}").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    s, r = root / "devtest" / "azj_Latn.devtest", root / "devtest" / "tur_Latn.devtest"
    save(out / "azj_tur_devtest.jsonl", freeze(s, r, "devtest"))
    save(str(out / "azj_tur_devtest.jsonl") + ".manifest.jsonl",
         [{"source_sha256": digest(s), "reference_sha256": digest(r)}])
    return root, out


def test_builds_mirror_test_dev_traps_and_check_sheet(tmp_path):
    root, out = fake_archive(tmp_path)
    bp.main(["--flores-dir", str(root), "--out", str(out)])
    fwd = bp.read_jsonl(out / "azj_tur_devtest.jsonl")
    rev = bp.read_jsonl(out / "tur_azj_devtest.jsonl")
    assert [r["id"] for r in rev] == [r["id"] for r in fwd]
    assert rev[0]["source"] == fwd[0]["reference"] and rev[0]["reference"] == fwd[0]["source"]
    assert len(bp.read_jsonl(out / "azj_tur_dev.jsonl")) == 997
    eng = bp.read_jsonl(out / "eng_devtest.jsonl")
    assert eng[0] == {"id": "flores200-devtest-0001", "english": EN[0][:-1] + " 0."}
    for d in ("azj_tur", "tur_azj"):
        tr = bp.read_jsonl(out / f"traps_{d}.jsonl")
        assert tr and all(t["item_id"].startswith("flores200-dev-") and t["bad"] != t["good"] for t in tr)
        assert len([t for t in tr if t["type"] == "negation"]) <= bp.TRAPS_PER_TYPE
    from openpyxl import load_workbook
    assert set(load_workbook(out / "traps_check.xlsx").sheetnames) == {"Instructions", "azj_tur", "tur_azj"}
    stats = json.loads((out / "p4_data_stats.json").read_text())
    assert "tur_azj_devtest.jsonl" in stats["files"]
    # rerun keeps existing files
    bp.main(["--flores-dir", str(root), "--out", str(out)])


def test_refuses_another_archive(tmp_path):
    root, out = fake_archive(tmp_path)
    (root / "devtest" / "tur_Latn.devtest").write_text("changed\n", encoding="utf-8")
    try:
        bp.main(["--flores-dir", str(root), "--out", str(out)])
    except SystemExit as e:
        assert "differs" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_trap_rules():
    import random
    r = random.Random(0)
    assert traps.trap_negation("Ali gelmiyor.", "tur_Latn", r) == "Ali geliyor."
    assert traps.trap_negation("O artık gitmiyor.", "tur_Latn", r) == "O artık gidiyor."
    assert traps.trap_negation("Burada su yok.", "tur_Latn", r) == "Burada su var."
    assert traps.trap_negation("Bu vacib deyil.", "azj_Latn", r) == "Bu vacib."
    assert traps.trap_negation("Burada su yoxdur.", "azj_Latn", r) == "Burada su vardır."
    assert traps.trap_antonym("O, şəhərin şimal hissəsində yaşayır.", "azj_Latn", r) == "O, şəhərin cənub hissəsində yaşayır."
    assert traps.trap_number("Burada 3 kitab var.", "azj_Latn", r) != "Burada 3 kitab var."
    assert traps.trap_omission("Bakan açıklama yaptı, ancak ayrıntı vermedi.", "tur_Latn", r) is None


def test_trap_rules_avoid_known_grammar_breaks():
    import random
    r = random.Random(0)
    assert traps.trap_number("bir oyuncunun COVID-19 testi", "tur_Latn", r) is None
    assert traps.trap_number("ışığın yüzde 90'ını yansıtır.", "tur_Latn", r) == "ışığın yüzde 190'ını yansıtır."
    assert traps.trap_negation("her şeyi yok edebilirler.", "tur_Latn", r) is None
    assert traps.trap_negation("Mənzildə heç kəs yox idi.", "azj_Latn", r) is None
    assert traps.trap_negation("Sadece http'yi değil bütün trafiği yönlendirir.", "tur_Latn", r) is None
    assert traps.trap_omission("Çoğu aile hostellerde konaklar, fakat bazı hosteller özel odalara sahiptir.",
                               "tur_Latn", r) == "Çoğu aile hostellerde konaklar."
    assert traps.trap_omission("İki kenarı vardır. İki kenar, eğik olduğunda bile iyi tutar.", "tur_Latn", r) is None


def test_trap_rules_second_round():
    import random
    r = random.Random(0)
    assert "100 10 " not in (traps.trap_number("təxminən 100 000 taino öldürdülər.", "azj_Latn", r) or "")
    assert traps.trap_negation("təkcə vandalizmə görə yox, icazəsiz girişə görə", "azj_Latn", r) is None
    assert traps.trap_omission("La Leona, San Pedrillo, ve Los Patos kamp imkanı sunar.", "tur_Latn", r) is None
