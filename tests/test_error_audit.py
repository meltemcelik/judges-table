import json

from src.eval import error_audit as ea


def test_slot_to_route_maps_by_text_and_passes_tie_review():
    tr = {"direct": "dir text", "pivot": "piv text"}
    packet = {"A": "piv text", "B": "dir text"}
    assert ea.slot_to_route("A", packet, tr) == "pivot"
    assert ea.slot_to_route("B", packet, tr) == "direct"
    assert ea.slot_to_route("tie", packet, tr) == "tie"
    assert ea.slot_to_route("review", packet, tr) == "review"
    assert ea.slot_to_route(None, packet, tr) is None
    assert ea.slot_to_route("A", {"A": "x", "B": "y"}, tr) == "unmatched"
    assert ea.slot_to_route("A", {"A": "same", "B": "same"}, {"direct": "same", "pivot": "same"}) == "identical_outputs"


def test_lost_numbers_accepts_spelled_and_separator_variants():
    assert ea.lost_numbers("4 aylıq siçanlar", "dört aylık fareler") == []
    assert ea.lost_numbers("saat 12.00 GMT", "saat 12:00 GMT") == []
    assert ea.lost_numbers("1,250 nəfər", "1.250 kişi") == []
    assert ea.lost_numbers("2013-cü ildə 26 nominasiya", "yılında nominasyon") == ["2013", "26"]


def test_screen_attributes_pivot_number_loss_to_step(tmp_path, monkeypatch):
    rows = [
        {"id": "x1", "source": "26 nominasiya", "reference": "26", "direct": "26 aday",
         "pivot_en": "nominations", "pivot": "adaylık"},           # lost already in English -> step 1
        {"id": "x2", "source": "2013 il", "reference": "2013", "direct": "2013 yıl",
         "pivot_en": "in 2013", "pivot": "yıl"},                   # present in English -> step 2
    ]
    path = tmp_path / "tr.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setitem(ea.DIRECTIONS, "fx", {"translations": str(path)})
    s = ea.screen_direction("fx")
    assert s["counts"]["lost_number_direct"] == 0 and s["counts"]["lost_number_pivot"] == 2
    assert s["pivot_number_loss_by_step"] == {"step1_source_to_english": 1, "step2_english_to_target": 1}
