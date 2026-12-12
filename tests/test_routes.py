import copy

import pytest

from src.eval.evaluate_routes import (CHECKPOINT, SETTINGS, audit_packets, blind,
                                      compare, freeze, generation_warnings, pending_inputs, score, validate)
from src.eval.run_overnight import artifacts, recover_rows, run_generation


def fixture():
    inputs = [{"id": str(i), "source": f"Mətn {i}.",
               "reference": "Bu uzun bir Türkçe deneme cümlesidir."} for i in range(3)]
    outputs = [{**r, "direct": r["reference"], "pivot_en": "An example sentence.",
                "pivot": "Bu yanlış bir cümledir.", "output_kind": "synthetic_fixture"}
               for r in inputs]
    return inputs, outputs


def test_route_pairing_reorders_but_rejects_missing_duplicate_and_changed_reference():
    inputs, outputs = fixture()
    assert validate(inputs, outputs[::-1]) == outputs
    with pytest.raises(ValueError, match="missing IDs"):
        validate(inputs, outputs[:1])
    with pytest.raises(ValueError, match="unexpected IDs"):
        validate(inputs, [*outputs, dict(outputs[0], id="extra")])
    with pytest.raises(ValueError, match="duplicate ID"):
        validate(inputs, [*outputs, outputs[0]])
    changed = copy.deepcopy(outputs)
    changed[0]["reference"] = "Another reference"
    with pytest.raises(ValueError, match="reference mismatch"):
        validate(inputs, changed)
    changed = copy.deepcopy(outputs)
    changed[0]["pivot_en"] = ""
    with pytest.raises(ValueError, match="pivot_en"):
        validate(inputs, changed)


def test_corpus_metrics_keep_fixture_label_and_shared_reference():
    inputs, outputs = fixture()
    results = score(inputs, outputs[::-1])
    assert results[0]["bleu"] == pytest.approx(100)
    assert results[0]["chrf"] == pytest.approx(100)
    assert results[1]["chrf"] < 100
    assert all(r["examples"] == 3 and r["output_kind"] == "synthetic_fixture" for r in results)
    assert "nrefs:1" in results[0]["bleu_signature"]


def test_blinding_swap_reference_visibility_and_route_consistency():
    inputs, outputs = fixture()
    packets, keys = blind(inputs, outputs)
    assert (packets, keys) == blind(inputs, outputs)
    first, second = [], []
    for r1, r2, r3 in zip(packets[1], packets[2], packets[3]):
        assert r1["A"] == r2["B"] and r1["B"] == r2["A"]
        assert "reference" not in r1 and "reference" not in r2
        assert r3["reference"] == inputs[0]["reference"]
        assert not {"direct", "pivot", "pivot_en", "output_kind"} & r1.keys()
        first.append({"id": r1["id"], "round": 1, "choice": "A"})
        second.append({"id": r1["id"], "round": 2, "choice": "B"})
    assert compare(keys, first, second)["consistent"] == 3
    second[0]["choice"] = "A"
    second[1]["choice"] = "review"
    result = compare(keys, first, second)
    assert result["resolved"] == 2 and result["consistent"] == 1
    assert result["conflict_ids"] == ["0"] and result["review_ids"] == ["1"]
    second[0]["choice"] = "direct"
    with pytest.raises(ValueError, match="invalid round/choice"):
        compare(keys, first, second)


def test_freeze_requires_complete_split_and_keeps_line_order(tmp_path):
    source, ref = tmp_path / "src", tmp_path / "ref"
    source.write_text("Kaynak\n" * 1012)
    ref.write_text("Referans\n" * 1012)
    rows = freeze(source, ref, "devtest")
    assert len(rows) == 1012
    assert rows[0]["id"] == "flores200-devtest-0001"
    assert rows[-1]["id"] == "flores200-devtest-1012"
    ref.write_text("Referans\n" * 1011)
    with pytest.raises(ValueError, match="1012 aligned rows"):
        freeze(source, ref, "devtest")


def test_resume_rejects_different_run_and_only_schedules_missing_rows():
    inputs, outputs = fixture()
    completed = [dict(outputs[0], output_kind="nllb", checkpoint=CHECKPOINT,
                      revision="a" * 40, settings=SETTINGS, seed=20261212, device="cpu")]
    assert pending_inputs(inputs, completed, "a" * 40, "cpu") == inputs[1:]
    with pytest.raises(ValueError, match="incompatible resume"):
        pending_inputs(inputs, completed, "b" * 40, "cpu")
    with pytest.raises(ValueError, match="incompatible resume"):
        pending_inputs(inputs, completed, "a" * 40, "mps")
    with pytest.raises(ValueError, match="unexpected IDs"):
        pending_inputs(inputs, [dict(completed[0], id="alien")], "a" * 40, "cpu")


def test_interrupted_last_row_recovery_preserves_complete_rows(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_bytes(b'{"id":"one"}\n{"id":"two')
    assert recover_rows(path) == [{"id": "one"}]
    assert path.read_bytes() == b'{"id":"one"}\n'
    path.write_bytes(b'{"id": broken}\n')
    with pytest.raises(ValueError):
        recover_rows(path)


def test_overnight_append_resume_and_artifact_generation(tmp_path, monkeypatch):
    import src.eval.run_overnight as runner
    from src.eval.prepare_e1_traps import read_jsonl
    inputs, outputs = fixture()
    calls = []

    def fake_generate(todo, revision, device):
        # Stub generation only: no real NLLB quality claim from this test.
        calls.extend(r["id"] for r in todo)
        for row in outputs:
            if row["id"] in {r["id"] for r in todo}:
                yield dict(row, output_kind="nllb", revision=revision, device=device,
                           checkpoint=CHECKPOINT, settings=SETTINGS, seed=20261212)

    monkeypatch.setattr(runner, "generate", fake_generate)
    path = tmp_path / "translations.jsonl"
    rows = run_generation(inputs, path, "cpu", lambda *a, **kw: None, "test")
    assert calls == ["0", "1", "2"]
    calls.clear()
    assert run_generation(inputs, path, "cpu", lambda *a, **kw: None, "test") == rows
    assert not calls
    artifacts(tmp_path, inputs, rows)
    artifacts(tmp_path, inputs, rows)
    assert len(list(read_jsonl(tmp_path / "metrics.jsonl"))) == 2
    requests, _ = audit_packets(inputs, outputs)
    assert len(requests) == 6
    assert not {"reference", "pivot_en", "direct", "pivot"} & requests[0].keys()
    assert len(list(read_jsonl(tmp_path / "judge/PRIVATE_route_key.jsonl"))) == 9


def test_publication_requires_completion_and_recomputes_metrics(tmp_path):
    import json
    from src.eval.evaluate_routes import save
    from src.eval.publish_completed_run import verify_results
    from src.eval.run_overnight import REVISION
    inputs, outputs = fixture()
    # Stub records test publication gates, never real model performance.
    outputs = [dict(r, output_kind="nllb", revision=REVISION, device="cpu",
                    checkpoint=CHECKPOINT, settings=SETTINGS, seed=20261212)
               for r in outputs]
    state = tmp_path / "status.json"
    state.write_text(json.dumps({"stage": "failed", "completed": 3, "device": "cpu"}))
    with pytest.raises(ValueError, match="not complete"):
        verify_results(tmp_path, inputs, inputs)
    for split in ("pilot", "full"):
        save(tmp_path / split / "translations.jsonl", outputs)
        artifacts(tmp_path / split, inputs, outputs)
    state.write_text(json.dumps({"stage": "completed", "completed": 3, "device": "cpu"}))
    assert len(verify_results(tmp_path, inputs, inputs)) == 2
    metrics = tmp_path / "full/metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    rows[0]["bleu"] = -1
    metrics.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match="metric recomputation mismatch"):
        verify_results(tmp_path, inputs, inputs)


def test_capped_output_is_scored_and_flagged_without_dropping_an_id(tmp_path):
    from src.eval.prepare_e1_traps import read_jsonl
    inputs, outputs = fixture()
    outputs[0]["generation_diagnostics"] = {
        "direct": {"input_tokens": 35, "output_tokens": 257, "hit_length_cap": True},
        "pivot_en": {"input_tokens": 35, "output_tokens": 257, "hit_length_cap": True},
        "pivot": {"input_tokens": 260, "output_tokens": 50, "hit_length_cap": False}}
    warnings = generation_warnings(outputs)
    assert [(r["id"], r["leg"], r["affected_route"]) for r in warnings] == [
        ("0", "direct", "direct"), ("0", "pivot_en", "pivot")]
    assert all(r["examples"] == 3 for r in score(inputs, outputs))
    artifacts(tmp_path, inputs, outputs)
    assert list(read_jsonl(tmp_path / "generation_warnings.jsonl")) == warnings
