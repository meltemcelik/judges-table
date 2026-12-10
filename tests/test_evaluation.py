import pytest

from src.eval.evaluate_e1 import evaluate_normal, evaluate_traps, exact_mcnemar
from src.eval.evaluate_e2 import evaluate_audits, evaluate_pairs, prepare_pairs
from src.eval.prepare_e1_traps import prepare_traps, summarize_text_matches
from src.eval.score_comet import score_with_references, select_with_qe


def fixtures():
    candidates = [{"id": "source", "tr": "Gelme.", "candidates": ["Come.", "Stay away."]}]
    trap = {"group_id": "source", "tr": "Gelme.", "type": "negation",
            "good": "Don't come.", "bad": "Come.", "fluent": True}
    traps = [dict(trap, id="trap-1"), dict(trap, id="trap-2")]
    requests, keys = prepare_traps(candidates, traps)
    return {r["id"]: r for r in requests}, {r["id"]: r for r in keys}


def test_augmented_selection_keeps_original_first_candidate():
    requests, keys = fixtures()
    originals = {"source": {"id": "source", "tr": "Gelme.", "candidates": ["Come.", "Stay away."]}}
    chosen = {ident: {"selected_index": 2} for ident in requests}
    original = {"source": {"selected_index": 1}}
    rows = list(evaluate_traps(requests, keys, originals, {"reranker": original}, {"reranker": chosen}))
    first = rows[0]
    reranked = next(row for row in rows if row["candidate_set"] == "augmented")
    original_reranked = next(row for row in rows
                             if row["candidate_set"] == "original" and row["method"] == "reranker")
    assert first["trap_selected"] == 2
    assert reranked["trap_selected"] == 0
    assert reranked["reference_selected"] == 2
    assert reranked["mcnemar_p_vs_first_beam"] == ""
    assert original_reranked["mcnemar_p_vs_first_beam"] == 0.5
    assert exact_mcnemar(0, 0) == 1
    with pytest.raises(ValueError, match="1 missing IDs"):
        list(evaluate_traps(requests, keys, originals, {}, {"reranker": dict(list(chosen.items())[:1])}))


def test_added_trap_does_not_count_against_original_selector():
    original = {"id": "source", "tr": "Gelme.", "candidates": ["Don't come.", "Stay away."]}
    trap = {"id": "trap", "group_id": "source", "tr": "Gelme.", "type": "negation",
            "good": "Don't come.", "bad": "Come.", "fluent": True}
    requests, keys = prepare_traps([original], [trap])
    ident = requests[0]["id"]
    rows = list(evaluate_traps(
        {ident: requests[0]}, {ident: keys[0]}, {"source": original},
        {"selector": {"source": {"selected_index": 1}}},
        {"selector": {ident: {"selected_index": 2}}},
    ))
    overall = {(row["candidate_set"], row["method"]): row for row in rows
               if row["subset"] == row["error_type"] == "all"}
    raw = overall["original", "selector"]
    augmented = overall["augmented", "selector"]
    assert (raw["bad_available"], raw["trap_selected"], raw["mcnemar_p_vs_first_beam"]) == (0, 0, "")
    assert (augmented["bad_available"], augmented["trap_selected"], augmented["added_trap_selected"]) == (1, 1, 1)
    assert augmented["mcnemar_p_vs_first_beam"] == ""


def test_normalization_collisions_do_not_change_candidate_identity():
    requests = [{"id": "1", "candidates": ["Stop.", "Stop?"]}]
    keys = [{"id": "1", "fluent": True, "type": "punctuation",
             "first_beam_index": 0, "good_index": 0, "bad_index": 1}]
    rows = [r for r in summarize_text_matches(requests, keys)
            if r["subset"] == r["error_type"] == "all"]
    assert rows[0]["good_only"] == 1
    assert rows[1]["both"] == rows[1]["label_collisions"] == 1


def test_e2_alternates_gold_position_and_counts_ties():
    requests, keys = fixtures()
    pairs, audits, answers = prepare_pairs(requests, keys)
    assert [row["good_index"] for row in answers] == [0, 1]
    assert set(pairs[0]) == {"id", "tr", "candidates"}
    predictions = {
        pairs[0]["id"]: {"selected_index": 0},
        pairs[1]["id"]: {"selected_index": 0, "scores": [1.0, 1.0]},
    }
    indexed = {row["id"]: row for row in answers}
    summary = next(evaluate_pairs(indexed, {"selector": predictions}, "selector"))
    assert summary["accuracy"] == 0.5 and summary["ties"] == 1
    detections = {row["id"]: {"error_detected": row["translation"] == "Come.",
                              "predicted_type": "negation"} for row in audits}
    metrics = next(evaluate_audits(indexed, {"selector": detections}))
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1
    assert metrics["bad_translations_with_correct_type"] == 2


def test_comet_score_handoff_preserves_candidate_order_and_provenance():
    requests, _ = fixtures()

    def qe(samples):
        assert len(samples) == 3
        return [0.2, 0.6, 0.9]

    output = list(select_with_qe(list(requests.values()), qe, "qe-model"))
    assert [row["selected_index"] for row in output] == [2, 2]
    assert output[0]["scores"] == [0.2, 0.6, 0.9]
    rows = [{"id": "one", "tr": "Gelme.", "translation": "Don't come.",
             "refs": ["Don't come.", "Stay away."]}]

    def reference(samples):
        assert samples == [{"src": "Gelme.", "mt": "Don't come.", "ref": "Don't come."}]
        return [0.9]

    scores = list(score_with_references(rows, reference, "reference-model"))
    assert scores == [{"id": "one", "translation": "Don't come.",
                       "model": "reference-model", "score": 0.9}]


def test_normal_comparison_validates_scored_translation_and_runs_bootstrap():
    requests = {"1": {"id": "1", "tr": "Bir deneme cümlesi bu.",
                      "candidates": ["This is a wrong sentence.", "This is a test sentence."]}}
    refs = {"1": {"id": "1", "tr": requests["1"]["tr"], "refs": ["This is a test sentence."]}}
    methods = {"first_beam": None, "selector": {"1": {"selected_index": 1}}}
    scores = {"selector": {"1": {"translation": "This is a test sentence.",
                                 "score": 0.8, "model": "reference"}}}
    rows = list(evaluate_normal(requests, refs, methods, scores, bootstrap_samples=10))
    assert rows[1]["bleu"] == rows[1]["chrf"] == 100
    assert rows[1]["comet"] == 0.8
    assert rows[1]["bleu_p_vs_first_beam"] != ""
    scores["selector"]["1"]["translation"] = "This is a wrong sentence."
    with pytest.raises(ValueError, match="does not describe the selected output"):
        list(evaluate_normal(requests, refs, methods, scores))
