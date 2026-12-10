"""Prepare and score E2 pairwise selections and single-translation audits."""

import argparse
import math
from collections import Counter
from pathlib import Path

from .evaluate_e1 import check_coverage, exact_mcnemar, index_rows, load_named_files, selected_index
from .prepare_e1_traps import evaluation_groups, read_jsonl, write_csv, write_jsonl


def prepare_pairs(requests, keys):
    check_coverage(keys, requests, "E1 answer key")
    pairs, audits, answer_key = [], [], []
    strata = Counter()
    for request_id, request in requests.items():
        key = keys[request_id]
        good = request["candidates"][key["good_index"]]
        bad = request["candidates"][key["bad_index"]]
        stratum = (key["type"], key["fluent"])
        good_index = strata[stratum] % 2
        strata[stratum] += 1
        candidates = [good, bad] if good_index == 0 else [bad, good]
        pair_id = f"e2-{len(pairs) + 1:06d}"
        pairs.append({"id": pair_id, "tr": request["tr"], "candidates": candidates})
        audits.extend(
            {"id": f"{pair_id}-{i}", "tr": request["tr"], "translation": text}
            for i, text in enumerate(candidates)
        )
        answer_key.append({
            "id": pair_id, "type": key["type"], "fluent": key["fluent"],
            "trap_id": key["trap_id"], "good_index": good_index, "bad_index": 1 - good_index,
        })
    return pairs, audits, answer_key


def pair_outcome(prediction, key):
    index = selected_index(prediction, {"id": key["id"], "candidates": (None, None)})
    if "scores" in prediction:
        scores = prediction["scores"]
        if len(scores) != 2 or not all(map(math.isfinite, scores)):
            raise ValueError(f"{key['id']}: expected two finite pair scores")
        if scores[0] == scores[1]:
            return "tie"
        if scores[index] < scores[1 - index]:
            raise ValueError(f"{key['id']}: selection disagrees with pair scores")
    return "correct" if index == key["good_index"] else "incorrect"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else ""


def evaluate_pairs(keys, methods, baseline):
    outcomes = {}
    for name, predictions in methods.items():
        check_coverage(predictions, keys, name)
        outcomes[name] = {request_id: pair_outcome(predictions[request_id], key)
                          for request_id, key in keys.items()}
    for name, result in outcomes.items():
        for subset, error_type, rows in evaluation_groups(keys.values()):
            counts = Counter(result[row["id"]] for row in rows)
            baseline_only = method_only = 0
            if baseline:
                for row in rows:
                    ident = row["id"]
                    left = outcomes[baseline][ident] == "correct"
                    right = result[ident] == "correct"
                    baseline_only += left and not right
                    method_only += right and not left
            yield {
                "method": name, "subset": subset, "error_type": error_type, "pairs": len(rows),
                "correct": counts["correct"], "incorrect": counts["incorrect"], "ties": counts["tie"],
                "accuracy": ratio(counts["correct"], len(rows)), "paired_baseline": baseline or "",
                "mcnemar_p": exact_mcnemar(baseline_only, method_only) if baseline and rows else "",
            }


def evaluate_audits(keys, methods):
    audit_ids = {f"{key}-{i}" for key in keys for i in (0, 1)}
    for name, predictions in methods.items():
        missing = audit_ids - predictions.keys()
        extra = predictions.keys() - audit_ids
        if missing or extra:
            raise ValueError(f"{name}: {len(missing)} missing and {len(extra)} unexpected audit IDs")
        for pred in predictions.values():
            if type(pred["error_detected"]) is not bool:
                raise ValueError(f"{pred['id']}: error_detected must be a boolean")
            if pred.get("predicted_type") is not None and not isinstance(pred["predicted_type"], str):
                raise ValueError(f"{pred['id']}: predicted_type must be a string or null")
        for subset, error_type, rows in evaluation_groups(keys.values()):
            bad_audits = [predictions[f"{r['id']}-{r['bad_index']}"] for r in rows]
            tp = sum(pred["error_detected"] for pred in bad_audits)
            fp = sum(predictions[f"{r['id']}-{r['good_index']}"]["error_detected"] for r in rows)
            fn, tn = len(rows) - tp, len(rows) - fp
            typed = sum(pred.get("predicted_type") is not None for pred in bad_audits)
            type_correct = sum(
                pred.get("predicted_type") == row["type"]
                for pred, row in zip(bad_audits, rows, strict=True)
            )
            yield {
                "method": name, "subset": subset, "error_type": error_type,
                "translations": 2 * len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                "f1": ratio(2 * tp, 2 * tp + fp + fn),
                "bad_translations_with_type_prediction": typed,
                "bad_translations_with_correct_type": type_correct,
                "type_accuracy_on_labeled_bad": ratio(type_correct, typed),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--requests", type=Path, default=Path("results/e1_trap_requests.jsonl"))
    prepare.add_argument("--answer-key", type=Path, default=Path("results/e1_trap_answer_key.jsonl"))
    score = commands.add_parser("score")
    score.add_argument("--answer-key", type=Path, default=Path("results/e2_answer_key.jsonl"))
    score.add_argument("--pair", action="append", default=[], metavar="NAME=FILE")
    score.add_argument("--audit", action="append", default=[], metavar="NAME=FILE")
    score.add_argument("--paired-baseline", help="Pairwise method used as McNemar comparator.")
    for command in (prepare, score):
        command.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    keys = index_rows(read_jsonl(args.answer_key), "answer key")
    if not keys:
        parser.error("the answer key is empty")
    if args.action == "prepare":
        requests = index_rows(read_jsonl(args.requests), "E1 requests")
        pairs, audits, key = prepare_pairs(requests, keys)
        outputs = {"e2_pair_requests.jsonl": pairs, "e2_audit_requests.jsonl": audits,
                   "e2_answer_key.jsonl": key}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for filename, rows in outputs.items():
            write_jsonl(args.output_dir / filename, rows)
    else:
        pairs, audits = load_named_files(args.pair), load_named_files(args.audit)
        if not pairs and not audits:
            parser.error("provide at least one --pair or --audit result file")
        if args.paired_baseline and args.paired_baseline not in pairs:
            parser.error("paired baseline must identify a supplied pairwise method")
        pair_rows = list(evaluate_pairs(keys, pairs, args.paired_baseline))
        audit_rows = list(evaluate_audits(keys, audits))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if pair_rows:
            write_csv(args.output_dir / "e2_pair_accuracy.csv", pair_rows)
        if audit_rows:
            write_csv(args.output_dir / "e2_audit_metrics.csv", audit_rows)


if __name__ == "__main__":
    main()
