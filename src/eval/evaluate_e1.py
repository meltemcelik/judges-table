"""Evaluate the E1 normal and trap benchmarks from selected candidate indices."""

import argparse
import math
from fractions import Fraction
from pathlib import Path

from .prepare_e1_traps import evaluation_groups, read_jsonl, write_csv


def index_rows(rows, label):
    indexed = {}
    for row in rows:
        if row["id"] in indexed:
            raise ValueError(f"{label}: duplicate ID {row['id']}")
        indexed[row["id"]] = row
    return indexed


def load_named_files(values):
    files = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in files:
            raise ValueError(f"Expected a unique NAME=FILE argument, got {value}")
        files[name] = index_rows(read_jsonl(Path(path)), name)
    return files


def check_coverage(records, requests, label):
    missing = requests.keys() - records.keys()
    extra = records.keys() - requests.keys()
    if missing or extra:
        raise ValueError(f"{label}: {len(missing)} missing IDs and {len(extra)} unexpected IDs")


def selected_index(row, request):
    index = row["selected_index"]
    if type(index) is not int or not 0 <= index < len(request["candidates"]):
        raise ValueError(f"{request['id']}: invalid selected index {index}")
    return index


def exact_mcnemar(left_only, right_only):
    """Two-sided exact binomial test on discordant paired outcomes."""
    total = left_only + right_only
    tail = min(left_only, right_only)
    coefficient = total_mass = 1
    for position in range(1, tail + 1):
        coefficient = coefficient * (total - position + 1) // position
        total_mass += coefficient
    return min(1.0, float(Fraction(2 * total_mass, 2**total)))


def evaluate_traps(requests, answer_key, originals, original_methods, augmented_methods):
    check_coverage(answer_key, requests, "answer key")
    for key in answer_key.values():
        augmented = requests[key["id"]]
        original = originals.get(key["group_id"])
        good = augmented["candidates"][key["good_index"]]
        bad = augmented["candidates"][key["bad_index"]]
        if original is None or original["tr"] != augmented["tr"]:
            raise ValueError(f"{key['id']}: missing or inconsistent original source")
        candidates = original["candidates"]
        if (not candidates or key["first_beam_index"] != 0
                or augmented["candidates"] != list(dict.fromkeys([*candidates, good, bad]))
                or key["bad_in_original_beam"] != (bad in candidates)):
            raise ValueError(f"{key['id']}: original and augmented candidates disagree")

    conditions = (
        ("original", originals, {"first_beam": None, **original_methods}),
        ("augmented", requests, augmented_methods),
    )
    for condition, inputs, methods in conditions:
        for name, predictions in methods.items():
            if predictions is not None:
                check_coverage(predictions, inputs, f"{condition} {name}")
            outcomes = {}
            for key in answer_key.values():
                augmented = requests[key["id"]]["candidates"]
                good = augmented[key["good_index"]]
                bad = augmented[key["bad_index"]]
                ident = key["group_id"] if condition == "original" else key["id"]
                request = inputs[ident]
                index = 0 if predictions is None else selected_index(predictions[ident], request)
                chosen = request["candidates"][index]
                outcomes[key["id"]] = (chosen == bad, chosen == good, bad in request["candidates"])

            for subset, error_type, keys in evaluation_groups(answer_key.values()):
                selected = [(key, outcomes[key["id"]]) for key in keys]
                total_bad = sum(bad for _, (bad, _, _) in selected)
                available = sum(exposed for _, (_, _, exposed) in selected)
                original_bad = sum(key["bad_in_original_beam"] for key in keys)
                added_bad = sum(bad and not key["bad_in_original_beam"]
                                for key, (bad, _, _) in selected)
                first_only = method_only = p_value = ""
                if condition == "original" and name != "first_beam" and available:
                    eligible = [(key["bad_index"] == key["first_beam_index"], bad)
                                for key, (bad, _, exposed) in selected if exposed]
                    first_only = sum(first and not method for first, method in eligible)
                    method_only = sum(method and not first for first, method in eligible)
                    p_value = exact_mcnemar(first_only, method_only)
                yield {
                    "candidate_set": condition, "method": name, "subset": subset,
                    "error_type": error_type, "examples": len(keys),
                    "bad_in_original_beam": original_bad, "bad_available": available,
                    "trap_selected": total_bad, "added_trap_selected": added_bad,
                    "reference_selected": sum(good for _, (_, good, _) in selected),
                    "trap_selection_rate": total_bad / len(keys) if keys else "",
                    "trap_selection_rate_when_available": total_bad / available if available else "",
                    "first_beam_only_trap": first_only, "method_only_trap": method_only,
                    "mcnemar_p_vs_first_beam": p_value,
                }


def normal_rows(requests, refs, predictions, name):
    check_coverage(refs, requests, "test references")
    if predictions is not None:
        check_coverage(predictions, requests, name)
    for request_id, request in requests.items():
        ref = refs[request_id]
        if ref["tr"] != request["tr"] or not ref["refs"]:
            raise ValueError(f"{request_id}: source mismatch or missing test references")
        index = 0 if predictions is None else selected_index(predictions[request_id], request)
        yield {"id": request_id, "tr": request["tr"], "refs": ref["refs"],
               "translation": request["candidates"][index]}


def oracle_chrf(requests, refs):
    from sacrebleu.metrics import CHRF

    check_coverage(refs, requests, "test references")
    metric = CHRF()
    return {
        request_id: {
            "selected_index": max(
                range(len(request["candidates"])),
                key=lambda i: metric.sentence_score(
                    request["candidates"][i], refs[request_id]["refs"]
                ).score,
            ),
        }
        for request_id, request in requests.items()
    }


def bootstrap_comet(baseline, scores, samples):
    import numpy as np

    differences = np.asarray(scores) - np.asarray(baseline)
    observed = differences.mean()
    rng = np.random.default_rng(12345)
    estimates = []
    for start in range(0, samples, 32):
        count = min(32, samples - start)
        indices = rng.integers(len(differences), size=(count, len(differences)))
        estimates.extend(differences[indices].mean(axis=1))
    low, high = np.percentile(estimates, [2.5, 97.5])
    extreme = np.count_nonzero(np.abs(np.asarray(estimates) - observed) >= abs(observed))
    p_value = (extreme + 1) / (samples + 1)
    return float(p_value), float(low), float(high)


def evaluate_normal(requests, refs, methods, comet_scores, bootstrap_samples=0):
    from sacrebleu.metrics import BLEU, CHRF

    rows_by_method = {}
    for name, predictions in methods.items():
        rows_by_method[name] = list(normal_rows(requests, refs, predictions, name))
    references = [row["refs"] for row in rows_by_method["first_beam"]]
    streams = [
        [ref[i] if i < len(ref) else ref[0] for ref in references]
        for i in range(max(map(len, references)))
    ]
    hypotheses = {
        name: [row["translation"] for row in rows] for name, rows in rows_by_method.items()
    }
    bootstrap_results = {}
    if bootstrap_samples and len(methods) > 1:
        from sacrebleu.significance import PairedTest

        _, results = PairedTest(
            list(hypotheses.items()), {"BLEU": BLEU(), "chrF2": CHRF()},
            streams, test_type="bs", n_samples=bootstrap_samples,
        )()
        bootstrap_results = dict(zip(results["System"], zip(results["BLEU"], results["chrF2"])))

    baseline_comet = None
    for name in methods:
        rows = rows_by_method[name]
        outputs = hypotheses[name]
        bleu, chrf = BLEU(), CHRF()
        bleu_value = bleu.corpus_score(outputs, streams).score
        chrf_value = chrf.corpus_score(outputs, streams).score
        comet_model = ""
        comet_mean = ""
        comet_p = comet_low = comet_high = ""
        if name in comet_scores:
            scores = comet_scores[name]
            check_coverage(scores, requests, f"{name} COMET")
            models = {row["model"] for row in scores.values()}
            if len(models) != 1:
                raise ValueError(f"{name}: COMET scores must come from one checkpoint")
            values = []
            for row in rows:
                scored = scores[row["id"]]
                if scored["translation"] != row["translation"] or not math.isfinite(scored["score"]):
                    raise ValueError(f"{row['id']}: COMET score does not describe the selected output")
                values.append(scored["score"])
            comet_model = models.pop()
            comet_mean = sum(values) / len(values)
            if name == "first_beam":
                baseline_comet = (comet_model, values)
            elif bootstrap_samples and baseline_comet:
                if comet_model != baseline_comet[0]:
                    raise ValueError(f"{name}: paired COMET requires the first-beam checkpoint")
                comet_p, comet_low, comet_high = bootstrap_comet(
                    baseline_comet[1], values, bootstrap_samples
                )
        bleu_p = chrf_p = ""
        if name != "first_beam" and name in bootstrap_results:
            bleu_p, chrf_p = (test.p_value for test in bootstrap_results[name])
        yield {
            "method": name, "examples": len(rows), "bleu": round(bleu_value, 2),
            "chrf": round(chrf_value, 2), "comet": comet_mean, "comet_model": comet_model,
            "bleu_signature": str(bleu.get_signature()), "chrf_signature": str(chrf.get_signature()),
            "bootstrap_samples": bootstrap_samples if bootstrap_results else "",
            "bleu_p_vs_first_beam": bleu_p, "chrf_p_vs_first_beam": chrf_p,
            "comet_p_vs_first_beam": comet_p, "comet_delta_ci_low": comet_low,
            "comet_delta_ci_high": comet_high,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="split", required=True)
    normal = subcommands.add_parser("normal")
    normal.add_argument("--requests", type=Path, default=Path("data/tatoeba/candidates.jsonl"))
    normal.add_argument("--references", type=Path, default=Path("data/tatoeba/test_refs.jsonl"))
    normal.add_argument("--comet-scores", action="append", default=[], metavar="NAME=FILE")
    normal.add_argument("--bootstrap", type=int, default=0, help="Paired resamples; 0 disables.")
    normal.add_argument("--oracle-chrf", action="store_true", help="Score the reference-aware oracle.")
    traps = subcommands.add_parser("traps")
    traps.add_argument("--requests", type=Path, default=Path("results/e1_trap_requests.jsonl"))
    traps.add_argument("--answer-key", type=Path, default=Path("results/e1_trap_answer_key.jsonl"))
    traps.add_argument("--original-requests", type=Path, default=Path("data/tatoeba/candidates.jsonl"))
    traps.add_argument("--original-selection", action="append", default=[], metavar="NAME=FILE")
    for command in (normal, traps):
        command.add_argument("--selection", action="append", default=[], metavar="NAME=FILE")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    requests = index_rows(read_jsonl(args.requests), "requests")
    if not requests:
        parser.error("the requests file is empty")
    methods = load_named_files(args.selection)
    if "first_beam" in methods:
        parser.error("first_beam is generated automatically")
    if args.split == "normal":
        methods = {"first_beam": None, **methods}
        if args.bootstrap < 0:
            parser.error("bootstrap samples cannot be negative")
        refs = index_rows(read_jsonl(args.references), "references")
        if args.oracle_chrf:
            if "oracle_sentence_chrf" in methods:
                parser.error("oracle_sentence_chrf is generated automatically")
            methods["oracle_sentence_chrf"] = oracle_chrf(requests, refs)
        scores = load_named_files(args.comet_scores)
        if scores.keys() - methods.keys():
            parser.error("COMET scores must refer to a defined selection method")
        results = list(evaluate_normal(requests, refs, methods, scores, args.bootstrap))
    else:
        key = index_rows(read_jsonl(args.answer_key), "answer key")
        originals = index_rows(read_jsonl(args.original_requests), "original requests")
        original_methods = load_named_files(args.original_selection)
        if "first_beam" in original_methods:
            parser.error("first_beam is generated automatically")
        results = list(evaluate_traps(requests, key, originals, original_methods, methods))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, results)


if __name__ == "__main__":
    main()
