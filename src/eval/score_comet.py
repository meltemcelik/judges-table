"""Select candidates with COMET QE or score selected translations with reference COMET."""

import argparse
import math
from pathlib import Path

from .evaluate_e1 import index_rows, normal_rows
from .prepare_e1_traps import read_jsonl, write_jsonl


def select_with_qe(requests, predict, model_name):
    for request in requests:
        if not request["candidates"]:
            raise ValueError(f"{request['id']}: empty candidate set")
    samples = list(dict.fromkeys(
        (request["tr"], text) for request in requests for text in request["candidates"]
    ))
    scores = predict([{"src": source, "mt": text} for source, text in samples])
    by_sample = dict(zip(samples, scores, strict=True))
    for request in requests:
        scores = [by_sample[request["tr"], text] for text in request["candidates"]]
        yield {
            "id": request["id"], "model": model_name, "scores": scores,
            "selected_index": max(range(len(scores)), key=scores.__getitem__),
        }


def score_with_references(rows, predict, model_name):
    samples = [{"src": row["tr"], "mt": row["translation"], "ref": row["refs"][0]} for row in rows]
    for row, score in zip(rows, predict(samples), strict=True):
        yield {"id": row["id"], "translation": row["translation"],
               "model": model_name, "score": score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    qe = commands.add_parser("qe")
    qe.set_defaults(model="Unbabel/wmt22-cometkiwi-da")
    reference = commands.add_parser("reference")
    reference.set_defaults(model="Unbabel/wmt22-comet-da")
    reference.add_argument("--references", type=Path, default=Path("data/tatoeba/test_refs.jsonl"))
    reference.add_argument("--selection", type=Path, help="Defaults to first-beam.")
    for command in (qe, reference):
        command.add_argument("--requests", type=Path, required=True)
        command.add_argument("--model")
        command.add_argument("--checkpoint", type=Path, help="Use a downloaded COMET checkpoint.")
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--accelerator", choices=("cpu", "mps", "cuda"), default="cpu")
        command.add_argument("--limit", type=int, help="Run only the first N records for a pilot.")
        command.add_argument("--id", help="Run a single request for a pilot.")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    requests = index_rows(read_jsonl(args.requests), "requests")
    if args.id:
        if args.id not in requests:
            parser.error(f"unknown request ID {args.id}")
        requests = {args.id: requests[args.id]}
    if args.limit is not None:
        requests = dict(list(requests.items())[:args.limit])
    if not requests:
        parser.error("the requests file is empty")

    if args.mode == "reference":
        refs = index_rows(read_jsonl(args.references), "references")
        predictions = index_rows(read_jsonl(args.selection), "selection") if args.selection else None
        if args.id or args.limit is not None:
            refs = {key: row for key, row in refs.items() if key in requests}
            if predictions is not None:
                predictions = {key: row for key, row in predictions.items() if key in requests}
        rows = list(normal_rows(requests, refs, predictions, "selection"))

    from comet import download_model, load_from_checkpoint

    checkpoint = str(args.checkpoint) if args.checkpoint else download_model(args.model)
    model = load_from_checkpoint(checkpoint)

    def predict(samples):
        result = model.predict(
            samples, batch_size=args.batch_size, gpus=int(args.accelerator != "cpu"),
            accelerator=args.accelerator, num_workers=0,
        )
        scores = [float(value) for value in result.scores]
        if len(scores) != len(samples) or not all(map(math.isfinite, scores)):
            raise ValueError(f"{args.model}: invalid segment scores")
        return scores

    if args.mode == "qe":
        output = list(select_with_qe(list(requests.values()), predict, args.model))
    else:
        output = list(score_with_references(rows, predict, args.model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)


if __name__ == "__main__":
    main()
