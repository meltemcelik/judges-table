"""Bonus: the reverse direction (Turkish -> Azerbaijani) with its own English pivot.

Same procedure as the forward baseline in src/eval (checkpoint revision, four beams, seed, one
sentence per call, no truncation, resumable append, length-cap warnings), on the frozen mirror test
set data/flores200/tur_azj_devtest.jsonl. It also writes blinded judge packets (round 1-3, private
route key) and error-audit requests, with the instructions adapted to an Azerbaijani target.

Colab (T4, about 30 minutes):
    python -m src.translate.reverse_routes --device cuda

With --adapter it instead adds a direct_adapter translation for the bonus tagged model, in a
separate run directory, for either direction:
    python -m src.translate.reverse_routes --adapter runs/lora/adapter --run-dir results/p4/adapter/tur_azj
    python -m src.translate.reverse_routes --adapter runs/lora/adapter --inputs data/flores200/azj_tur_devtest.jsonl \
        --source-lang azj_Latn --target-lang tur_Latn --run-dir results/p4/adapter/azj_tur
"""
import argparse
import json
import os
import time
from pathlib import Path

from src.eval.evaluate_routes import audit_packets, blind, digest, generation_warnings, score, validate

from .nllb import REVISION, load, make_translate, route_rows

LANG_NAME = {"tur_Latn": "Turkish", "azj_Latn": "Azerbaijani"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def recover(path):
    """Keep completed rows; drop an unterminated last line left by an interruption."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(raw.rfind(b"\n") + 1)
    return read_jsonl(path)


def check_frozen(inputs_path):
    manifest = read_jsonl(str(inputs_path) + ".manifest.jsonl")[0]
    if digest(inputs_path) != manifest["inputs_sha256"]:
        raise SystemExit(f"{inputs_path} differs from its frozen manifest")
    return manifest["inputs_sha256"]


def adapt_instruction(packets, target_lang, source_lang):
    target, source = LANG_NAME[target_lang], LANG_NAME[source_lang]
    for p in packets:
        if "instruction" in p:
            p["instruction"] = (p["instruction"].replace("Turkish fluency", f"{target} fluency")
                                .replace("North Azerbaijani to Turkish", f"{source} to {target}"))
    return packets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("data/flores200/tur_azj_devtest.jsonl"))
    ap.add_argument("--source-lang", default="tur_Latn")
    ap.add_argument("--target-lang", default="azj_Latn")
    ap.add_argument("--run-dir", type=Path, default=Path("results/p4/reverse_tur_azj"))
    ap.add_argument("--device", default="cuda", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--adapter", help="LoRA adapter folder: direct_adapter route only")
    ap.add_argument("--limit", type=int, help="first N items (smoke test; written to a separate file)")
    args, _ = ap.parse_known_args(argv)

    inputs_hash = check_frozen(args.inputs)
    inputs = read_jsonl(args.inputs)
    if args.limit:
        inputs = inputs[:args.limit]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    name = "translations.jsonl" if not args.limit else f"smoke_{args.limit}.jsonl"
    path = args.run_dir / name

    done = recover(path)
    done_ids = {r["id"] for r in done}
    todo = [r for r in inputs if r["id"] not in done_ids]
    if todo:
        tokenizer, model = load(REVISION, args.device, args.adapter)
        translate = make_translate(tokenizer, model, args.device)
        start = time.monotonic()
        with open(path, "a", encoding="utf-8") as f:
            for k, row in enumerate(route_rows(todo, args.source_lang, args.target_lang, translate,
                                               REVISION, args.device, args.adapter), 1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                if k % 50 == 0 or k == len(todo):
                    rate = (time.monotonic() - start) / k
                    print(f"{len(done) + k}/{len(inputs)}  {rate:.2f} s/item  ~{rate * (len(todo) - k) / 60:.0f} min left",
                          flush=True)
    outputs = read_jsonl(path)
    by_id = {r["id"]: r for r in outputs}
    outputs = [by_id[r["id"]] for r in inputs]
    for r, o in zip(inputs, outputs):
        if o["source"] != r["source"] or o["reference"] != r["reference"]:
            raise SystemExit(f"{r['id']}: source/reference changed")

    manifest = {"inputs": str(args.inputs), "inputs_sha256": inputs_hash, "source_lang": args.source_lang,
                "target_lang": args.target_lang, "revision": REVISION, "adapter": args.adapter,
                "limit": args.limit, "translations_sha256": digest(path)}
    (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.adapter or args.limit:
        print(f"wrote {path}")
        return

    validate(inputs, outputs)
    write_rows(args.run_dir / "metrics.jsonl", score(inputs, outputs))
    packets, keys = blind(inputs, outputs)
    judge = args.run_dir / "judge"
    judge.mkdir(exist_ok=True)
    for round_id, rows in packets.items():
        write_rows(judge / f"round{round_id}.jsonl", adapt_instruction(rows, args.target_lang, args.source_lang))
    write_rows(judge / "PRIVATE_route_key.jsonl", keys)
    requests, _ = audit_packets(inputs, outputs)
    write_rows(args.run_dir / "audit_requests.jsonl", adapt_instruction(requests, args.target_lang, args.source_lang))
    write_rows(args.run_dir / "generation_warnings.jsonl", generation_warnings(outputs))
    print(open(args.run_dir / "metrics.jsonl").read())


if __name__ == "__main__":
    main()
