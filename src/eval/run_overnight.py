"""Resumable local NLLB baseline: download, dev pilot, full test, metrics, packets.

No judge API calls, fabricated judgments, training, or automatic publishing.
"""

import argparse
import gc
import fcntl
import json
import os
import platform
from importlib.metadata import version
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .evaluate_routes import (CHECKPOINT, SETTINGS, audit_packets, blind, digest,
                              generate, generation_warnings, pending_inputs, score, validate)
from .prepare_e1_traps import read_jsonl

REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def recover_rows(path):
    """Drop only an unterminated last record left by an interrupted append."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        end = raw.rfind(b"\n") + 1
        with path.open("r+b") as stream:
            stream.truncate(end)
        print(f"Recovered {path}: discarded {len(raw) - end} unterminated bytes", flush=True)
    return list(read_jsonl(path))


def run_generation(inputs, path, device, update, stage):
    existing = recover_rows(path)
    todo = pending_inputs(inputs, existing, REVISION, device)
    update(stage, completed=len(existing), total=len(inputs))
    start = time.monotonic()
    with path.open("a", encoding="utf-8") as stream:
        for count, row in enumerate(generate(todo, REVISION, device) if todo else [], 1):
            validate([next(r for r in inputs if r["id"] == row["id"])], [row])
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            done = len(existing) + count
            elapsed = time.monotonic() - start
            update(stage, completed=done, total=len(inputs),
                   seconds_per_new_item=round(elapsed / count, 3))
            print(f"{now()} {stage}: {done}/{len(inputs)} ({elapsed/count:.2f} sec/item)", flush=True)
    outputs = list(read_jsonl(path))
    validate(inputs, outputs)
    gc.collect()
    if device == "mps":
        import torch
        torch.mps.empty_cache()
    return outputs


def artifacts(directory, inputs, outputs):
    directory.mkdir(exist_ok=True)

    def atomic_rows(path, rows):
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)

    atomic_rows(directory / "metrics.jsonl", score(inputs, outputs))
    packets, keys = blind(inputs, outputs)
    judge = directory / "judge"
    judge.mkdir(exist_ok=True)
    for round_id, rows in packets.items():
        path = judge / f"round{round_id}.jsonl"
        atomic_rows(path, rows)
    key = judge / "PRIVATE_route_key.jsonl"
    atomic_rows(key, keys)
    audit = directory / "audit_requests.jsonl"
    requests, _ = audit_packets(inputs, outputs)
    atomic_rows(audit, requests)
    atomic_rows(directory / "generation_warnings.jsonl", generation_warnings(outputs))
    atomic_json(directory / "artifact_hashes.json", {
        str(p.relative_to(directory)): digest(p)
        for p in directory.rglob("*.jsonl")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pilot-inputs", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--status-copy", type=Path)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_lock = (args.run_dir / "runner.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another runner is already using this run directory")
    state = {"started_at": now(), "pid": os.getpid(), "device": args.device}

    def update(stage, **fields):
        state.update(stage=stage, updated_at=now(), **fields)
        atomic_json(args.run_dir / "status.json", state)
        if args.status_copy:
            atomic_json(args.status_copy, state)

    try:
        inputs = list(read_jsonl(args.inputs))
        pilot = list(read_jsonl(args.pilot_inputs))
        frozen = json.loads(Path(str(args.inputs) + ".manifest.jsonl").read_text())
        if len(inputs) != 1012 or digest(args.inputs) != frozen["inputs_sha256"]:
            raise ValueError("frozen full input hash or count mismatch")
        if not pilot or any(not r["id"].startswith("flores200-dev-") for r in pilot):
            raise ValueError("pilot must use separately frozen dev inputs")
        run_manifest = {"inputs_sha256": digest(args.inputs),
                        "pilot_sha256": digest(args.pilot_inputs),
                        "checkpoint": CHECKPOINT, "revision": REVISION,
                        "settings": SETTINGS, "seed": 20261212, "device": args.device,
                        "python": sys.version, "platform": platform.platform(),
                        "versions": {name: version(name) for name in
                                     ("torch", "transformers", "sacrebleu", "huggingface-hub")}}
        manifest_path = args.run_dir / "run_manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != run_manifest:
                raise ValueError("run manifest changed; use a new run directory")
        else:
            atomic_json(manifest_path, run_manifest)
        update("download", total=1012, completed=0)
        from huggingface_hub import snapshot_download
        for attempt in range(1, 4):
            try:
                snapshot_download(CHECKPOINT, revision=REVISION, max_workers=2,
                                  allow_patterns=["config.json", "generation_config.json",
                                                  "pytorch_model.bin", "sentencepiece.bpe.model",
                                                  "special_tokens_map.json", "tokenizer.json",
                                                  "tokenizer_config.json"])
                break
            except Exception:
                if attempt == 3:
                    raise
                print(f"Download attempt {attempt} failed; retrying", flush=True)
                traceback.print_exc()
        pilot_dir = args.run_dir / "pilot"
        pilot_dir.mkdir(exist_ok=True)
        pilot_outputs = run_generation(pilot, pilot_dir / "translations.jsonl", args.device, update, "pilot")
        artifacts(pilot_dir, pilot, pilot_outputs)
        if digest(args.inputs) != frozen["inputs_sha256"]:
            raise ValueError("test inputs changed during pilot")
        full_dir = args.run_dir / "full"
        full_dir.mkdir(exist_ok=True)
        outputs = run_generation(inputs, full_dir / "translations.jsonl", args.device, update, "full_inference")
        update("metrics_and_packets", completed=len(outputs), total=len(inputs))
        artifacts(full_dir, inputs, outputs)
        if args.status_copy:
            atomic_json(args.status_copy.with_name("P4_gercek_metrikler.json"),
                        {"output_kind": "nllb", "examples": len(outputs),
                         "metrics": score(inputs, outputs),
                         "checkpoint": CHECKPOINT, "revision": REVISION,
                         "judge_status": "not run", "bilingual_review": "not run"})
        update("completed", completed=1012, total=1012, finished_at=now(),
               judge_status="inputs prepared; no judge decisions collected",
               bilingual_status="pending; AI council cannot replace human calibration")
    except BaseException as error:
        update("failed", error=f"{type(error).__name__}: {error}", failed_at=now())
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
