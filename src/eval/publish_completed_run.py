"""Publish the authorized, verified completed baseline directly to origin/main.

Run in a detached worktree, leaving the running source checkout untouched.
No force push. Stop on inference failure, edited snapshots or merge conflicts.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .evaluate_routes import blind, digest, generation_warnings, pending_inputs, score, validate
from .prepare_e1_traps import read_jsonl
from .run_overnight import REVISION, artifacts, atomic_json


def verify_results(run_dir, inputs, pilot):
    state = json.loads((run_dir / "status.json").read_text())
    if state.get("stage") != "completed" or state.get("completed") != len(inputs):
        raise ValueError("inference is not complete")
    for split, expected in (("pilot", pilot), ("full", inputs)):
        directory = run_dir / split
        outputs = list(read_jsonl(directory / "translations.jsonl"))
        validate(expected, outputs)
        if pending_inputs(expected, outputs, REVISION, state["device"]):
            raise ValueError(f"{split}: incomplete outputs")
        if list(read_jsonl(directory / "metrics.jsonl")) != score(expected, outputs):
            raise ValueError(f"{split}: metric recomputation mismatch")
        packets, keys = blind(expected, outputs)
        for round_id, rows in packets.items():
            if list(read_jsonl(directory / "judge" / f"round{round_id}.jsonl")) != rows:
                raise ValueError(f"{split}: judge packet mismatch")
        if list(read_jsonl(directory / "judge/PRIVATE_route_key.jsonl")) != keys:
            raise ValueError(f"{split}: private key mismatch")
        for name, checksum in json.loads((directory / "artifact_hashes.json").read_text()).items():
            if digest(directory / name) != checksum:
                raise ValueError(f"{split}: changed artifact {name}")
    return list(read_jsonl(run_dir / "full/metrics.jsonl"))


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()


def publish(spec, run_dir, update):
    source, checkout = Path(spec["source"]), Path(spec["checkout"])
    if git(checkout, "rev-parse", "HEAD") != spec["base_head"]:
        raise ValueError("publication checkout HEAD changed")
    if git(checkout, "remote", "get-url", "origin") != spec["remote"]:
        raise ValueError("unexpected publication remote")
    if git(checkout, "diff", "--cached", "--name-only"):
        raise ValueError("publication checkout contains staged changes")
    for name, checksum in spec["files"].items():
        if digest(source / name) != checksum or digest(checkout / name) != checksum:
            raise ValueError(f"prepared source snapshot changed: {name}")
    inputs = list(read_jsonl(source / spec["inputs"]))
    pilot = list(read_jsonl(source / spec["pilot_inputs"]))
    if len(inputs) != 1012 or digest(source / spec["inputs"]) != spec["inputs_sha256"]:
        raise ValueError("frozen test input changed")
    metrics = verify_results(run_dir, inputs, pilot)
    update("verified", examples=1012)
    paths = set(spec["files"])
    # Only completed research artifacts; no runtime logs, local paths or keys.
    for split in ("pilot", "full"):
        for path in (run_dir / split).rglob("*"):
            if path.is_file() and path.suffix in (".jsonl", ".json") and not path.name.startswith("PRIVATE_"):
                relative = path.relative_to(source)
                (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, checkout / relative)
                paths.add(str(relative))
    manifest = run_dir / "run_manifest.json"
    relative = manifest.relative_to(source)
    shutil.copyfile(manifest, checkout / relative)
    paths.add(str(relative))
    readme = checkout / "README.md"
    text = readme.read_text()
    for item in ("Generate real NLLB direct and pivot translations.",
                 "Score both routes with corpus BLEU and chrF."):
        text = text.replace(f"- [ ] {item}", f"- [x] {item}")
    readme.write_text(text, encoding="utf-8")
    summary = ("# Completed real NLLB baseline\n\n"
               "Both routes were generated on the same frozen 1,012 FLORES-200 devtest IDs.\n"
               "The checkpoint revision, four-beam settings, versions and row timestamps are recorded.\n\n"
               "| Route | Corpus BLEU | chrF2 |\n| --- | ---: | ---: |\n"
               + "".join(f"| {r['route']} | {r['bleu']:.2f} | {r['chrf']:.2f} |\n" for r in metrics)
               + "\nThe English pivot intermediate is saved. Metric signatures are in full/metrics.jsonl.\n"
               "Judge and error-audit inputs are prepared, but no judge decisions, human calibration,\n"
               "or Cohen's kappa results are claimed. Private A/B route keys remain local.\n"
               "The three-item dev pilot is a technical check, not a test-quality estimate.\n"
               "Older TR-to-EN and synthetic smoke results are separate experiments.\n")
    warnings = generation_warnings(list(read_jsonl(run_dir / "full/translations.jsonl")))
    summary += (f"\nLength-limit warnings: {len(warnings)} translation legs. These outputs remain in\n"
                "the scored corpus with identical decoding settings; no test items were dropped.\n"
                "See full/generation_warnings.jsonl for IDs. The run resumed after item 647\n"
                "because a model repetition initially triggered an overly strict stop condition.\n"
                "Earlier successfully saved rows passed that stop condition; their token counts\n"
                "were not recorded. Later rows include per-leg generation diagnostics.\n")
    report = checkout / run_dir.relative_to(source) / "README.md"
    report.write_text(summary, encoding="utf-8")
    paths.add(str(report.relative_to(checkout)))
    contribution = checkout / "contributions/BEYZA_ESER_2309111064.md"
    with contribution.open("a", encoding="utf-8") as stream:
        stream.write("\n## Completed North Azerbaijani → Turkish baseline\n\n"
                     "I generated and checked both four-beam NLLB routes for all 1,012 frozen test IDs,\n"
                     "saved the generated English pivot strings, and recomputed corpus BLEU/chrF.\n"
                     "The completed run and metric signatures are in results/p4/overnight_2026-12-13/.\n"
                     "Blinded judge and audit inputs are prepared; actual judgments and independent\n"
                     "bilingual calibration remain pending.\n")
    update("testing")
    subprocess.run([spec["python"], "-m", "pytest", "tests", "-q"], cwd=checkout,
                   env={**os.environ, "USE_TF": "0"}, check=True)
    git(checkout, "diff", "--check")
    git(checkout, "add", "--", *sorted(paths))
    staged = set(git(checkout, "diff", "--cached", "--name-only").splitlines())
    if not staged or staged - paths or any("PRIVATE_route_key" in name for name in staged):
        raise ValueError("unexpected staged paths or empty commit")
    git(checkout, "commit", "-m", "Complete Azerbaijani-Turkish NLLB route baseline and evaluation")
    update("integrating_main")
    git(checkout, "fetch", "origin", "main")
    # Integrate intervening team commits. A conflict aborts the publication.
    git(checkout, "rebase", "origin/main")
    subprocess.run([spec["python"], "-m", "pytest", "tests", "-q"], cwd=checkout,
                   env={**os.environ, "USE_TF": "0"}, check=True)
    git(checkout, "diff", "--check")
    update("pushing")
    git(checkout, "push", "origin", "HEAD:refs/heads/main")
    commit = git(checkout, "rev-parse", "HEAD")
    remote = git(checkout, "ls-remote", "origin", "refs/heads/main").split()[0]
    if remote != commit:
        raise ValueError("remote main did not match the pushed commit")
    update("published", commit=commit, branch="main",
           url=f"https://github.com/meltemcelik/judges-table/commit/{commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--status-copy", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    status = {"target_branch": "main", "pid": os.getpid()}

    def update(stage, **fields):
        status.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        atomic_json(args.status_copy, status)
        atomic_json(args.run_dir / "publication_status.json", status)

    try:
        update("waiting_for_inference")
        while True:
            state = json.loads((args.run_dir / "status.json").read_text())
            if state["stage"] == "completed":
                break
            if state["stage"] == "failed":
                raise ValueError(f"inference failed: {state.get('error')}")
            try:
                os.kill(state["pid"], 0)
            except ProcessLookupError:
                raise ValueError("inference process stopped before completion")
            time.sleep(30)
        publish(spec, args.run_dir, update)
    except BaseException as error:
        update("failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
