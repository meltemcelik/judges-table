"""Prepare E1 trap requests and measure the original first-beam baseline."""

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_traps(candidate_rows, traps):
    """Keep beam order and append any missing reference and trap translations."""
    beams = {}
    for row in candidate_rows:
        source_id = row["id"]
        if source_id in beams:
            raise ValueError(f"Duplicate candidate source ID: {source_id}")
        beams[source_id] = row

    requests = []
    answer_key = []
    seen_traps = set()
    for trap in traps:
        trap_id = trap["id"]
        if trap_id in seen_traps:
            raise ValueError(f"Duplicate trap ID: {trap_id}")
        seen_traps.add(trap_id)

        source_id = trap["group_id"]
        beam = beams.get(source_id)
        if beam is None:
            raise ValueError(f"{trap_id}: no beam candidates for {source_id}")
        if beam["tr"] != trap["tr"]:
            raise ValueError(f"{trap_id}: source text differs from beam record {source_id}")

        original = beam["candidates"]
        good, bad = trap["good"], trap["bad"]
        if not original or not good.strip() or not bad.strip() or good == bad:
            raise ValueError(f"{trap_id}: invalid beam or invalid good/bad pair")
        candidates = list(dict.fromkeys([*original, good, bad]))
        request_id = f"e1-{len(requests) + 1:06d}"
        requests.append({"id": request_id, "tr": beam["tr"], "candidates": candidates})
        answer_key.append({
            "id": request_id,
            "trap_id": trap_id,
            "group_id": source_id,
            "type": trap["type"],
            "fluent": trap.get("fluent"),
            "good_index": candidates.index(good),
            "bad_index": candidates.index(bad),
            "bad_in_original_beam": bad in original,
            "first_beam_index": 0,
        })
    return requests, answer_key


def evaluation_groups(rows):
    groups = {"all": defaultdict(list), "fluent": defaultdict(list)}
    for subset in groups.values():
        subset["all"] = []
    for row in rows:
        subsets = ("all", "fluent") if row["fluent"] is True else ("all",)
        for subset in subsets:
            groups[subset]["all"].append(row)
            groups[subset][row["type"]].append(row)
    for subset, by_type in groups.items():
        for error_type in sorted(by_type, key=lambda name: (name != "all", name)):
            yield subset, error_type, by_type[error_type]


def summarize_first_beam(answer_key):
    for subset, error_type, rows in evaluation_groups(answer_key):
        selected = sum(row["first_beam_index"] == row["bad_index"] for row in rows)
        yield {
            "method": "first_beam",
            "subset": subset,
            "error_type": error_type,
            "examples": len(rows),
            "bad_in_original_beam": sum(row["bad_in_original_beam"] for row in rows),
            "trap_selected": selected,
            "trap_selection_rate": f"{selected / len(rows):.6f}" if rows else "",
        }


def normalize_text(text):
    without_punctuation = "".join(
        char for char in text if not unicodedata.category(char).startswith("P")
    )
    return " ".join(unicodedata.normalize("NFC", without_punctuation).casefold().split())


def summarize_text_matches(requests, answer_key):
    """Report text matches separately from the experiment's candidate-ID metric."""
    texts = {request["id"]: request["candidates"] for request in requests}
    for comparison, normalize in (("exact", str), ("normalized", normalize_text)):
        for subset, error_type, rows in evaluation_groups(answer_key):
            counts = Counter()
            for row in rows:
                candidates = texts[row["id"]]
                selected, good, bad = (
                    normalize(candidates[row[position]])
                    for position in ("first_beam_index", "good_index", "bad_index")
                )
                if good == bad:
                    counts["label_collisions"] += 1
                matches = (selected == good, selected == bad)
                outcome = {(True, True): "both", (True, False): "good",
                           (False, True): "bad", (False, False): "neither"}
                counts[outcome[matches]] += 1
            yield {
                "comparison": comparison,
                "subset": subset,
                "error_type": error_type,
                "examples": len(rows),
                "good_only": counts["good"],
                "bad_only": counts["bad"],
                "both": counts["both"],
                "neither": counts["neither"],
                "label_collisions": counts["label_collisions"],
            }


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("data/tatoeba/candidates.jsonl"))
    parser.add_argument("--traps", type=Path, default=Path("data/tatoeba/traps.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    requests, answer_key = prepare_traps(read_jsonl(args.candidates), read_jsonl(args.traps))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "e1_trap_requests.jsonl", requests)
    write_jsonl(args.output_dir / "e1_trap_answer_key.jsonl", answer_key)
    write_csv(args.output_dir / "e1_first_beam_trap_rate.csv", summarize_first_beam(answer_key))
    write_csv(
        args.output_dir / "e1_first_beam_text_matches.csv",
        summarize_text_matches(requests, answer_key),
    )


if __name__ == "__main__":
    main()
