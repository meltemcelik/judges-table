"""Frozen FLORES inputs, paired route metrics, and blinded judge packets."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluate_e1 import check_coverage, index_rows
from .prepare_e1_traps import read_jsonl

CHECKPOINT = "facebook/nllb-200-distilled-600M"
SETTINGS = {"num_beams": 4, "do_sample": False, "max_new_tokens": 256,
            "length_penalty": 1.0, "early_stopping": False}


def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(source, reference, split):
    sources = Path(source).read_text(encoding="utf-8").splitlines()
    refs = Path(reference).read_text(encoding="utf-8").splitlines()
    expected = {"dev": 997, "devtest": 1012}[split]
    if len(sources) != expected or len(refs) != expected:
        raise ValueError(f"{split} requires {expected} aligned rows in both files")
    if any(not text.strip() for text in [*sources, *refs]):
        raise ValueError("empty source/reference")
    return [{"id": f"flores200-{split}-{i:04d}", "source": src, "reference": ref}
            for i, (src, ref) in enumerate(zip(sources, refs), 1)]


def validate(inputs, outputs):
    expected, actual = index_rows(inputs, "frozen inputs"), index_rows(outputs, "outputs")
    if not expected:
        raise ValueError("empty evaluation set")
    check_coverage(actual, expected, "route outputs")
    for ident, row in actual.items():
        for field in ("source", "reference"):
            if row[field] != expected[ident][field]:
                raise ValueError(f"{ident}: {field} mismatch")
        for field in ("direct", "pivot_en", "pivot"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{ident}: empty or invalid {field}")
        if row.get("output_kind") not in ("nllb", "synthetic_fixture"):
            raise ValueError(f"{ident}: explicit output_kind required")
    if len({r["output_kind"] for r in outputs}) != 1:
        raise ValueError("cannot mix real and synthetic outputs")
    return [actual[ident] for ident in expected]


def score(inputs, outputs):
    from sacrebleu.metrics import BLEU, CHRF

    rows = validate(inputs, outputs)
    refs = [[r["reference"] for r in rows]]
    result = []
    for route in ("direct", "pivot"):
        bleu, chrf = BLEU(), CHRF()
        hypotheses = [r[route] for r in rows]
        result.append({"route": route, "examples": len(rows),
                       "output_kind": rows[0]["output_kind"],
                       "bleu": bleu.corpus_score(hypotheses, refs).score,
                       "chrf": chrf.corpus_score(hypotheses, refs).score,
                       "bleu_signature": str(bleu.get_signature()),
                       "chrf_signature": str(chrf.get_signature())})
    return result


def blind(inputs, outputs, seed=20261212):
    rows = validate(inputs, outputs)
    packets = {1: [], 2: [], 3: []}
    keys = []
    for row in rows:
        swapped = hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()[0] % 2
        order = ("pivot", "direct") if swapped else ("direct", "pivot")
        for round_id in (1, 2, 3):
            a, b = order[::-1] if round_id == 2 else order
            packet = {"id": row["id"], "round": round_id, "source": row["source"],
                      "A": row[a], "B": row[b],
                      "instruction": "Compare meaning preservation and Turkish fluency. Return A, B, tie, or review (low confidence), with a short reason."}
            if round_id == 3:
                packet["reference"] = row["reference"]
            packets[round_id].append(packet)
            keys.append({"id": row["id"], "round": round_id, "A": a, "B": b})
    return packets, keys


def compare(keys, first, second):
    """Compare route decisions after reversing positions; review is unresolved."""
    mapped = []
    for round_id, decisions in ((1, first), (2, second)):
        key = index_rows([r for r in keys if r["round"] == round_id], "key")
        answers = index_rows(decisions, "decisions")
        check_coverage(answers, key, f"round {round_id}")
        values = {}
        for ident, row in answers.items():
            choice = row["choice"]
            if row.get("round") != round_id or choice not in ("A", "B", "tie", "review"):
                raise ValueError(f"{ident}: invalid round/choice")
            values[ident] = key[ident].get(choice, choice)
        mapped.append(values)
    check_coverage(mapped[1], mapped[0], "rounds")
    resolved = [i for i in mapped[0] if "review" not in (mapped[0][i], mapped[1][i])]
    return {"examples": len(mapped[0]), "resolved": len(resolved),
            "consistent": sum(mapped[0][i] == mapped[1][i] for i in resolved),
            "review_ids": [i for i in mapped[0] if i not in resolved],
            "conflict_ids": [i for i in resolved if mapped[0][i] != mapped[1][i]]}


def pending_inputs(inputs, completed, revision, device):
    """Resume only rows from this exact input, checkpoint and decoding setup."""
    expected = index_rows(inputs, "inputs")
    actual = index_rows(completed, "completed")
    if actual.keys() - expected.keys():
        raise ValueError("resume has unexpected IDs")
    if completed:
        validate([expected[i] for i in actual], completed)
    for row in completed:
        if (row["output_kind"] != "nllb" or row.get("checkpoint") != CHECKPOINT
                or row.get("revision") != revision or row.get("device") != device
                or row.get("settings") != SETTINGS or row.get("seed") != 20261212):
            raise ValueError(f"{row['id']}: incompatible resume provenance")
    return [row for row in inputs if row["id"] not in actual]


def audit_packets(inputs, outputs):
    """Prepare error-audit requests without labels, reference, or pivot English."""
    packets, keys = blind(inputs, outputs)
    return [{"id": row["id"], "candidate": label, "source": row["source"],
             "translation": row[label],
             "instruction": "Audit this North Azerbaijani to Turkish translation against the source. Check negation, conditions, quantities, entities, semantic roles, tense and omissions. Report each as preserved, changed, or uncertain with source/translation evidence. Use review for uncertainty; do not invent calibrated probabilities."}
            for row in packets[1] for label in ("A", "B")], keys


def generation_warnings(outputs):
    """Keep capped model outputs in the corpus and flag them for error review."""
    return [{"id": row["id"], "leg": leg,
             "affected_route": "direct" if leg == "direct" else "pivot",
             "warning": "length_cap_reached", **details}
            for row in outputs
            for leg, details in row.get("generation_diagnostics", {}).items()
            if details.get("hit_length_cap")]


def generate(inputs, revision, device):
    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    checkpoint = CHECKPOINT
    torch.manual_seed(20261212)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, src_lang="azj_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, revision=revision).to(device).eval()
    settings = dict(SETTINGS)

    def translate(text, source, target):
        tokenizer.src_lang = source
        encoded = tokenizer(text, return_tensors="pt", truncation=False).to(device)
        if encoded["input_ids"].shape[1] > 512:
            raise ValueError("input exceeds 512 tokens; refusing silent truncation")
        target_id = tokenizer.convert_tokens_to_ids(target)
        if target_id is None or target_id == tokenizer.unk_token_id:
            raise ValueError(f"missing target language token: {target}")
        with torch.inference_mode():
            tokens = model.generate(**encoded, forced_bos_token_id=target_id, **settings)
        # A capped/repeating output is a model error to measure, not a reason
        # to remove an item or change decoding for only one translation.
        diagnostics = {"input_tokens": encoded["input_ids"].shape[1],
                       "output_tokens": tokens.shape[1],
                       "hit_length_cap": tokens.shape[1] >= settings["max_new_tokens"] + 1}
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0], diagnostics

    for row in inputs:
        direct, direct_diagnostics = translate(row["source"], "azj_Latn", "tur_Latn")
        english, english_diagnostics = translate(row["source"], "azj_Latn", "eng_Latn")
        pivot, pivot_diagnostics = translate(english, "eng_Latn", "tur_Latn")
        yield {**row, "direct": direct, "pivot_en": english, "pivot": pivot,
               "output_kind": "nllb", "checkpoint": checkpoint, "revision": revision,
               "settings": settings, "seed": 20261212, "device": device,
               "source_lang": "azj_Latn", "target_lang": "tur_Latn", "pivot_lang": "eng_Latn",
               "generation_diagnostics": {"direct": direct_diagnostics,
                                          "pivot_en": english_diagnostics,
                                          "pivot": pivot_diagnostics},
               "torch": torch.__version__, "transformers": transformers.__version__,
               "generated_at": datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--reference", type=Path, required=True)
    prep.add_argument("--split", choices=("dev", "devtest"), required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--revision", required=True, help="Immutable 40-character checkpoint SHA")
    gen.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    consistency = commands.add_parser("compare")
    consistency.add_argument("--key", type=Path, required=True)
    consistency.add_argument("--first", type=Path, required=True)
    consistency.add_argument("--second", type=Path, required=True)
    for name in ("score", "blind"):
        command = commands.add_parser(name)
        command.add_argument("--translations", type=Path, required=True)
    for name in ("generate", "score", "blind"):
        commands.choices[name].add_argument("--inputs", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        save(args.output, [compare(list(read_jsonl(args.key)), list(read_jsonl(args.first)),
                                  list(read_jsonl(args.second)))])
    elif args.command == "freeze":
        rows = freeze(args.source, args.reference, args.split)
        save(args.output, rows)
        save(str(args.output) + ".manifest.jsonl", [{"split": args.split, "examples": len(rows),
             "source_sha256": digest(args.source), "reference_sha256": digest(args.reference),
             "inputs_sha256": digest(args.output), "frozen_at": datetime.now(timezone.utc).isoformat()}])
    else:
        inputs = list(read_jsonl(args.inputs))
        if args.command == "generate":
            if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
                parser.error("revision must be an immutable checkpoint SHA")
            save(args.output, generate(inputs, args.revision, args.device))
        else:
            outputs = list(read_jsonl(args.translations))
            if args.command == "score":
                save(args.output, score(inputs, outputs))
            else:
                packets, keys = blind(inputs, outputs)
                args.output.mkdir(parents=True, exist_ok=False)
                for round_id, rows in packets.items():
                    save(args.output / f"round{round_id}.jsonl", rows)
                save(args.output / "PRIVATE_route_key.jsonl", keys)


if __name__ == "__main__":
    main()
