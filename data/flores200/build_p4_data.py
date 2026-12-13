"""Member 1 data additions for Project 4 (Azerbaijani <-> Turkish, FLORES-200).

The forward test set (azj_tur_devtest.jsonl), the pilot and the 100 calibration IDs were frozen by
src/eval/evaluate_routes.py before any model output and are not touched here. This script adds, from
the same FLORES-200 archive and with the same freeze function and ID scheme:

    tur_azj_devtest.jsonl      reverse direction test set (bonus "both directions"), same 1,012 IDs
    azj_tur_dev.jsonl          full dev set, forward    } used only for traps and any tuning,
    tur_azj_dev.jsonl          full dev set, reverse    } never for test results
    eng_devtest.jsonl          {"id", "english"}: the FLORES English sentence of every test ID, so the
                               generated pivot English can be checked against it (error localisation)
    traps_azj_tur.jsonl        traps on the Turkish reference of dev items (forward direction)
    traps_tur_azj.jsonl        traps on the Azerbaijani reference of dev items (reverse direction)
    traps_check.xlsx           every trap, for a manual check by the team before use
    p4_data_stats.json         counts and hashes (written last)

Each new .jsonl gets a .manifest.jsonl with the archive file hashes, like Beyza's inputs. Existing
files are never overwritten. The script first checks that the archive is the one the forward test set
was frozen from (same source and reference SHA-256).

Usage (from the repository root; downloads the official archive if --flores-dir is not given):
    python -m data.flores200.build_p4_data --flores-dir PATH/flores200_dataset
    python -m data.flores200.build_p4_data --download-to ../flores-cache
    # rebuild only the traps from the committed dev files (no archive needed; replaces the trap files)
    python -m data.flores200.build_p4_data --traps-only
"""
import argparse
import json
import tarfile
import urllib.request
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.eval.evaluate_routes import digest, freeze, save

from .traps import TRAP_FUNCS

HERE = Path(__file__).resolve().parent
TRAPS_PER_TYPE = 150
TRAP_TYPES = ("number", "negation", "antonym", "omission")
SEED = 20261213
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"


def download(cache):
    cache = Path(cache)
    root = cache / "flores200_dataset"
    if not root.exists():
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / "flores200_dataset.tar.gz"
        if not archive.exists():
            print(f"downloading {FLORES_URL}")
            urllib.request.urlretrieve(FLORES_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(cache)
    return root


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def lang_file(root, lang, split):
    return Path(root) / split / f"{lang}.{split}"


def check_same_archive(root, out):
    """The forward test set must come from these exact archive files."""
    manifest = read_jsonl(out / "azj_tur_devtest.jsonl.manifest.jsonl")[0]
    for key, lang in (("source_sha256", "azj_Latn"), ("reference_sha256", "tur_Latn")):
        actual = digest(lang_file(root, lang, "devtest"))
        if actual != manifest[key]:
            raise SystemExit(f"{lang}.devtest differs from the frozen test set ({actual[:12]} != {manifest[key][:12]})")


def freeze_file(root, src, tgt, split, path):
    if Path(path).exists():
        print(f"exists, kept: {path}")
        return read_jsonl(path)
    s, r = lang_file(root, src, split), lang_file(root, tgt, split)
    rows = freeze(s, r, split)
    save(path, rows)
    save(str(path) + ".manifest.jsonl", [{
        "split": split, "examples": len(rows), "source_lang": src, "reference_lang": tgt,
        "source_sha256": digest(s), "reference_sha256": digest(r), "inputs_sha256": digest(path),
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "note": "built by data/flores200/build_p4_data.py with src.eval.evaluate_routes.freeze"}])
    print(f"frozen: {path} ({len(rows)} rows)")
    return rows


def make_traps(dev_rows, direction, tgt_lang):
    pool, available = {t: [] for t in TRAP_TYPES}, Counter()
    for row in dev_rows:
        good = row["reference"]
        for t in TRAP_TYPES:
            bad = TRAP_FUNCS[t](good, tgt_lang, random.Random(f"{SEED}-{row['id']}-{t}"))
            if bad and " ".join(bad.split()) != good:
                available[t] += 1
                pool[t].append({"id": f"{row['id']}-{t}", "type": t, "item_id": row["id"], "direction": direction,
                                "source": row["source"], "good": good, "bad": " ".join(bad.split()),
                                "checked": False})
    traps = []
    for t in TRAP_TYPES:
        random.Random(f"{SEED}-{direction}-{t}").shuffle(pool[t])
        traps += sorted(pool[t][:TRAPS_PER_TYPE], key=lambda x: x["id"])
    return traps, dict(available)


def write_trap_check(traps_by_dir, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    yellow = PatternFill("solid", start_color="FFF2CC")
    wb = Workbook()
    info = wb.active
    info.title = "Instructions"
    for r, text in enumerate([
            "Manual check of the automatic traps (Member 1 data part).",
            "Each row copies a correct translation (good) and changes it with one rule (bad).",
            "meaning_changed: Y if bad says something different from good, N if it means the same.",
            "grammatical: Y if bad is a well-formed sentence in its language, N otherwise.",
            "Only traps with meaning_changed = Y are used as error ground truth; grammatical is reported.",
            "Edit only the yellow cells. Reviewer name:"], 1):
        info.cell(row=r, column=1, value=text).font = bold if r == 1 else font
    info.cell(row=6, column=2).fill = yellow
    info.column_dimensions["A"].width = 100
    info.column_dimensions["B"].width = 30
    for direction, traps in traps_by_dir.items():
        ws = wb.create_sheet(direction)
        ws.append(["id", "type", "source", "good", "bad", "meaning_changed", "grammatical", "note"])
        for c in ws[1]:
            c.font = bold
        for t in traps:
            ws.append([t["id"], t["type"], t["source"], t["good"], t["bad"], None, None, None])
        dv_ws = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
        ws.add_data_validation(dv_ws)
        dv_ws.add(f"F2:G{len(traps) + 1}")
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = font
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for c in row[5:8]:
                c.fill = yellow
        for col, w in zip("ABCDEFGH", (28, 10, 50, 50, 50, 10, 10, 30)):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "C2"
    wb.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores-dir", help="unpacked flores200_dataset folder")
    ap.add_argument("--download-to", help="download and unpack the official archive here")
    ap.add_argument("--traps-only", action="store_true",
                    help="rebuild traps, the check sheet and the stats from the committed dev files")
    ap.add_argument("--out", default=str(HERE))
    args, _ = ap.parse_known_args(argv)
    if args.traps_only:
        build_traps(Path(args.out), overwrite=True)
        return
    if not (args.flores_dir or args.download_to):
        raise SystemExit("give --flores-dir, --download-to or --traps-only")
    root = Path(args.flores_dir) if args.flores_dir else download(args.download_to)
    out = Path(args.out)

    check_same_archive(root, out)
    reverse_test = freeze_file(root, "tur_Latn", "azj_Latn", "devtest", out / "tur_azj_devtest.jsonl")
    forward_dev = freeze_file(root, "azj_Latn", "tur_Latn", "dev", out / "azj_tur_dev.jsonl")
    reverse_dev = freeze_file(root, "tur_Latn", "azj_Latn", "dev", out / "tur_azj_dev.jsonl")

    forward_test = read_jsonl(out / "azj_tur_devtest.jsonl")
    if [r["id"] for r in reverse_test] != [r["id"] for r in forward_test] or any(
            a["source"] != b["reference"] or a["reference"] != b["source"] for a, b in zip(reverse_test, forward_test)):
        raise SystemExit("reverse test set is not the exact mirror of the frozen forward test set")

    eng_path = out / "eng_devtest.jsonl"
    if not eng_path.exists():
        eng = lang_file(root, "eng_Latn", "devtest").read_text(encoding="utf-8").splitlines()
        save(eng_path, [{"id": r["id"], "english": e} for r, e in zip(forward_test, eng)])
        save(str(eng_path) + ".manifest.jsonl", [{"examples": len(eng), "english_sha256": digest(lang_file(root, "eng_Latn", "devtest")),
                                                  "inputs_sha256": digest(eng_path), "use": "pivot step-1 diagnosis only, never a judge input"}])

    build_traps(out, overwrite=False)


def build_traps(out, overwrite):
    forward_dev, reverse_dev = read_jsonl(out / "azj_tur_dev.jsonl"), read_jsonl(out / "tur_azj_dev.jsonl")
    stats = {"seed": SEED, "rules": "data/flores200/traps.py", "traps": {}}
    traps_by_dir = {}
    for direction, rows, lang in (("azj_tur", forward_dev, "tur_Latn"), ("tur_azj", reverse_dev, "azj_Latn")):
        path = out / f"traps_{direction}.jsonl"
        traps, available = make_traps(rows, direction, lang)
        if overwrite and path.exists():
            path.unlink()
        if not path.exists():
            save(path, traps)
        traps_by_dir[direction] = read_jsonl(path)
        stats["traps"][direction] = {"available": available, "written": dict(Counter(t["type"] for t in traps_by_dir[direction]))}
    check_path = out / "traps_check.xlsx"
    if overwrite and check_path.exists():
        check_path.unlink()
    if not check_path.exists():
        write_trap_check(traps_by_dir, check_path)
    stats["files"] = {p.name: digest(p) for p in sorted(out.glob("*.jsonl"))}
    (out / "p4_data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats["traps"], indent=1))


if __name__ == "__main__":
    main()
