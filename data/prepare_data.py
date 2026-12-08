#!/usr/bin/env python3
"""
Hakem Masasi - data preparation script

Input : OPUS Tatoeba v2026-07-08, en-tr, Moses format
        Tatoeba.en-tr.tr and Tatoeba.en-tr.en (line-aligned)
Output: written to --out
        train.tsv, dev.tsv, test.tsv  -> group_id \t tr \t en
        test_refs.jsonl               -> {"id", "tr", "refs": [all English references]}
        traps.jsonl                   -> {"id", "type", "group_id", "tr", "good", "bad", "refs"}
                                         (+ "ppl_ratio", "fluent" with --fluency)
        traps_sample.tsv              -> 10 examples per trap type for manual review
        stats.json                    -> counts for the report
        DATA_CARD.md                  -> data section for the README, built from stats.json

Usage (Colab):
    !python prepare_data.py --tr Tatoeba.en-tr.tr --en Tatoeba.en-tr.en --out data/tatoeba --fluency

Dependencies: Python 3.8+ standard library only.
--fluency additionally needs torch and transformers (both preinstalled on Colab).
"""
import argparse
import hashlib
import json
import math
import random
import sys
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
MAX_TOKENS = 30                        # max tokens on either side
MAX_RATIO = 3.0                        # max long/short token ratio
TR_ONLY_CHARS = set("çğıöşüÇĞİÖŞÜ")    # drop the pair if these appear on the English side
TRAP_TYPES = ["negation", "antonym", "number", "role", "time", "omission"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def clean_ws(s):
    return " ".join(s.split())


def norm(s):
    """Grouping key: ignore case, punctuation and whitespace differences."""
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def match_case(src, repl):
    """Keep the capitalisation of the word being replaced."""
    if len(src) > 1 and src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def split_of(key, seed, fracs):
    """Deterministically assign a group key to train/dev/test."""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    x = int(h[:15], 16) / float(16 ** 15)
    if x < fracs[0]:
        return "train"
    if x < fracs[0] + fracs[1]:
        return "dev"
    return "test"


# --------------------------------------------------------------------------
# 1) Loading and cleaning
# --------------------------------------------------------------------------
def read_lines(path):
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def load_and_clean(tr_path, en_path):
    tr_lines, en_lines = read_lines(tr_path), read_lines(en_path)
    if len(tr_lines) != len(en_lines):
        raise SystemExit(
            f"Line counts do not match: tr={len(tr_lines)} en={len(en_lines)}. "
            "Make sure both files come from the same zip."
        )
    removed = Counter()
    seen, pairs = set(), []
    for tr, en in zip(tr_lines, en_lines):
        tr, en = clean_ws(tr), clean_ws(en)
        if not tr or not en:
            removed["empty_line"] += 1
            continue
        nt, ne = len(tr.split()), len(en.split())
        if nt > MAX_TOKENS or ne > MAX_TOKENS:
            removed["too_long"] += 1
            continue
        if max(nt, ne) / max(1, min(nt, ne)) > MAX_RATIO:
            removed["length_ratio"] += 1
            continue
        if any(c in TR_ONLY_CHARS for c in en):
            removed["turkish_chars_in_english"] += 1
            continue
        if (tr, en) in seen:
            removed["exact_duplicate"] += 1
            continue
        seen.add((tr, en))
        pairs.append((tr, en))
    return len(tr_lines), pairs, removed


# --------------------------------------------------------------------------
# 2) Grouped split: every pair sharing the same (normalised) Turkish sentence
#    goes to the same split, so test sources are never seen in training.
# --------------------------------------------------------------------------
def grouped_split(pairs, seed, fracs):
    groups = defaultdict(list)
    for tr, en in pairs:
        groups[norm(tr)].append((tr, en))
    keys = sorted(groups)
    gid = {k: f"g{i:06d}" for i, k in enumerate(keys)}
    out = {"train": [], "dev": [], "test": []}
    for k in keys:
        part = split_of(k, seed, fracs)
        for tr, en in groups[k]:
            out[part].append((gid[k], tr, en))
    return out, groups, gid


# --------------------------------------------------------------------------
# 3) Trap generators: inject exactly one meaning error into a correct
#    English translation. Return None when the rule does not apply.
# --------------------------------------------------------------------------
NEG_STEMS = {
    "don": "do", "doesn": "does", "didn": "did", "isn": "is", "aren": "are",
    "wasn": "was", "weren": "were", "won": "will", "can": "can",
    "couldn": "could", "shouldn": "should", "wouldn": "would",
    "haven": "have", "hasn": "has", "hadn": "had", "mustn": "must",
}
RE_NEG_CONTR = re.compile(r"\b(" + "|".join(NEG_STEMS) + r")['’]t\b", re.I)
RE_CANNOT = re.compile(r"\bcannot\b", re.I)
RE_NOT_AFTER_AUX = re.compile(
    r"\b(is|are|was|were|am|will|can|could|should|would|must|do|does|did|has|have|had) not\b",
    re.I,
)
# (?!['’]) skips contractions such as "must've" / "should've"
RE_AUX = re.compile(r"\b(is|are|was|were|am|will|can|could|should|would|must)\b(?!['’])(?! not\b)", re.I)
# Negative-polarity items: removing the negation would leave them ungrammatical
# ("doesn't have to work anymore" -> "does have to work anymore")
RE_NPI = re.compile(r"\b(anymore|any more|yet|either|at all|any|anything|anyone|anybody|anywhere|ever)\b", re.I)
RE_PRON_CONTR = re.compile(
    r"\b(I['’]m|(?:you|we|they)['’]re|(?:he|she|it|that|there)['’]s|"
    r"(?:I|you|we|they|he|she|it)['’]ll)\b(?! not\b)",
    re.I,
)
NEGATIVE_WORDS = {"no", "never", "nothing", "nobody", "none", "neither"}


def trap_negation(s):
    # First remove an existing negation (negative -> positive)
    has_npi = bool(RE_NPI.search(s))
    if has_npi and (RE_NEG_CONTR.search(s) or RE_CANNOT.search(s) or RE_NOT_AFTER_AUX.search(s)):
        return None
    m = RE_NEG_CONTR.search(s)
    if m:
        pos = match_case(m.group(1), NEG_STEMS[m.group(1).lower()])
        return s[: m.start()] + pos + s[m.end():]
    m = RE_CANNOT.search(s)
    if m:
        return s[: m.start()] + match_case(m.group(0), "can") + s[m.end():]
    m = RE_NOT_AFTER_AUX.search(s)
    if m:
        return s[: m.start()] + m.group(1) + s[m.end():]
    # Otherwise add a negation (positive -> negative); leave questions alone
    if s.rstrip().endswith("?"):
        return None
    m = RE_PRON_CONTR.search(s)
    if m:
        return s[: m.end()] + " not" + s[m.end():]
    m = RE_AUX.search(s)
    if m and m.start() > 0:
        following = s[m.end():].split()
        # Avoid double negation such as "There is not no milk"
        if following and following[0].lower().strip(".,!") in NEGATIVE_WORDS:
            return None
        if m.group(1).lower() == "can":
            return s[: m.start()] + match_case(m.group(1), "cannot") + s[m.end():]
        return s[: m.end()] + " not" + s[m.end():]
    return None


ANTONYM_PAIRS = [
    ("open", "closed"), ("big", "small"), ("hot", "cold"), ("early", "late"),
    ("happy", "sad"), ("easy", "difficult"), ("cheap", "expensive"),
    ("long", "short"), ("love", "hate"), ("loves", "hates"), ("loved", "hated"),
    ("buy", "sell"), ("bought", "sold"), ("win", "lose"),
    ("remember", "forget"), ("remembered", "forgot"), ("before", "after"),
    ("more", "less"), ("rich", "poor"), ("fast", "slow"), ("full", "empty"),
    ("clean", "dirty"), ("strong", "weak"), ("true", "false"),
    ("always", "never"), ("possible", "impossible"), ("safe", "dangerous"),
    ("agree", "disagree"), ("agreed", "disagreed"), ("started", "stopped"),
    ("increase", "decrease"), ("cried", "laughed"), ("asleep", "awake"),
]
# One-way swaps: the reverse direction is ambiguous or unnatural
# ("left" can mean "left behind"; "refused to eat" -> "accepted to eat" is unnatural)
ANTONYMS_ONE_WAY = [
    ("first", "last"), ("heavy", "light"), ("tall", "short"), ("arrived", "left"),
    ("accept", "refuse"), ("accepted", "refused"),
]
ANTONYMS = {}
for a, b in ANTONYM_PAIRS:
    ANTONYMS[a], ANTONYMS[b] = b, a
for a, b in ANTONYMS_ONE_WAY:
    ANTONYMS.setdefault(a, b)
RE_ANTONYM = re.compile(r"\b(" + "|".join(sorted(ANTONYMS, key=len, reverse=True)) + r")\b", re.I)
BUY_SELL = {"buy", "bought", "sell", "sold"}


def _antonym_ok(word, before, after):
    """Skip swaps that would produce unnatural English."""
    nxt = after.split()[0].lower().strip(".,!?") if after.split() else ""
    prev = before.split()[-1].lower() if before.split() else ""
    if word == "long" and (nxt in {"before", "after", "ago", "as", "time"} or prev in {"how", "as", "so", "too"}):
        return False
    if word in BUY_SELL and re.search(r"\b(from|to)\b", after, re.I):
        return False            # "bought X from Mary" -> "sold X from Mary"
    if word in {"before", "after"} and nxt in {"long"}:
        return False
    return True


def trap_antonym(s):
    for m in RE_ANTONYM.finditer(s):
        word = m.group(1).lower()
        if not _antonym_ok(word, s[: m.start()], s[m.end():]):
            continue
        rep = match_case(m.group(1), ANTONYMS[word])
        return s[: m.start()] + rep + s[m.end():]
    return None


NUM_WORDS = {
    "two": "three", "three": "four", "four": "five", "five": "six", "six": "seven",
    "seven": "eight", "eight": "nine", "nine": "ten", "ten": "eleven",
    "eleven": "twelve", "twelve": "eleven", "twenty": "thirty", "thirty": "forty",
    "forty": "fifty", "fifty": "sixty", "sixty": "seventy", "hundred": "thousand",
    "thousand": "hundred", "twice": "three times",
}
RE_DIGITS = re.compile(r"(?<![\d.,:])\b([1-9]\d{0,3})\b(?![.,]\d)")
RE_NUM_WORD = re.compile(r"\b(" + "|".join(NUM_WORDS) + r")\b", re.I)


def trap_number(s):
    m = RE_DIGITS.search(s)
    if m:
        return s[: m.start()] + str(int(m.group(1)) + 1) + s[m.end():]
    m = RE_NUM_WORD.search(s)
    if m:
        rep = match_case(m.group(1), NUM_WORDS[m.group(1).lower()])
        return s[: m.start()] + rep + s[m.end():]
    return None


SUBJ2OBJ = {"I": "me", "He": "him", "She": "her", "We": "us", "They": "them"}
OBJ2SUBJ = {v: k for k, v in SUBJ2OBJ.items()}
NOT_A_NAME = {
    "It", "This", "That", "There", "What", "Who", "Why", "How", "Where", "When",
    "Do", "Does", "Did", "Is", "Are", "Was", "Were", "You", "Let", "Please",
    "Here", "Everyone", "Nobody", "Someone", "Everybody", "Somebody", "No",
}
IRREG_PAST = {
    "saw", "met", "told", "hit", "found", "knew", "beat", "caught", "taught",
    "paid", "forgot", "forgave", "bit", "fought", "heard", "hurt", "kept",
    "lost", "sent", "shot", "understood", "woke", "drove", "led", "fed", "held",
    "bought", "brought", "chose", "left", "fired", "slapped", "kissed",
}
# "<Subject> <verb> [prep] <Object> [rest]."  e.g. "Tom told Mary the truth.", "I talked to him."
RE_ROLE = re.compile(
    r"^(?P<s>[A-Z][a-z]+|I)\s+(?P<v>[a-z]+)\s+(?:(?P<prep>to|at|with|for|about)\s+)?"
    r"(?P<o>[A-Z][a-z]+|me|him|her|us|them)(?P<rest>(?:\s[^\n]*)?[.!])$"
)
NOT_A_VERB = {
    "is", "are", "was", "were", "am", "will", "would", "can", "could", "should",
    "must", "may", "might", "has", "have", "had", "do", "does", "did",
    "and", "or", "nor", "but", "than", "says", "said", "thinks", "thought",
}


FINITE_STARTS = {
    "was", "were", "is", "are", "am", "had", "has", "have", "would", "will",
    "can", "could", "should", "did", "does", "do", "might", "may", "must",
    "didn't", "doesn't", "don't", "wasn't", "isn't", "wouldn't", "couldn't",
}


def _is_3sg(subject):
    return subject not in {"I", "We", "They"}


def trap_role(s):
    m = RE_ROLE.match(s.strip())
    if not m:
        return None
    subj, verb, prep, obj, rest = (m.group("s"), m.group("v"), m.group("prep"),
                                   m.group("o"), m.group("rest"))
    if subj in NOT_A_NAME or obj in NOT_A_NAME or verb in NOT_A_VERB:
        return None
    # "Tom kissed her hand." -> here "her" is possessive, not an object
    if obj == "her" and rest.strip() not in {".", "!"}:
        return None
    new_subj = OBJ2SUBJ.get(obj, obj)
    new_obj = SUBJ2OBJ.get(subj, subj)
    if new_subj == subj or new_subj.lower() == new_obj.lower():
        return None
    # "I heard Tom was in Australia": Tom is the subject of a clause, so swapping
    # would give "Tom heard me was ..." -> skip when an object pronoun would land there
    rest_words = rest.split()
    first_rest = rest_words[0].lower().strip(".,!") if rest_words else ""
    if new_obj in OBJ2SUBJ and (first_rest in FINITE_STARTS or first_rest.endswith("ed")):
        return None
    is_past = verb.endswith("ed") or verb in IRREG_PAST
    if not is_past:
        # Present tense: keep subject-verb agreement intact
        verb_3sg = verb.endswith("s")
        if verb_3sg != _is_3sg(new_subj) or _is_3sg(subj) != verb_3sg:
            return None
    middle = f"{prep} " if prep else ""
    return f"{new_subj} {verb} {middle}{new_obj}{rest}"


TIME_SWAPS = [
    ("last week", "next week"), ("last month", "next month"),
    ("last year", "next year"), ("yesterday", "tomorrow"),
    ("last night", "tomorrow night"),
]
TIME_MAP = {}
for a, b in TIME_SWAPS:
    TIME_MAP[a] = b
    TIME_MAP.setdefault(b, a)
RE_TIME = re.compile(r"\b(" + "|".join(sorted(TIME_MAP, key=len, reverse=True)) + r")\b", re.I)


def trap_time(s):
    m = RE_TIME.search(s)
    if not m:
        return None
    rep = match_case(m.group(1), TIME_MAP[m.group(1).lower()])
    return s[: m.start()] + rep + s[m.end():]


ADJ_DROP = {
    "big", "small", "little", "new", "old", "young", "red", "blue", "green",
    "black", "white", "yellow", "beautiful", "pretty", "nice", "good", "bad",
    "long", "short", "tall", "expensive", "cheap", "hot", "cold", "important",
    "interesting", "difficult", "easy", "favorite", "best", "first", "last",
}
DETERMINERS = {
    "a", "an", "the", "my", "your", "his", "her", "our", "their", "this",
    "that", "these", "those", "some", "its",
}
RE_ONLY = re.compile(r"\bonly\s+", re.I)
VOWEL_START = re.compile(r"^[aeiouAEIOU]")


def trap_omission(s):
    toks = s.split(" ")
    for i in range(1, len(toks) - 1):
        word = re.sub(r"\W", "", toks[i]).lower()
        if word in ADJ_DROP and toks[i - 1].lower() in DETERMINERS and toks[i].lower() == word:
            nxt = toks[i + 1]
            if not re.match(r"^[A-Za-z]", nxt):
                continue
            nxt_l = nxt.lower().strip(".,!?")
            # "a little bit" -> "a bit" keeps the meaning; "a little harder" -> "a harder" breaks grammar
            if word == "little" and (nxt_l in {"bit", "more", "less", "better", "worse"} or nxt_l.endswith("er")):
                continue
            # "last night" / "first time" are time expressions, not adjectives to drop
            if word in {"last", "first"} and nxt_l in {"night", "week", "month", "year", "time", "day"}:
                continue
            new = toks[:i] + toks[i + 1:]
            art = new[i - 1].lower()
            # Fix the article after dropping the adjective: "an old car" -> "a car"
            if art == "a" and VOWEL_START.match(nxt):
                new[i - 1] = match_case(new[i - 1], "an")
            elif art == "an" and not VOWEL_START.match(nxt):
                new[i - 1] = match_case(new[i - 1], "a")
            return " ".join(new)
    m = RE_ONLY.search(s)
    if m and m.start() > 0:
        return s[: m.start()] + s[m.end():]
    return None


TRAP_FUNCS = {
    "negation": trap_negation,
    "antonym": trap_antonym,
    "number": trap_number,
    "role": trap_role,
    "time": trap_time,
    "omission": trap_omission,
}


def make_traps(test_groups, per_type, seed):
    """test_groups: [(id, tr, refs)] -> at most per_type traps of each type."""
    pool = defaultdict(list)
    for gid, tr, refs in test_groups:
        good = refs[0]
        ref_norms = {norm(r) for r in refs}
        for ttype, fn in TRAP_FUNCS.items():
            bad = fn(good)
            # Skip if nothing changed or the "bad" sentence is actually another valid reference
            if not bad or bad == good or norm(bad) in ref_norms:
                continue
            pool[ttype].append({"group_id": gid, "type": ttype, "tr": tr,
                                "good": good, "bad": bad, "refs": refs})
    rng = random.Random(seed)
    traps, available = [], {}
    for ttype in TRAP_TYPES:
        items = pool.get(ttype, [])
        available[ttype] = len(items)
        rng.shuffle(items)
        for i, it in enumerate(items[:per_type]):
            it["id"] = f"trap-{ttype}-{i:04d}"
            traps.append(it)
    return traps, available


# --------------------------------------------------------------------------
# 4) Optional fluency tag: is the trap as natural as the correct sentence?
#    A trap that is much less fluent can be caught without understanding meaning,
#    so results are reported on all traps and on fluent traps only.
# --------------------------------------------------------------------------
def gpt2_nll(sentences, model_name="gpt2", batch_size=32):
    """Mean per-token negative log-likelihood of each sentence under a causal LM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    scores = []
    for i in range(0, len(sentences), batch_size):
        batch = [tok.bos_token + s for s in sentences[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        labels = enc.input_ids[:, 1:]
        mask = enc.attention_mask[:, 1:].float()
        token_nll = torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2), labels, reduction="none")
        scores.extend(((token_nll * mask).sum(1) / mask.sum(1)).tolist())
    return scores


def add_fluency(traps, scorer, threshold):
    """Adds ppl_ratio (bad vs good perplexity) and fluent (ratio <= threshold) to each trap."""
    sentences = sorted({t["good"] for t in traps} | {t["bad"] for t in traps})
    nll = dict(zip(sentences, scorer(sentences)))
    for t in traps:
        ratio = math.exp(nll[t["bad"]] - nll[t["good"]])
        t["ppl_ratio"] = round(ratio, 3)
        t["fluent"] = ratio <= threshold


# --------------------------------------------------------------------------
# 5) Data card (README section), generated from the actual numbers
# --------------------------------------------------------------------------
TRAP_RULES = {
    "negation": "add or remove a negation on an auxiliary verb (will -> will not, don't -> do)",
    "antonym": "replace one word with its antonym from a fixed list (open -> closed)",
    "number": "change a digit or number word (two -> three, 1990 -> 1991)",
    "role": "swap subject and object (Tom called Mary -> Mary called Tom)",
    "time": "swap a time expression (yesterday <-> tomorrow, last week <-> next week)",
    "omission": "drop an adjective or 'only' (a small village -> a village)",
}


def write_data_card(path, stats, cmd):
    s = stats
    removed = s["removed"]
    lines = [
        "# Data card: Tatoeba Turkish→English",
        "",
        f"**Source.** {s['version']}, downloaded from https://opus.nlpl.eu/. "
        "See the LICENSE file shipped with the download for licence terms.",
        "",
        "**Direction.** Turkish (source) → English (target). The single dataset is used for "
        "training, testing and the trap set; no manual annotation is required.",
        "",
        "## Cleaning",
        "",
        f"- Raw pairs: {s['raw_pairs']:,}",
        f"- Removed: {sum(removed.values()):,} "
        + "(" + ", ".join(f"{k}: {v:,}" for k, v in removed.items()) + ")",
        f"- Rules: empty lines dropped; more than {MAX_TOKENS} tokens on either side dropped; "
        f"long/short token ratio above {MAX_RATIO} dropped; Turkish-only letters on the English "
        "side dropped; exact duplicate pairs dropped.",
        f"- Kept pairs: {s['kept_pairs']:,}",
        "",
        "## Grouped split",
        "",
        "Pairs whose Turkish sentences are identical after lower-casing and removing punctuation "
        "form one group, together with all their English translations. Each group is assigned to "
        f"one split by a seeded hash (seed {s['seed']}), so no test source appears in training.",
        "",
        "| Split | Pairs | Groups (unique sources) |",
        "| --- | ---: | ---: |",
    ]
    for k in ("train", "dev", "test"):
        lines.append(f"| {k} | {s['split_pairs'][k]:,} | {s['split_groups'][k]:,} |")
    lines += [
        "",
        f"The test set has {s['test_sources']:,} unique Turkish sources; "
        f"{s['multi_ref_sources']:,} of them have more than one English reference "
        "(see `test_refs.jsonl`).",
        "",
        "## Trap set",
        "",
        "Each trap pairs a correct English reference (`good`) with a copy containing exactly one "
        "meaning error (`bad`). A trap is discarded if the rule does not apply or if `bad` matches "
        "another valid reference of the same source.",
        "",
    ]
    has_fluency = "traps_fluent" in s
    header = "| Type | Rule | Available | Written |" + (" Fluent |" if has_fluency else "")
    sep = "| --- | --- | ---: | ---: |" + (" ---: |" if has_fluency else "")
    lines += [header, sep]
    for t in TRAP_TYPES:
        row = (f"| {t} | {TRAP_RULES[t]} | {s['traps_available'].get(t, 0):,} | "
               f"{s['traps_written'].get(t, 0):,} |")
        if has_fluency:
            row += f" {s['traps_fluent'].get(t, 0):,} |"
        lines.append(row)
    if has_fluency:
        lines += [
            "",
            f"**Fluency tag.** Each trap is scored with {s['fluency_model']}: `ppl_ratio` is the "
            "perplexity of `bad` divided by that of `good`, and `fluent` is true when the ratio is "
            f"at most {s['fluency_threshold']}. Non-fluent traps can be detected without "
            "understanding meaning, so results are reported on all traps and on fluent traps only.",
        ]
    lines += [
        "",
        "## Manual check",
        "",
        "`traps_sample.tsv` holds 10 traps per type. Criterion: is `bad` still a correct "
        "translation of the Turkish source? If not, Y; if yes, N.",
        "",
        "- Result: TODO (fill in after the review)",
        "",
        "## Limitations",
        "",
        "- Traps are rule-based; some may be less natural than real translation errors.",
        "- Tatoeba sentences are short and conversational, so results may not transfer to long or "
        "domain-specific text.",
        "- Tatoeba is part of OPUS, so pretrained models such as `opus-mt-tr-en` may have seen "
        "these sentences during training.",
        "",
        "## Reproduce",
        "",
        "```",
        cmd,
        "```",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Hakem Masasi data preparation")
    ap.add_argument("--tr", default="Tatoeba.en-tr.tr", help="Turkish side (Moses)")
    ap.add_argument("--en", default="Tatoeba.en-tr.en", help="English side (Moses)")
    ap.add_argument("--out", default="data/tatoeba", help="output folder")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--per-type", type=int, default=300, help="max traps per type")
    ap.add_argument("--version", default="OPUS Tatoeba v2026-07-08 en-tr (Moses)")
    ap.add_argument("--fluency", action="store_true",
                    help="tag traps with a GPT-2 fluency check (needs torch + transformers)")
    ap.add_argument("--fluency-model", default="gpt2")
    ap.add_argument("--fluency-threshold", type=float, default=1.5,
                    help="max perplexity ratio bad/good for a trap to count as fluent")
    # parse_known_args: ignore extra arguments that Jupyter/Colab adds (e.g. "-f kernel.json"),
    # so the script also works when pasted directly into a notebook cell.
    args, _ = ap.parse_known_args()

    fracs = (1 - args.dev_frac - args.test_frac, args.dev_frac, args.test_frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_raw, pairs, removed = load_and_clean(args.tr, args.en)
    parts, groups, gid = grouped_split(pairs, args.seed, fracs)

    for name, rows in parts.items():
        with open(out / f"{name}.tsv", "w", encoding="utf-8") as f:
            f.write("group_id\ttr\ten\n")
            for g, tr, en in rows:
                f.write(f"{g}\t{tr}\t{en}\n")

    # Test set: every English reference per Turkish source (multi-reference)
    test_groups = []
    by_gid = defaultdict(list)
    for g, tr, en in parts["test"]:
        by_gid[g].append((tr, en))
    with open(out / "test_refs.jsonl", "w", encoding="utf-8") as f:
        for g in sorted(by_gid):
            tr = by_gid[g][0][0]
            refs = list(dict.fromkeys(en for _, en in by_gid[g]))
            test_groups.append((g, tr, refs))
            f.write(json.dumps({"id": g, "tr": tr, "refs": refs}, ensure_ascii=False) + "\n")

    traps, available = make_traps(test_groups, args.per_type, args.seed)

    fluency_done = False
    if args.fluency:
        try:
            print(f"Scoring fluency with {args.fluency_model} ...")
            add_fluency(traps, lambda s: gpt2_nll(s, args.fluency_model), args.fluency_threshold)
            fluency_done = True
        except ImportError:
            print("WARNING: torch/transformers not installed; skipping the fluency tag.")

    fields = ["id", "type", "group_id", "tr", "good", "bad", "refs"]
    if fluency_done:
        fields += ["ppl_ratio", "fluent"]
    with open(out / "traps.jsonl", "w", encoding="utf-8") as f:
        for t in traps:
            f.write(json.dumps({k: t[k] for k in fields}, ensure_ascii=False) + "\n")

    with open(out / "traps_sample.tsv", "w", encoding="utf-8") as f:
        extra = "\tppl_ratio\tfluent" if fluency_done else ""
        f.write(f"id\ttype\ttr\tgood\tbad{extra}\tmeaning_changed_Y_N\n")
        by_type = defaultdict(list)
        for t in traps:
            by_type[t["type"]].append(t)
        for ttype in TRAP_TYPES:
            for t in by_type[ttype][:10]:
                extra = f"\t{t['ppl_ratio']}\t{t['fluent']}" if fluency_done else ""
                f.write(f"{t['id']}\t{ttype}\t{t['tr']}\t{t['good']}\t{t['bad']}{extra}\t\n")

    stats = {
        "version": args.version,
        "seed": args.seed,
        "raw_pairs": n_raw,
        "removed": dict(removed),
        "kept_pairs": len(pairs),
        "groups": len(groups),
        "split_pairs": {k: len(v) for k, v in parts.items()},
        "split_groups": {k: len({g for g, _, _ in v}) for k, v in parts.items()},
        "test_sources": len(test_groups),
        "multi_ref_sources": sum(1 for _, _, r in test_groups if len(r) > 1),
        "traps_available": available,
        "traps_written": dict(Counter(t["type"] for t in traps)),
    }
    if fluency_done:
        stats["fluency_model"] = args.fluency_model
        stats["fluency_threshold"] = args.fluency_threshold
        stats["traps_fluent"] = dict(Counter(t["type"] for t in traps if t["fluent"]))
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    cmd = (f"python prepare_data.py --tr {args.tr} --en {args.en} --out {args.out} "
           f"--seed {args.seed} --dev-frac {args.dev_frac} --test-frac {args.test_frac} "
           f"--per-type {args.per_type}")
    if fluency_done:
        cmd += f" --fluency --fluency-model {args.fluency_model} --fluency-threshold {args.fluency_threshold}"
    write_data_card(out / "DATA_CARD.md", stats, cmd)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    low = [t for t in TRAP_TYPES if available.get(t, 0) < 100]
    if low:
        print(f"\nWARNING: fewer than 100 traps for: {', '.join(low)}. "
              "Mention this in the report or increase --test-frac.")
    print(f"\nDone. Files written to: {out.resolve()}")
    print("DATA_CARD.md is ready for the README (fill in the manual-check result).")
    print("Next step: open traps_sample.tsv and fill the last column with Y/N.")


if __name__ == "__main__":
    main()
