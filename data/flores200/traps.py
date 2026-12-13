"""Rule-based meaning-error traps for Turkish and Azerbaijani target sentences.

Each rule copies a correct target sentence and injects exactly one meaning error. The rules work on
surface patterns, so every trap must be checked by a speaker before it is used as ground truth
(see traps_check.xlsx written by build_p4_data.py).
"""
import re

NUMBER_WORDS = {
    "azj_Latn": ["iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz", "on"],
    "tur_Latn": ["iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on"],
}
# Two-way pairs of words with opposite meaning. Only whole words are swapped.
ANTONYMS = {
    "azj_Latn": [("əvvəl", "sonra"), ("şimal", "cənub"), ("şərq", "qərb"),
                 ("artım", "azalma"), ("ilk", "son"), ("böyük", "kiçik"), ("yüksək", "aşağı"),
                 ("asan", "çətin"), ("köhnə", "yeni"), ("erkən", "gec"), ("uzun", "qısa"),
                 ("sol", "sağ"), ("gündüz", "gecə"), ("açıq", "bağlı")],
    "tur_Latn": [("önce", "sonra"), ("fazla", "az"), ("kuzey", "güney"), ("doğu", "batı"),
                 ("artış", "azalış"), ("ilk", "son"), ("büyük", "küçük"), ("yüksek", "düşük"),
                 ("kolay", "zor"), ("eski", "yeni"), ("erken", "geç"), ("uzun", "kısa"),
                 ("başında", "sonunda"), ("sol", "sağ"), ("gündüz", "gece"),
                 ("açık", "kapalı")],
}
TR_NEG_PROGRESSIVE = re.compile(r"\b(\w+?)m([ıiuü])yor(\w*)\b")      # gelmiyor -> geliyor


def match_case(src, repl):
    return repl[:1].upper() + repl[1:] if src[:1].isupper() else repl


def trap_number(text, lang, rng):
    """Change one number. Names such as COVID-19 are skipped. A number with a case suffix
    (Turkish 1958'e, Azerbaijani 1958-ci) keeps its last two digits, so the suffix still fits."""
    digits = [m for m in re.finditer(r"(?<![\d.,])(?<!\d )\d+(?![\d.,]\d)(?! \d{3}\b)", text)
              if not re.search(r"[A-Za-zÇĞİÖŞÜçğıöşüƏə]-$", text[:m.start()])]
    if digits:
        m = rng.choice(digits)
        old = int(m.group())
        if text[m.end():m.end() + 1] in ("'", "’", "-"):
            new = old + (1000 if old % 100 == 0 else 100)
        else:
            new = old + rng.choice([1, 2, 10]) if old < 1000 else old + rng.choice([1, 10, 100])
        return text[:m.start()] + str(new) + text[m.end():]
    words = NUMBER_WORDS[lang]
    hits = [m for m in re.finditer(r"\w+", text) if m.group().lower() in words]
    if not hits:
        return None
    m = rng.choice(hits)
    choices = [w for w in words if w != m.group().lower()]
    return text[:m.start()] + match_case(m.group(), rng.choice(choices)) + text[m.end():]


NEGATIVE_POLARITY = re.compile(r"\b(hiç|hiçbir|heç|kimse|kimsə)\b", re.IGNORECASE)


def swap_existence(text, pairs):
    """var <-> yok/yox, but not in the idioms 'yok etmek' / 'var etmek'."""
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            contrast = r"(?!\s*,)" if x in ("yok", "yox") else ""      # 'X yox, Y' = 'not X but Y'
            m = re.search(rf"\b{x}\b(?!\s+(et|ed|olu|ol)){contrast}", text)
            if m:
                return text[:m.start()] + y + text[m.end():]
    return None


def trap_negation(text, lang, rng):
    """Remove or add one negation. Sentences with 'hiç/heç', 'kimse/kimsə' are skipped: these words
    need a negative verb, so flipping the negation would break the grammar."""
    if NEGATIVE_POLARITY.search(text):
        return None
    if lang == "azj_Latn":
        m = re.search(r"\s+deyil(dir|di)?(?=[.!?,;)])", text)       # vacib deyil. -> vacib.
        if m:
            return text[:m.start()] + text[m.end():]
        return swap_existence(text, (("var", "yox"), ("vardır", "yoxdur"), ("vardı", "yoxdu")))
    m = re.search(r"\s+değil(dir|di|dı)?(?=[.!?,;)])", text)       # önemli değildir. -> önemli.
    if m:
        return text[:m.start()] + text[m.end():]
    out = swap_existence(text, (("var", "yok"), ("vardır", "yoktur"), ("vardı", "yoktu")))
    if out:
        return out
    m = TR_NEG_PROGRESSIVE.search(text)                               # remove -mI- from -mIyor
    if m and len(m.group(1)) >= 2:
        stem, vowel = m.group(1), m.group(2)
        if stem in ("git", "et") or stem.endswith(" et"):
            stem = stem[:-1] + "d"                                    # gitmiyor -> gidiyor
            pos = stem + vowel
        elif stem[-1] in "ae":
            pos = stem[:-1] + vowel                                   # aramıyor -> arıyor
        elif stem[-1] in "ıiuüoö":
            pos = stem                                                # okumuyor -> okuyor
        else:
            pos = stem + vowel                                        # gelmiyor -> geliyor
        return text[:m.start()] + pos + "yor" + m.group(3) + text[m.end():]
    return None


def trap_antonym(text, lang, rng):
    pairs = ANTONYMS[lang]
    hits = []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            for m in re.finditer(rf"\b{re.escape(x)}\b", text, re.IGNORECASE):
                hits.append((m, y))
    if not hits:
        return None
    m, y = rng.choice(hits)
    return text[:m.start()] + match_case(m.group(), y) + text[m.end():]


CONJUNCTIONS = {
    "tur_Latn": ["ve", "ama", "fakat", "ancak", "lakin", "çünkü", "bu nedenle", "bu yüzden", "ayrıca", "oysa"],
    "azj_Latn": ["və", "amma", "lakin", "ancaq", "çünki", "buna görə", "həmçinin"],
}


def trap_omission(text, lang, rng):
    """Drop the last clause of the last sentence when it starts with ', <conjunction>'.
    What remains is a complete clause, so the trap tests meaning rather than grammar."""
    end = text[-1] if text[-1] in ".!?" else ""
    body = text[:-1] if end else text
    conj = "|".join(re.escape(c) for c in sorted(CONJUNCTIONS[lang], key=len, reverse=True))
    hits = [m for m in re.finditer(rf",\s+({conj})\s", body, re.IGNORECASE)
            if not re.search(r"[.!?]", body[m.start():])]
    if not hits:
        return None
    m = hits[-1]
    head = body[:m.start()].rstrip(" ;:")
    if len(re.split(r"[,;(]", head)[-1].split()) < 3:              # 'A, B, ve C' is a list, not a clause
        return None
    last_sentence = re.split(r"(?<=[.!?])\s+", head)[-1]
    if len(last_sentence.split()) < 4 or len(body[m.end():].split()) < 3:
        return None
    return head + end


TRAP_FUNCS = {"number": trap_number, "negation": trap_negation,
              "antonym": trap_antonym, "omission": trap_omission}
