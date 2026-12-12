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
    "azj_Latn": [("əvvəl", "sonra"), ("çox", "az"), ("şimal", "cənub"), ("şərq", "qərb"),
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
    digits = list(re.finditer(r"(?<![\d.,])\d+(?![\d.,]\d)", text))
    if digits:
        m = rng.choice(digits)
        old = int(m.group())
        new = old + rng.choice([1, 2, 10]) if old < 1000 else old + rng.choice([1, 10, 100])
        return text[:m.start()] + str(new) + text[m.end():]
    words = NUMBER_WORDS[lang]
    hits = [m for m in re.finditer(r"\w+", text) if m.group().lower() in words]
    if not hits:
        return None
    m = rng.choice(hits)
    choices = [w for w in words if w != m.group().lower()]
    return text[:m.start()] + match_case(m.group(), rng.choice(choices)) + text[m.end():]


def trap_negation(text, lang, rng):
    if lang == "azj_Latn":
        m = re.search(r"\s+deyil(dir|di)?\b", text)                 # vacib deyil -> vacib
        if m:
            return text[:m.start()] + text[m.end():]
        for a, b in (("var", "yox"), ("vardır", "yoxdur"), ("vardı", "yoxdu")):
            for x, y in ((a, b), (b, a)):
                m = re.search(rf"\b{x}\b", text)
                if m:
                    return text[:m.start()] + y + text[m.end():]
        return None
    m = re.search(r"\s+değil(dir|di|dı)?\b", text)                 # önemli değildir -> önemli
    if m:
        return text[:m.start()] + text[m.end():]
    for a, b in (("var", "yok"), ("vardır", "yoktur"), ("vardı", "yoktu")):
        for x, y in ((a, b), (b, a)):
            m = re.search(rf"\b{x}\b", text)
            if m:
                return text[:m.start()] + y + text[m.end():]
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


def trap_omission(text, lang, rng):
    """Drop the final comma-separated clause (3+ words) if 60%+ of the words remain."""
    head, sep, tail = text.rpartition(",")
    if not sep or len(tail.split()) < 3:
        return None
    out = head.rstrip(" ;:") + (text[-1] if text[-1] in ".!?" else "")
    return out if len(out.split()) >= 0.6 * len(text.split()) else None


TRAP_FUNCS = {"number": trap_number, "negation": trap_negation,
              "antonym": trap_antonym, "omission": trap_omission}
