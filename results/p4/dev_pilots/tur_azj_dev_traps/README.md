# Reverse-Direction Development Pilot (`tur_azj`, FLORES `dev` data only)

This packet directory (`judge/round{1,2,3}.jsonl`) provides a bounded 3-item × 3-round
(9-call) **development-only** sanity check for Turkish → North Azerbaijani (`tur_azj_pilot`)
judge verification without touching any held-out `devtest` sentences.

- **Source data:** 3 FLORES-200 `dev` sentences from `data/flores200/traps_tur_azj.jsonl`
  (`flores200-dev-0009`, `flores200-dev-0025`, `flores200-dev-0006`; one number, one negation,
  and one antonym pair).
- **Important distinction:** Unlike the forward pilot (`results/p4/overnight_2026-12-13/pilot/judge/`),
  which compares real NLLB direct vs pivot dev translations, this reverse dev pilot compares
  a FLORES `dev` target sentence against a single-error dev trap because NLLB reverse `dev`
  translations were not generated locally. It is strictly a diagnostic verification of
  Turkish → Azerbaijani prompting, structured JSON parsing, swapping, and caching — **not**
  a held-out NLLB route comparison.
