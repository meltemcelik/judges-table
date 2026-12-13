# Blind team review vs. Gemma Round-1 judge

Cohen's κ between the team review (`data/calibration/team_review/`) and `gemma-4-26b-a4b-it` Round 1,
on the matched Round-1 IDs (`azj_tur` n = 10, `tur_azj` n = 9).

**Protocol:** blind bilingual team review, as confirmed by Beyza on behalf of the team.
See `data/calibration/team_review/README.md` for the protocol record.

Reproduce:

```bash
.venv/bin/python data/calibration/kappa.py --direction azj_tur \
  --human data/calibration/team_review/review_azj_tur_team.xlsx \
  --judge results/p4/reduced_eval/azj_tur/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --round1 results/p4/overnight_2026-12-13/full/judge/round1.jsonl \
  --ids results/p4/reduced_eval/matched_ids/azj_tur_r1_10.jsonl --allow-human-superset \
  --out results/p4/reduced_eval/calibration_team_review/azj_tur

.venv/bin/python data/calibration/kappa.py --direction tur_azj \
  --human data/calibration/team_review/review_tur_azj_team.xlsx \
  --judge results/p4/reduced_eval/tur_azj/gemini__gemma-4-26b-a4b-it/round1/round1_answers.jsonl \
  --round1 results/p4/reverse_tur_azj/judge/round1.jsonl \
  --ids results/p4/reduced_eval/matched_ids/tur_azj_r1_9.jsonl --allow-human-superset \
  --out results/p4/reduced_eval/calibration_team_review/tur_azj
```

(The handoff's `--judge-packet / --expected-ids / --out-dir` flags do not exist in `kappa.py`; the real flags are `--round1 / --ids / --out`.)
