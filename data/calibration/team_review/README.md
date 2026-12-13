# Team review workbooks (non-blind)

`review_azj_tur_team.xlsx` and `review_tur_azj_team.xlsx`: 100 choices + reasons per direction, filled by the team (Nila et al.).

**Protocol:** non-blind. Route labels (direct/pivot) and the reference translation were visible to the reviewers
(many reasons name "direct"/"pivot" or cite the reference). These sheets are therefore **not** a blind, independent
human calibration and are reported separately from it.

Built on copies of the frozen templates (`../calibration_review_{azj_tur,tur_azj}.xlsx`, unchanged); only
Reviewer name/date (`Instructions!B3:B4`) and `Choice`/`Reason` were filled in.

Agreement with the Round-1 judge: `results/p4/reduced_eval/calibration_team_review/`.

`main_upload_calibration_review_{azj_tur,tur_azj}.xlsx`: the filled workbooks that were committed on `main`
over the frozen templates (commits d0d4db8, b8378ab, ef51f7e). Moved here when merging `main`, so that
`../calibration_review_*.xlsx` stay the blank frozen templates (SHA-256 9f474f83…, 3850512a…). Their choices
and reasons are identical (100/100 per direction) to the `*_team.xlsx` workbooks above. The provenance
records `../nila_azj_tur_confirmation.json` and `../tur_azj_assisted_review.json` describe them as
`ai_assisted_reference_visible`.
