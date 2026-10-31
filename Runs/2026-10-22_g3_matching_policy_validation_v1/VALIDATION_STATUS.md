# Validation status — 23 October 2026

The targeted rerun and numerical validation are executed in this new run directory. See `FINAL_REPORT.md` for findings and interpretation.

- Baseline reproduction: 451 triplets, exact membership match.
- Held groups: 17,479; 17,449 lack accepted U–W; 30 have U–W but another edge missing. Applicable U–W failure reasons are recorded independently and overlap.
- Input intrinsic-field duplicate audit: no conflicts; source–clump links retained.
- Scoped IRSA GLIMPSE Archive retrieval completed for all 283,213 reliable Catalog anchors, with 564,909 neighbor links and a unique Archive match within 0.5 arcsec for every anchor. This is correspondence evidence, not proof of Archive completeness.
- A/B/C/D triplets: 451 / 19,127 / 17,900 / 21,013. A exactly reproduces saved baseline membership.
- Six shifted-position controls were run for each cell. C rate: mean 0.8277%, SD across shifts 0.4059 percentage points, range 0.2570–1.1341%. A rate: mean 0.2587%. B/D accepted control counts are zero only because all shifted proxy candidates were unassessed; do not interpret as zero false-match rates.
- Four exhaustive terminal detection ledgers account for all 2,377,666 detections; A ledger matches baseline row by row. Summaries are `four_way/cell_A_detection_accounting_summary.csv` through `cell_D_detection_accounting_summary.csv`.
- Proxy threshold sensitivity, WISE/IRAC residuals, missingness and candidate/accepted triplet strata are saved in `four_way/` and `outputs/`.
- Parent flux/selection audit completed; no parent sample or geometry change justified.
- Blinded image set: 96 pairs, 24 per hidden proxy category; 288 resampled HiPS cutouts. Human judgments are still pending.
- No downstream classification product found; classification sensitivity is pending.
- `Policies/positional_crossmatch_policies_v2.md` and its review copy remain identical and unchanged. The GLIMPSE-centred grouping and flux proxy remain experimental.

Python scripts compiled successfully with `python -m py_compile`. Numerical pipelines were executed; see run logs preserved in `/private/tmp` during this session. No scientific validation is claimed from count increases alone.
