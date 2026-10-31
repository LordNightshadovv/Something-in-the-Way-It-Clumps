# YSO classification implementation

This run contains a dependency-free Python port of the G09 Appendix A IRAC phases and KL14's final AllWISE quality/classification scheme. It is a transparent local implementation, not a reproduction of the unpublished YSO-Class software described by Maruccia et al. (2025). Rules and interpretation follow the master [YSO classification policy](../../Policies/yso_classification_policy_v1.md). Source-specific transcription is recorded in `sources/`.

## Input and output

`scripts/yso_classifier.py` accepts JSONL records (or CSV with a `record_json` column). Each record represents one unique detection or a deliberately reconciled multi-survey object. Photometry keys are `glimpse`, `wise`, `twomass`, `mips`; each block has `mag`, `error`, optional `status`, and optional `upper_limits`. WISE also needs `snr` and `rchi2`. A band marked upper limit, invalid, saturated, or nonfinite cannot form a color. UKIDSS is not accepted as 2MASS.

The compact input contract is in [`input_schema.json`](input_schema.json), with runnable [JSONL](examples/minimal_input.jsonl) and [CSV](examples/minimal_input.csv) examples. Run from this directory with `python3 scripts/yso_classifier.py examples/minimal_input.jsonl outputs/minimal_example_classification.jsonl` or `python3 scripts/yso_classifier.py examples/minimal_input.csv outputs/minimal_csv_classification.jsonl`. The CLI writes classified JSONL and a conflict sidecar; see `python3 scripts/yso_classifier.py --help` for paths/options.

Identity states are `accepted`, `native_only`, `ambiguous`, or `conflict`. Native IRAC/WISE diagnostics can run for an ambiguous group. 2MASS-WISE and 2MASS-IRAC mixed-band rules require `accepted`; G09 MIPS/IRAC also requires `accepted`. Ambiguous/conflicted groups retain native branch results and get `merged_label_withheld_identity`. Output preserves branch-specific labels, numeric colors, rule outcomes, quality eligibility, disagreement state, and source IDs. No YSO selection is not labeled as a field star.

Example:

```sh
python3 scripts/yso_classifier.py input.jsonl outputs/classification.jsonl
```

The command always writes a conflict sidecar next to the output (unless `--conflicts PATH` is supplied). It deduplicates repeated exact survey IDs, unions their clump associations, and quarantines conflicting photometry. If separate records reuse one WISE ID, all affected records are withheld and written to the conflict sidecar.

G09 phase 2 is deliberately limited to provenance-tagged precomputed values using `g09_phase2: {"system":"2MASS+IRAC","provenance":"...","a0":...,"X":...,"Y":...}`. The classifier derives color uncertainties from measured 2MASS/IRAC errors. It does not calculate raw extinction because the inspected G09 preprint prints an inconsistent extinction-ratio inverse and the absolute `[3.6]0` correction needs an independently chosen extinction model. KL14 remains on raw WISE colors. MIPS 24 is never replaced by WISE W4.

## Validation

Run synthetic/rule and literature-table checks with:

```sh
python3 -m unittest discover -s tests -v
```

The tests include exact synthetic branch fixtures, quality and boundary cases, phase-2 identity/provenance, MIPS checks/recovery and final-check ordering, W4 transition disks, final AGB veto, conflicting labels, duplicate identities, clump-link preservation, and AllWISE reuse. Three G09 catalog rows are checked against the labels printed in G09 Tables 4–5. One further published AFGL 490 row is retained as a visible discrepancy: its published `I*` label becomes a literal-rule `II TD` result. These are internal consistency probes against G09's own rounded table photometry, not independent truth labels.

`scripts/validate_representative_sources.py` runs a bounded native-survey sample from existing IPAC tables and writes `outputs/representative_source_validation.json`. The checked-in report scanned the first 8,000 unique IDs from each catalog. GLIMPSE: 1,060 rows met the four-band quality/detection gate (label counts: 106 PAH-aperture, 11 Class II, 6 Class I, and 7,877 unclassified). AllWISE W1/W2/W3/W4 quality combinations are tabulated separately in the report; label counts were 7,952 unclassified, 15 AGB/CBe, 17 Class II and 16 Class I. Here `unclassified` includes both ineligible rows and eligible rows with no selected label; consult the separate eligibility/quality counts. The report retains two source examples per observed result and input/code/policy/schema SHA-256 hashes. These counts describe only the first 8,000 unique rows in catalog order; they are not population estimates. The 65-arcsec bulk-cone preselection includes sources outside the saved ellipse regions because this validator does not apply ellipse membership. The sample has no external truth labels, does not test cross-survey merged identity, and has no MIPS input, so it does not validate completeness, purity, Phase 3 on real sources, or physical Hi-GAL membership. See [`outputs/VALIDATION.md`](outputs/VALIDATION.md) for the published-label probes, test result, and hash manifest.

The classifier and bounded source validator use only the Python standard library. No dependency installation or full-catalog classification was performed.
