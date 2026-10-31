# Validation record

This is a rule-transcription and execution check, not a measurement of classifier accuracy or physical YSO membership.

## Tests

Command: `python3 -m unittest discover -s Runs/2026-10-25_yso_classification_v1/tests -v`

Result: 19 tests passed. The suite covers synthetic branch fixtures for G09 SFG, AGN, shock, PAH-aperture, Class I, and Class II; strict cut behavior; missing, invalid, negative-error, and upper-limit values; G09 Phase 2 provenance and identity; Phase 3 MIPS selection, recovery, SFG terminal behavior, unchecked cases, and final protostar recheck ordering; KL14 WISE quality, recovery, 2MASS fallback, transition disks, and final AGB/CBe veto; explicit I-vs-II and YSO-vs-contaminant branch conflicts; plus duplicate IDs, conflicting photometry, shared survey IDs, identity withholding, source provenance, and clump-link union.

JSONL and CSV CLI smoke tests each processed the one-record example to `Class II`, with zero conflicts.

## G09 published-table probes

These examples compare the literal implementation with rounded values and labels printed in Gutermuth et al. (2009), Appendix A tables. They are internal consistency checks, not independent truth labels.

| Source and published values | Published | Implemented result | Check |
|---|---:|---:|---|
| S171 Table 4, index 18, p. 104; IRAC `[3.6,4.5,5.8,8.0] = [11.89,11.36,10.94,10.47]`, errors 0.01 mag | II | II | Match |
| S171 Table 4, index 25, p. 104; IRAC `[7.40,5.91,4.67,3.83]`, errors 0.01 mag; MIPS 24 = 0.96, error 0.01 | II | Phase 1 I; Phase 3 II | Match after final MIPS SED check |
| AFGL 490 Table 5, index 10, p. 106; IRAC `[9.54,8.67,7.86,6.74]`, errors 0.01 mag; MIPS 24 = 2.33, error 0.01 | I | I | Match |
| AFGL 490 Table 5, index 1, p. 106; IRAC `[13.53,12.94,12.82,12.31]`, errors `[0.02,0.01,0.05,0.11]`; MIPS 24 = 5.66, error 0.03 | I* | II TD | Known discrepancy retained; no forced matching |

The discrepancy probe's literal Phase 1 result is no label; Phase 3 identifies the photospheric 24-micron excess TD branch. Its cause is unresolved and may involve rounded photometry or additional catalog handling in the paper.

## Representative catalog sample

[`representative_source_validation.json`](representative_source_validation.json) contains the bounded actual-source results, sample examples, eligibility/quality strata, and SHA-256 manifest. It scans the first 8,000 distinct native IDs in catalog order from each bulk IPAC file. GLIMPSE had 1,060 eligible four-band detections, with label counts 106 PAH-aperture, 11 II, 6 I, and 7,877 unclassified. AllWISE label counts were 7,952 unclassified, 15 AGB/CBe, 17 II, and 16 I; W1/W2/W3/W4 quality-state counts appear in the JSON report. `unclassified` combines ineligible rows with eligible rows where no label rule fired, so the separate quality/eligibility counts are necessary to interpret it.

The source tables were downloaded using a 65-arcsec cone preselection. This validator does not filter to ellipse membership, so some scanned sources are outside saved regions. GLIMPSE and AllWISE rows remain native detections and are never joined in this sample; AllWISE-linked 2MASS is used only when the catalog has a `tmass_key` and `n_2mass=1`. There are no external truth labels or MIPS associations in this sample.

## Reproducibility hashes

The JSON report records the same full SHA-256 manifest, including source evidence files. Main hashes from the final run:

| Artifact | SHA-256 |
|---|---|
| `Maps & Catalog/Catalogs/glimpse_higal_bulk.tbl` | `72391062b922560f46038c241909f2ff60512e38fe33cd797da42f87f532f719` |
| `Maps & Catalog/Catalogs/allwise_higal_bulk.tbl` | `497327ee12603cbf92ef70825d88395e353c8483fed01d8e044f3628b960bc8e` |
| `scripts/yso_classifier.py` | `b036a0cab8d7a9ecb70d9f9220384d48c5af7cf092ab66f814731cf645b4abb7` |
| `input_schema.json` | `41a0e53d246aba48df7d3b693dd9faeecb919d1c38b602927f488681c59534d0` |
| `tests/test_yso_classifier.py` | `08fb6d7ef37d44496c1ea1a1b0c7338c628bec6dd06b955ec4404c5bdedb4a61` |
| `Policies/yso_classification_policy_v1.md` | `06d3804f79cfb8db15a8861b0aba2cf282e7ef7fd4d0c4399e487dcebbd86c2a` |

Source-text and G09 table-page image hashes are recorded in `representative_source_validation.json`. Input catalogs are hashed in full for identification, but only 8,000 unique rows per catalog are classified.
