# G3 matching-policy validation v1

This is a separately versioned, reproducible controlled rerun for v2 policy section 8. It preserves `Runs/2026-10-20_g3_v1` and leaves the policy master/review copy unchanged.

Start with [`FINAL_REPORT.md`](FINAL_REPORT.md) and [`VALIDATION_STATUS.md`](VALIDATION_STATUS.md). Inputs, exact policy definitions, query scope, and thresholds are in `run_config.json` and `experimental_definitions.json`. Input/script hashes are recorded in `provenance_hashes.json`.

Reproduction from the project root:

```bash
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/analyze_saved_g3.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/crossmatch_surveys_g3_v1.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/audit_archive_proxy_sensitivity.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/build_four_way_detection_ledgers.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/run_hub_shift_controls.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/run_triplet_shift_controls.py
python Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/stratify_accepted_triplets.py
```

The two IRSA retrieval scripts are `fetch_glimpse_archive.py` and `fetch_glimpse_anchor_archive.py`; raw response chunks and assembled neighbor tables are under `archive/`. The 96-case blinded image review is separate at `Reviews/2026-10-23_g3_matching_policy_validation_review/index.html`; its proxy key is in that directory and must remain separate from the blinded page/manifest during human review.

Proxy B/D and their shifted controls are exploratory. Missing or invalid relevant flux is unassessed, never zero. Archive query return is not a completeness guarantee. See the final report for limitations and pending human/classification validation.
