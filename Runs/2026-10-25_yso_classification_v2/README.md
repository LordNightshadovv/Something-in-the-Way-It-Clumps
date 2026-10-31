# YSO classification v2 — provisional full selected-inventory run

Current policy: [v2](../../Policies/yso_classification_policy_v2.md). The user's Week 6 scientific review remains pending. Version 1 and all positional inputs are preserved. No model training or new catalogue downloads occur.

## Reproduce

From the Astro x AI project root, using Python with pandas and pyarrow:

```sh
/Users/vold/opt/anaconda3/bin/python -m unittest discover -s Runs/2026-10-25_yso_classification_v2/tests -v
/Users/vold/opt/anaconda3/bin/python -u Runs/2026-10-25_yso_classification_v2/scripts/run_pipeline.py
```

The run writes into this version's `outputs/`. A rerun replaces those v2 outputs; preserve a copy first if you need them. `--reuse-native` reuses this run's native-classification cache; use only with identical native-classifier code, inputs and settings. `--cells A` selects one cell; the default executes A–D. The completed run manifest records the executed cells.

## Outputs

- `execution.log`: live progress and errors.
- `tests.log`: software checks, not scientific validation.
- `native_classifications.parquet`: one row per unique GLIMPSE/AllWISE detection, primary/alternative normalization labels, route, full native branch evidence and dereddening provenance. UKIDSS-only detections have no eligible prescription and appear explicitly in cell ledgers.
- `branch_funnel.json`: quality/routing and native label counts. Compare P1-ineligible with genuinely P2-eligible counts; they are not equivalent.
- `cell_X_entities.parquet`: one accepted entity or unresolved native member per row, alternative labels, counting eligibility, IDs, and boundary-disagreement flag. Includes UKIDSS-only entities as unclassified.
- `cell_X_entity_clump_links.parquet`: deduplicated links, including multiple clumps per entity. Accepted-member union is an explicit operational choice.
- `cell_X_detection_labels.parquet`: exhaustive selected-detection ledger, with original terminal status and entity label. A group label repeated on member rows must NOT be summed as independent YSOs; aggregate the entity/link files instead.
- `cell_X_VARIANT_clumps.csv`: all 17,596 parents, counts, nullable mean/binary targets, diagnostic delta_YSO. `N_excluded_or_unclassified` combines withheld/ineligible/conflict records; it is not a count of non-YSOs.
- `run_summary.json`: completion status, denominators, common-sample binary flips and label-availability changes.
- `provenance.json`: source/input/policy/config hashes and runtime. Outputs are empirical photometric candidate counts, not measured physical membership or purity.

## Changes from v1

Raw G09 Phase 2 uses catalogue-associated 2MASS, explicit loci and a named absolute extinction normalization, with two alternative normalizations. It preserves raw/precomputed paths separately. Saturation/flag masking, intrinsic-only duplicate fingerprints, discordant-selection reporting, structured W4/fallback routes, canonical entities and clump aggregation are documented in the policy. Classification is native first; no borrowing of 2MASS photometry across a G–W group. No new cross-survey identities are created.

`config.json` is the frozen descriptive contract; formulas/constants are implemented explicitly in the two scripts. To change the contract, update code/config/policy together and use a new run version. The I05 variants change the absolute [3.6] brightness correction only; they do not constitute a full independent extinction-law swap.

## Week 6

Human validation should address source images, conflict/AGB cases, P2 eligibility and extinction assumptions, boundary disagreements, alternative counting and target availability, and the scientific primary matching cell. Wider extinction-law, UKIDSS-transform and Maruccia-distance variants remain explicit follow-up work. No W4-as-MIPS substitution was made. A zero-YSO output has a null target, not a starless physical classification.
