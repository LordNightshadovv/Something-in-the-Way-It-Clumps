# Hi-GAL parent-clump ML dataset assembly v1

**Implementation attribution**

- Authoring agent/tool: OpenAI Codex
- Model and reasoning effort: GPT-6 Luna, high (as assigned for this task)
- Date: 2026-11-15
- Source chat/session ID: unknown
- Contributor roles: builder implementation and self-checks; separate implementation review by parent agent
- Independence from implementation being reviewed: this is implementation documentation, not an independent review

This run assembles one modeling row for each of the existing 17,596 accepted Elia parent clumps. It is a reproducible catalogue assembly, not a trained model or a final multimodal dataset.

## Inputs and population

The builder reads the Elia 2021 catalogue, the accepted Elia–Molinari parent table, and all four v3 presence-label CSVs. The parent table remains the sample authority and row-order authority. G3 validation reports 677 retained exact-name plus 16,919 retained positional-strong associations, totaling 17,596; its 5,228 ambiguous/distant exclusions are outside this accepted parent universe. This assembly makes no additional parent exclusions. Parent-table association status is retained as metadata; positional association does not prove identical source extraction.

The four v3 source label files are copied byte-for-byte to outputs. Separately, `y_cell_A.csv` through `y_cell_D.csv` align label rows to `row_index.csv` by `clump_id`, with label diagnostics/null reasons preserved. These labels remain provisional: this assembly does not resolve v3 policy, S1, upstream association provenance or scientific validation questions. A zero label means no YSO is selectable under that cell’s scheme; it does not mean the clump is starless. Labels and all label-derived columns are absent from predictor matrices.

## Outputs

- `outputs/X_eligible.csv`: initial explicit predictor allowlist, with point physical properties and Elia flux measurements. It has no ID column; align row *i* using `row_index.csv`.
- `outputs/X_core.csv`: physical-property subset of the baseline predictors.
- `outputs/candidate_observational_photometry.csv`: photometry point measurements, included in `X_eligible.csv`.
- `outputs/measurement_errors.csv`, `upper_limits.csv`: uncertainty and upper-limit fields kept apart from measurements and from predictor matrices.
- `outputs/candidate_quality_flags.csv`: `fit_type` and `d_flag` preserved separately as categories.
- `outputs/candidate_molinari_morphology.csv`: PMW FWHM axes and `Constr`/`fitst` flags; these are not predictors. Cross-catalogue association and source-geometry provenance remain caveats. PA is not exported as a feature pending an explicit convention and eligibility decision.
- `outputs/metadata.csv`, `parent_table.csv`, `raw_elia_parent.csv`: IDs, coordinates, associations, unmodified Elia row values and parent information kept outside X. `dfwhm250` remains raw metadata pending resolution of the paper-versus-IRSA convolved/deconvolved description discrepancy.
- `outputs/cell_{A-D}_presence_labels.csv`: byte-preserved originals. `y_cell_{A-D}.csv`: aligned target and diagnostics.
- `outputs/column_missingness.json`: source-parent and emitted-table null counts by column.
- `outputs/manifest.json`, `provenance_hashes.json`: schemas, policy notes, label/population counts, input hashes, explicit output hashes, builder/test hashes.

## Cleaning and feature choices

Raw catalogue numbers remain in `raw_elia_parent.csv`. In model-facing tables, zero/negative/nonfinite mass, luminosity, temperature, bolometric temperature, L/M, surface density, and diameter are set missing rather than treated as physical values. Positive fluxes are retained; zero and negative fluxes are missing. Photometric errors and upper limits are kept separately; negative/nonfinite values are missing. Distance is considered valid for the ratio rule only when finite and positive; raw distance values remain in metadata. The full source field-by-field missingness is recorded so this cleaning does not hide source availability.

The derived `l_bol_over_mass` uses absolute values only when both raw values are positive, or when both are negative and there is no valid positive distance, matching the catalogue's shared 1 kpc fiducial convention. A valid positive distance with negative mass and luminosity is not treated as a valid ratio. Zero inputs are masked. Raw values remain available for auditing. `lratio` remains the separately catalogued positive-only field.

`evol_flag` is categorical: 0 unbound starless, 1 prestellar, 2 protostellar, based on the Elia 70 µm plus mass-radius definition. It is not a YSO class label. IDs, coordinates, distance and other metadata, error terms, limits, quality flags, PMW morphology, target values, target diagnostics and YSO-classification-derived quantities are excluded from `X_eligible.csv`.

No imputation, scaling, learned feature selection, train/test assignment, or spatial split is created. Gini is planned but not computed. CNN image manifest and preprocessing remain pending. `dfwhm250` remains unresolved and is not used to derive a physical feature.

## Source documentation

The local accepted-parent README documents membership, original PMW row IDs, association caveats and geometry provenance. Elia column names, units and basic definitions follow the [official IRSA Hi-GAL 360° column descriptions](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/gator_docs/higal360clump_colDescriptions.html), which identify fluxes and errors in Jy, `MASS` in solar masses, `DIAM` in pc, `DFWHM250` as circularized beam-convolved FWHM, and `LRATIO` as Lbol divided by luminosity above 350 µm. The local [Elia et al. (2021) paper](../../Useful%20Past%20Literature/%2AElia%20et%20al.%20%282021%29%20%E2%80%94%20The%20Hi-GAL%20Compact%20Source%20Catalogue%20II-%20The%20360%C2%B0%20Catalogue%20of%20Clump%20Physical%20Properties.pdf) is available in `Useful Past Literature`; the parent agent checked Appendix A with pypdf. The paper-versus-IRSA `dfwhm250` description discrepancy remains unresolved as requested. See the [completed primary review](../../Reviews/2026-11-15_codex_ml_dataset_v1_review.md).

## Rebuild and self-check

From the workspace root:

```bash
/Users/vold/opt/anaconda3/bin/python "Runs/2026-11-15_ml_dataset_v1/scripts/build_dataset.py"
/Users/vold/opt/anaconda3/bin/python -m pytest -q "Runs/2026-11-15_ml_dataset_v1/tests/test_build_dataset.py"
```

The builder checks unique/non-null Elia and parent keys, exact 17,596 population size, complete parent-to-Elia joins, unique PMW row IDs, exact per-cell label membership, byte-identical source-label copies, and explicit output hashes. Synthetic tests cover duplicate/missing/swapped joins, shuffled label order, sentinel handling, ratio conventions, nonfinite values and target leakage exclusion. A repeat build checks stable hashes for every emitted data output.
