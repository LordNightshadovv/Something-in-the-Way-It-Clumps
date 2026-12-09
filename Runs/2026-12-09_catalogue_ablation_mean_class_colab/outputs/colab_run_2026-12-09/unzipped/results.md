# Catalogue feature ablation, round-2 mean-class models: results (validation only)

Sample B, cell D, buffer 0, mean class (round-2 inputs); fit on the train rows, scored on the validation rows; predictions clipped to [1, 2]. Plan: `plan.json` sha256 `d882361850f149a82b40805e0ce335fb3e53bbb40663fd7d0602d4928f9ae8fe`; inputs receipt sha256 `20f329937c1b0a5a169c45a7fb0669b492b9fdcc7e12b7f92fcb69345517e216`.
Run: 2026-12-09 12:45:44 UTC; CPU only, 2 CPUs, n_jobs 2; scikit-learn 1.6.1, LightGBM 4.6.0, numpy 2.4.6, pandas 2.2.3.

LightGBM version record: round 2 used 4.6.0 (CUDA build; this run is CPU only); pin 4.6.0; installed before this run: 4.6.0; action: none; installed after: 4.6.0; in use: 4.6.0.

Validation clumps: 436 in 44 sky blocks of 0.5 x 0.5 degrees (primary resampling unit) and 428 components (secondary); train clumps 2199. Few resampling units mean wide intervals.

## Reproduction gate (full set, seed 42, vs round 2)

Statistic: validation RMSE of the clipped predictions. The run stops if either decision model fails (both are decision models). The LightGBM reference was fitted on CUDA in round 2; this run is CPU only, so its tolerance is the evidence-based 3e-3 of `PLAN.md` section 6.

| model | RMSE seed 42 | round 2 | |diff| | tolerance | same library versions | RMSE 3-seed mean | max |pred diff| | corr. with round-2 pred. | status |
|---|---|---|---|---|---|---|---|---|---|
| lgbm_regressor | 0.418669 | 0.418622 | 0.000047 | 0.003000 | True | 0.418669 | 0.012014 | 0.999989 | pass |
| rf_regressor | 0.420854 | 0.420897 | 0.000043 | 0.004000 | False | 0.419209 | 0.008544 | 0.999943 | pass |

CPU determinism (two identical full-set LightGBM fits, seed 42, n_jobs 2): bit-identical = True. Against 4 threads: bit-identical = True, max |dp| 0.00e+00.

## Seed statistics check (measured)

- `lgbm_regressor`: over 25 feature sets, the predictions of the 3 seeds differ by at most 0.00e+00; the seed-42 and 3-seed-mean statistics (RMSE, MAE, R^2) differ by at most 5.55e-17. Coincide: **True** (expected for LightGBM: True; the forest is seeded by design).
- `rf_regressor`: over 25 feature sets, the predictions of the 3 seeds differ by at most 1.39e-01; the seed-42 and 3-seed-mean statistics (RMSE, MAE, R^2) differ by at most 8.84e-03. Coincide: **False** (expected for LightGBM: False; the forest is seeded by design).

## Pre-registered verdict (validation)

Rule: a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of Delta RMSE (leave-that-group-out minus full) lies above 0 for BOTH `lgbm_regressor` and `rf_regressor` (3-seed-mean statistic); it is *removal_improves* if it lies below 0 for both; otherwise *not_important* (with few validation clumps this means *not detected*). The component-cluster interval is secondary and does not enter the verdict. Delta > 0: removing the group hurts.

| group | features | lgbm delta [block 95%] | lgbm [component 95%] | rf delta [block 95%] | rf [component 95%] | verdict |
|---|---|---|---|---|---|---|
| G1_sed_bulk | mass, temp, surf_dens | 0.0151 [0.0041, 0.0265] | [0.0058, 0.0248] | 0.0167 [0.0041, 0.0285] | [0.0055, 0.0291] | important |
| G2_luminosity | l_bol, t_bol, lratio, l_bol_over_mass | 0.0033 [0.0002, 0.0062] | [-0.0008, 0.0075] | 0.0037 [-0.0018, 0.0090] | [-0.0025, 0.0098] | not_important |
| G3_70um | f70_1kpc, color_70_250 | 0.0022 [-0.0009, 0.0056] | [-0.0015, 0.0062] | 0.0009 [-0.0011, 0.0030] | [-0.0013, 0.0031] | not_important |
| G4_cold_dust | f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350 | 0.0001 [-0.0031, 0.0032] | [-0.0028, 0.0030] | 0.0001 [-0.0036, 0.0038] | [-0.0039, 0.0043] | not_important |

Groups called important: 1 of 4 (G1_sed_bulk).

## Full-set validation metrics (3-seed mean) and the constant baseline

| model | n | rmse | mae | r2_vs_constant | bias | mean_prediction |
|---|---|---|---|---|---|---|
| lgbm_regressor | 436 | 0.4187 | 0.3802 | 0.1414 | 0.0204 | 1.3916 |
| rf_regressor | 436 | 0.4192 | 0.3769 | 0.1392 | 0.0176 | 1.3888 |

| validation clumps | train mean (the constant) | validation mean | constant RMSE | constant MAE |
|---|---|---|---|---|
| 436 | 1.4516 | 1.3713 | 0.4518 | 0.4267 |

## Leave-one-group-out, both models (descriptive table behind the verdict)

Delta RMSE (feature set minus full), 3-seed mean, with the 0.5 degree sky-block 95% interval.

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| drop_group_G1_sed_bulk | 0.0151 [0.0041, 0.0265] | 0.0167 [0.0041, 0.0285] |
| drop_group_G2_luminosity | 0.0033 [0.0002, 0.0062] | 0.0037 [-0.0018, 0.0090] |
| drop_group_G3_70um | 0.0022 [-0.0009, 0.0056] | 0.0009 [-0.0011, 0.0030] |
| drop_group_G4_cold_dust | 0.0001 [-0.0031, 0.0032] | 0.0001 [-0.0036, 0.0038] |

## Leave-one-group-out, component-cluster intervals (secondary scheme)

The same differences with the `component`-cluster bootstrap 95% interval (secondary; not in the verdict).

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| drop_group_G1_sed_bulk | 0.0151 [0.0058, 0.0248] | 0.0167 [0.0055, 0.0291] |
| drop_group_G2_luminosity | 0.0033 [-0.0008, 0.0075] | 0.0037 [-0.0025, 0.0098] |
| drop_group_G3_70um | 0.0022 [-0.0015, 0.0062] | 0.0009 [-0.0013, 0.0031] |
| drop_group_G4_cold_dust | 0.0001 [-0.0028, 0.0030] | 0.0001 [-0.0039, 0.0043] |

## Leave-one-group-out: Delta MAE (descriptive)

Delta MAE (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; positive: worse without the group.

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| drop_group_G1_sed_bulk | 0.0151 [0.0040, 0.0264] | 0.0147 [0.0020, 0.0265] |
| drop_group_G2_luminosity | 0.0034 [0.0006, 0.0061] | 0.0051 [-0.0002, 0.0099] |
| drop_group_G3_70um | 0.0037 [0.0006, 0.0067] | 0.0013 [-0.0007, 0.0033] |
| drop_group_G4_cold_dust | 0.0015 [-0.0014, 0.0045] | -0.0009 [-0.0045, 0.0026] |

## Leave-one-group-out: Delta R^2 against the constant (descriptive)

Delta R^2 (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| drop_group_G1_sed_bulk | -0.0633 [-0.1108, -0.0170] | -0.0700 [-0.1200, -0.0167] |
| drop_group_G2_luminosity | -0.0136 [-0.0258, -0.0010] | -0.0152 [-0.0370, 0.0074] |
| drop_group_G3_70um | -0.0091 [-0.0226, 0.0039] | -0.0036 [-0.0123, 0.0045] |
| drop_group_G4_cold_dust | -0.0006 [-0.0133, 0.0130] | -0.0006 [-0.0157, 0.0144] |

## Group-only sets (descriptive)

Delta RMSE vs full; positive: worse than the full set.

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| only_group_G1_sed_bulk | 0.0068 [-0.0042, 0.0170] | 0.0098 [-0.0009, 0.0197] |
| only_group_G2_luminosity | 0.0140 [0.0015, 0.0269] | 0.0188 [0.0042, 0.0326] |
| only_group_G3_70um | 0.0172 [0.0068, 0.0284] | 0.0206 [0.0091, 0.0329] |
| only_group_G4_cold_dust | 0.0318 [0.0201, 0.0438] | 0.0353 [0.0215, 0.0499] |

## 70 micron controls (descriptive)

`det70_only`: a single 0/1 detection flag. `full_minus_G3_plus_det70`: the G3 values replaced by that flag. Delta RMSE vs full.

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| det70_only | 0.0151 [0.0055, 0.0244] | 0.0145 [0.0040, 0.0243] |
| full_minus_G3_plus_det70 | 0.0017 [-0.0005, 0.0041] | 0.0014 [-0.0023, 0.0050] |

## Leave-one-feature-out (descriptive)

| feature_set | lgbm_regressor | rf_regressor |
|---|---|---|
| drop_feat_mass | 0.0006 [-0.0004, 0.0016] | 0.0002 [-0.0011, 0.0013] |
| drop_feat_temp | 0.0005 [-0.0007, 0.0016] | 0.0001 [-0.0009, 0.0009] |
| drop_feat_l_bol | 0.0004 [-0.0006, 0.0014] | -0.0003 [-0.0011, 0.0006] |
| drop_feat_t_bol | 0.0019 [-0.0010, 0.0045] | 0.0013 [-0.0027, 0.0053] |
| drop_feat_lratio | -0.0003 [-0.0010, 0.0004] | 0.0001 [-0.0007, 0.0009] |
| drop_feat_surf_dens | 0.0152 [0.0040, 0.0271] | 0.0163 [0.0045, 0.0277] |
| drop_feat_l_bol_over_mass | 0.0007 [-0.0001, 0.0015] | 0.0003 [-0.0003, 0.0009] |
| drop_feat_f70_1kpc | 0.0007 [-0.0011, 0.0025] | 0.0001 [-0.0006, 0.0010] |
| drop_feat_f160_1kpc | -0.0004 [-0.0023, 0.0015] | -0.0002 [-0.0019, 0.0018] |
| drop_feat_f250_1kpc | -0.0005 [-0.0013, 0.0001] | -0.0005 [-0.0015, 0.0004] |
| drop_feat_f350_1kpc | 0.0002 [-0.0008, 0.0012] | 0.0000 [-0.0008, 0.0009] |
| drop_feat_f500_1kpc | 0.0009 [-0.0006, 0.0023] | -0.0004 [-0.0020, 0.0009] |
| drop_feat_color_70_250 | 0.0017 [-0.0002, 0.0036] | 0.0006 [-0.0010, 0.0024] |
| drop_feat_color_250_350 | 0.0002 [-0.0025, 0.0028] | 0.0001 [-0.0029, 0.0032] |

## Grouped permutation importance (descriptive)

Increase in validation RMSE when a unit is permuted (rows jointly within a group), mean over 20 repeats, full models, seed 42.

| unit | unit_kind | lgbm_regressor | rf_regressor |
|---|---|---|---|
| G1_sed_bulk | group | 0.0255 | 0.0295 |
| G2_luminosity | group | 0.0058 | 0.0189 |
| G3_70um | group | 0.0100 | -0.0005 |
| G4_cold_dust | group | 0.0014 | 0.0003 |
| mass | feature | 0.0006 | 0.0009 |
| temp | feature | 0.0000 | 0.0005 |
| l_bol | feature | 0.0005 | -0.0010 |
| t_bol | feature | 0.0058 | 0.0161 |
| lratio | feature | 0.0001 | 0.0004 |
| surf_dens | feature | 0.0295 | 0.0334 |
| l_bol_over_mass | feature | 0.0003 | 0.0002 |
| f70_1kpc | feature | 0.0069 | -0.0011 |
| f160_1kpc | feature | 0.0007 | -0.0023 |
| f250_1kpc | feature | -0.0008 | -0.0013 |
| f350_1kpc | feature | -0.0003 | -0.0002 |
| f500_1kpc | feature | 0.0007 | -0.0001 |
| color_70_250 | feature | 0.0015 | 0.0002 |
| color_250_350 | feature | 0.0002 | 0.0015 |

## Notes

- The intervals reflect the finite validation sample (resampling sky blocks or components); they do not include the variability of the training set, nor the choice of the fixed hyper-parameters.
- Hyper-parameters are the frozen round-2 values and were not re-tuned per feature set; a set with fewer columns may be disadvantaged by that.
- The round-2 LightGBM was fitted on CUDA; this run refits it on the CPU (deterministic), so the full-set reproduction is approximate within the plan's tolerance.
- Leave-one-feature-out, permutation importance, group-only sets, the controls and the secondary metrics are descriptive only.
- Permuting a single flux column breaks its strong correlation with the neighbouring bands (and with the colours built from them); read the permutation tables together with the group-level and leave-one-out tables.

