# Catalogue feature ablation: results (validation only)

**INCOMPLETE RUN: not run: lgbm_logloss_optimal. The pre-registered verdict needs both decision models and is `not_evaluated`.**

Sample B, cell D, buffer 0, label version v3.2; fit on the train rows, scored on the validation rows. Plan: `plan.json` sha256 `763c927df47b8ce60c38fffe5b2a1b1a7dde39721ee04001c2bc4201b0e888c8`; inputs receipt sha256 `cc06c5edb0bc786aa31cb9a38d2f05a7fce876331acd6b9e21263bcb22909d07`.
Run: 2026-12-09 15:50:05 +08; CPU only, 10 CPUs, n_jobs 10; scikit-learn 1.3.0, LightGBM None, numpy 1.26.3, pandas 2.1.4.

LightGBM version record: round 3 used 4.6.0; installed before this run: None; action: none; installed after: None; in use: None.

## Reproduction gate (full set vs round 3)

The run stops only if a decision model (lgbm_logloss_optimal, linear_l2_missing_ind) fails the gate; a random-forest failure is a warning (plan revision 3).

| task | model | log loss (3-seed mean) | round 3 | |diff| | tolerance | same library versions | status |
|---|---|---|---|---|---|---|---|
| presence | linear_l2_missing_ind | 0.490365 | 0.490365 | 0.000000 | 0.000100 | True | pass |
| presence | rf_logloss_optimal | 0.490329 | 0.490329 | 0.000000 | 0.000001 | True | pass |
| binary_class | linear_l2_missing_ind | 0.562823 | 0.562823 | 0.000000 | 0.000100 | True | pass |
| binary_class | rf_logloss_optimal | 0.565642 | 0.565642 | 0.000000 | 0.000001 | True | pass |

## Seed statistics check (measured)

- `linear_l2_missing_ind` (presence): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 0.00e+00; the probability vectors of the 1 seed(s) differ by at most 0.00e+00. Coincide: **True**.
- `linear_l2_missing_ind` (binary_class): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 0.00e+00; the probability vectors of the 1 seed(s) differ by at most 0.00e+00. Coincide: **True**.
- `lgbm_logloss_optimal`: not run in this run, so not measured.

## Linear model: selected C per feature set

C chosen by the inner 5-fold group cross-validation on the train rows of each fit (round 3, full set: presence 10.0, binary_class 0.1). A different scikit-learn version can form the folds differently and so select a different C for some sets (also in `fit_metadata.csv`).

| feature_set | presence | binary_class |
|---|---|---|
| full | 10.000000 | 0.100000 |
| drop_group_G1_sed_bulk | 3.162278 | 0.316228 |
| drop_group_G2_luminosity | 3.162278 | 0.100000 |
| drop_group_G3_70um | 10.000000 | 0.316228 |
| drop_group_G4_cold_dust | 1.000000 | 0.100000 |
| only_group_G1_sed_bulk | 0.100000 | 0.316228 |
| only_group_G2_luminosity | 1.000000 | 0.316228 |
| only_group_G3_70um | 1.000000 | 0.316228 |
| only_group_G4_cold_dust | 0.100000 | 0.316228 |
| drop_feat_mass | 10.000000 | 0.100000 |
| drop_feat_temp | 10.000000 | 0.100000 |
| drop_feat_l_bol | 0.031623 | 0.100000 |
| drop_feat_t_bol | 0.100000 | 1.000000 |
| drop_feat_lratio | 10.000000 | 0.100000 |
| drop_feat_surf_dens | 3.162278 | 1.000000 |
| drop_feat_l_bol_over_mass | 10.000000 | 0.100000 |
| drop_feat_f70_1kpc | 10.000000 | 0.100000 |
| drop_feat_f160_1kpc | 10.000000 | 0.100000 |
| drop_feat_f250_1kpc | 1.000000 | 0.100000 |
| drop_feat_f350_1kpc | 1.000000 | 0.100000 |
| drop_feat_f500_1kpc | 10.000000 | 0.100000 |
| drop_feat_color_70_250 | 10.000000 | 0.100000 |
| drop_feat_color_250_350 | 1.000000 | 0.100000 |
| det70_only | 1.000000 | 0.316228 |
| full_minus_G3_plus_det70 | 10.000000 | 0.100000 |

## Pre-registered verdict (presence, validation)

Rule: a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of Delta log loss (leave-that-group-out minus full) lies above 0 for BOTH `lgbm_logloss_optimal` and `linear_l2_missing_ind`; it is *removal_improves* if it lies below 0 for both; otherwise *not_important*. The component-cluster interval is secondary and does not enter the verdict. Delta > 0: removing the group hurts.

| group | features | linear delta [block 95%] | linear [component 95%] | verdict |
|---|---|---|---|---|
| G1_sed_bulk | mass, temp, surf_dens | 0.0142 [0.0048, 0.0248] | [0.0053, 0.0230] | not_evaluated |
| G2_luminosity | l_bol, t_bol, lratio, l_bol_over_mass | 0.0034 [-0.0002, 0.0075] | [-0.0001, 0.0067] | not_evaluated |
| G3_70um | f70_1kpc, color_70_250 | -0.0009 [-0.0066, 0.0040] | [-0.0073, 0.0053] | not_evaluated |
| G4_cold_dust | f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350 | 0.0029 [-0.0004, 0.0061] | [-0.0011, 0.0067] | not_evaluated |

Groups called important: 0 of 4 (none).

## Full-set validation metrics (3-seed mean)

| task | model | n | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 |
|---|---|---|---|---|---|---|---|---|
| binary_class | linear_l2_missing_ind | 436 | 0.5628 | 0.5762 | 0.7259 | 0.1875 | 0.7339 | 0.6699 |
| binary_class | rf_logloss_optimal | 436 | 0.5656 | 0.5845 | 0.7043 | 0.1899 | 0.7370 | 0.6507 |
| presence | linear_l2_missing_ind | 1809 | 0.4904 | 0.4785 | 0.7295 | 0.1587 | 0.7761 | 0.6123 |
| presence | rf_logloss_optimal | 1809 | 0.4903 | 0.4697 | 0.7363 | 0.1597 | 0.7695 | 0.5840 |

| task | train base rate | validation base rate | constant-predictor log loss |
|---|---|---|---|
| presence | 0.2162 | 0.2427 | 0.5562 |
| binary_class | 0.4170 | 0.3188 | 0.6464 |

## Leave-one-group-out, all models (presence; descriptive for the random forest)

Delta log loss (feature set minus full), 3-seed mean, with the 0.5 degree sky-block 95% interval.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | n/a | 0.0142 [0.0048, 0.0248] | 0.0237 [0.0135, 0.0346] |
| drop_group_G2_luminosity | n/a | 0.0034 [-0.0002, 0.0075] | 0.0083 [0.0032, 0.0137] |
| drop_group_G3_70um | n/a | -0.0009 [-0.0066, 0.0040] | -0.0015 [-0.0050, 0.0019] |
| drop_group_G4_cold_dust | n/a | 0.0029 [-0.0004, 0.0061] | -0.0003 [-0.0049, 0.0041] |

## Leave-one-group-out, component-cluster intervals (presence; secondary scheme)

The same differences with the `component`-cluster bootstrap 95% interval (secondary; not in the verdict).

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | n/a | 0.0142 [0.0053, 0.0230] | 0.0237 [0.0144, 0.0332] |
| drop_group_G2_luminosity | n/a | 0.0034 [-0.0001, 0.0067] | 0.0083 [0.0035, 0.0132] |
| drop_group_G3_70um | n/a | -0.0009 [-0.0073, 0.0053] | -0.0015 [-0.0051, 0.0021] |
| drop_group_G4_cold_dust | n/a | 0.0029 [-0.0011, 0.0067] | -0.0003 [-0.0048, 0.0045] |

## Leave-one-group-out: Delta average precision (presence; descriptive)

Delta average precision (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | n/a | -0.0388 [-0.0662, -0.0130] | -0.0435 [-0.0628, -0.0209] |
| drop_group_G2_luminosity | n/a | -0.0105 [-0.0261, 0.0026] | -0.0381 [-0.0598, -0.0135] |
| drop_group_G3_70um | n/a | 0.0014 [-0.0153, 0.0199] | 0.0047 [-0.0077, 0.0158] |
| drop_group_G4_cold_dust | n/a | -0.0054 [-0.0134, 0.0020] | -0.0000 [-0.0121, 0.0141] |

## Leave-one-group-out: Delta ROC AUC (presence; descriptive)

Delta ROC AUC (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | n/a | -0.0250 [-0.0363, -0.0116] | -0.0505 [-0.0671, -0.0320] |
| drop_group_G2_luminosity | n/a | -0.0025 [-0.0094, 0.0045] | -0.0122 [-0.0204, -0.0044] |
| drop_group_G3_70um | n/a | 0.0051 [-0.0047, 0.0166] | 0.0007 [-0.0064, 0.0075] |
| drop_group_G4_cold_dust | n/a | -0.0034 [-0.0114, 0.0046] | 0.0015 [-0.0063, 0.0096] |

## Group-only sets (presence; descriptive)

Delta log loss vs full; positive: worse than the full set.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| only_group_G1_sed_bulk | n/a | 0.0181 [0.0052, 0.0307] | 0.0074 [-0.0018, 0.0160] |
| only_group_G2_luminosity | n/a | 0.0399 [0.0251, 0.0566] | 0.0348 [0.0226, 0.0482] |
| only_group_G3_70um | n/a | 0.0304 [0.0181, 0.0444] | 0.0395 [0.0280, 0.0518] |
| only_group_G4_cold_dust | n/a | 0.0517 [0.0343, 0.0707] | 0.0630 [0.0442, 0.0835] |

## 70 micron controls (presence; descriptive)

`det70_only`: a single 0/1 detection flag. `full_minus_G3_plus_det70`: the G3 values replaced by that flag. Delta log loss vs full.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| det70_only | n/a | 0.0351 [0.0199, 0.0519] | 0.0352 [0.0218, 0.0505] |
| full_minus_G3_plus_det70 | n/a | -0.0057 [-0.0104, -0.0014] | 0.0002 [-0.0026, 0.0029] |

## Leave-one-feature-out (presence; descriptive)

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_feat_mass | n/a | -0.0007 [-0.0019, 0.0005] | -0.0004 [-0.0021, 0.0012] |
| drop_feat_temp | n/a | -0.0007 [-0.0018, 0.0005] | 0.0004 [-0.0010, 0.0018] |
| drop_feat_l_bol | n/a | 0.0008 [-0.0016, 0.0032] | -0.0006 [-0.0023, 0.0011] |
| drop_feat_t_bol | n/a | 0.0041 [0.0007, 0.0075] | 0.0052 [0.0013, 0.0092] |
| drop_feat_lratio | n/a | -0.0000 [-0.0004, 0.0003] | 0.0003 [-0.0012, 0.0017] |
| drop_feat_surf_dens | n/a | 0.0134 [0.0052, 0.0221] | 0.0247 [0.0144, 0.0357] |
| drop_feat_l_bol_over_mass | n/a | -0.0002 [-0.0011, 0.0008] | -0.0007 [-0.0023, 0.0008] |
| drop_feat_f70_1kpc | n/a | -0.0044 [-0.0091, 0.0000] | -0.0019 [-0.0038, -0.0002] |
| drop_feat_f160_1kpc | n/a | -0.0001 [-0.0014, 0.0014] | -0.0001 [-0.0023, 0.0021] |
| drop_feat_f250_1kpc | n/a | 0.0006 [-0.0006, 0.0018] | -0.0009 [-0.0024, 0.0006] |
| drop_feat_f350_1kpc | n/a | 0.0001 [-0.0008, 0.0011] | 0.0003 [-0.0014, 0.0020] |
| drop_feat_f500_1kpc | n/a | 0.0002 [-0.0019, 0.0025] | -0.0005 [-0.0027, 0.0016] |
| drop_feat_color_70_250 | n/a | -0.0043 [-0.0070, -0.0016] | 0.0001 [-0.0022, 0.0024] |
| drop_feat_color_250_350 | n/a | 0.0004 [-0.0006, 0.0014] | -0.0005 [-0.0029, 0.0016] |

## Grouped permutation importance (descriptive)

Increase in validation log loss when a unit is permuted (rows jointly within a group), mean over 20 repeats, full models, seed 42.

### presence

| unit | unit_kind | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| G1_sed_bulk | group | 0.1135 | 0.0521 |
| G2_luminosity | group | 0.2434 | 0.0167 |
| G3_70um | group | 0.0398 | 0.0119 |
| G4_cold_dust | group | 0.1089 | 0.0056 |
| mass | feature | 0.0495 | -0.0005 |
| temp | feature | 0.0203 | 0.0007 |
| l_bol | feature | 0.2741 | 0.0013 |
| t_bol | feature | 0.0531 | 0.0125 |
| lratio | feature | 0.0004 | 0.0010 |
| surf_dens | feature | 0.0415 | 0.0566 |
| l_bol_over_mass | feature | 0.0052 | 0.0011 |
| f70_1kpc | feature | 0.0288 | 0.0032 |
| f160_1kpc | feature | 0.0011 | 0.0012 |
| f250_1kpc | feature | 1.4613 | -0.0004 |
| f350_1kpc | feature | 1.0005 | 0.0007 |
| f500_1kpc | feature | 0.0034 | 0.0016 |
| color_70_250 | feature | 0.0128 | 0.0035 |
| color_250_350 | feature | 0.1821 | 0.0006 |

### binary_class

| unit | unit_kind | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| G1_sed_bulk | group | 0.0915 | 0.0503 |
| G2_luminosity | group | 0.0414 | 0.0367 |
| G3_70um | group | -0.0012 | 0.0081 |
| G4_cold_dust | group | 0.0251 | 0.0021 |
| mass | feature | 0.0045 | -0.0001 |
| temp | feature | 0.0033 | 0.0001 |
| l_bol | feature | 0.0050 | -0.0004 |
| t_bol | feature | 0.0559 | 0.0190 |
| lratio | feature | 0.0017 | 0.0051 |
| surf_dens | feature | 0.0790 | 0.0504 |
| l_bol_over_mass | feature | 0.0019 | -0.0025 |
| f70_1kpc | feature | 0.0002 | 0.0010 |
| f160_1kpc | feature | -0.0000 | 0.0003 |
| f250_1kpc | feature | 0.0014 | -0.0009 |
| f350_1kpc | feature | 0.0004 | 0.0023 |
| f500_1kpc | feature | 0.0077 | -0.0005 |
| color_70_250 | feature | -0.0014 | 0.0047 |
| color_250_350 | feature | 0.0004 | -0.0005 |

## Binary class (descriptive only)

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | n/a | 0.0296 [0.0042, 0.0516] | 0.0347 [0.0156, 0.0529] |
| drop_group_G2_luminosity | n/a | 0.0054 [-0.0029, 0.0130] | 0.0046 [-0.0063, 0.0162] |
| drop_group_G3_70um | n/a | -0.0033 [-0.0068, 0.0002] | -0.0011 [-0.0067, 0.0048] |
| drop_group_G4_cold_dust | n/a | 0.0006 [-0.0069, 0.0079] | -0.0080 [-0.0139, -0.0018] |

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| only_group_G1_sed_bulk | n/a | 0.0235 [-0.0008, 0.0476] | 0.0071 [-0.0130, 0.0281] |
| only_group_G2_luminosity | n/a | 0.0424 [0.0105, 0.0721] | 0.0480 [0.0196, 0.0770] |
| only_group_G3_70um | n/a | 0.0479 [0.0192, 0.0734] | 0.0492 [0.0289, 0.0714] |
| only_group_G4_cold_dust | n/a | 0.0686 [0.0359, 0.0991] | 0.0798 [0.0517, 0.1058] |
| det70_only | n/a | 0.0435 [0.0146, 0.0681] | 0.0406 [0.0199, 0.0606] |
| full_minus_G3_plus_det70 | n/a | -0.0022 [-0.0046, -0.0001] | -0.0028 [-0.0062, 0.0003] |

## Notes

- The intervals reflect the finite validation sample (resampling sky blocks or components); they do not include the variability of the training set, nor the choice of the three fixed hyper-parameter settings.
- Hyper-parameters are the round-3 values and were not re-tuned per feature set; a set with fewer columns may be disadvantaged by that.
- Whether the seed-42 and 3-seed-mean statistics coincide for the two decision models is measured above (section 'Seed statistics check').
- Leave-one-feature-out, permutation importance, group-only sets, controls, the random forest and every binary-class number are descriptive only.
- Permuting a single flux column breaks its strong correlation with the neighbouring bands (and with the colours built from them); a linear model that relies on those correlations can therefore show a very large permutation increase for one band although the information is shared. Read the permutation tables together with the group-level and leave-one-out tables.

