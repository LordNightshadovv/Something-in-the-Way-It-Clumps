# Catalogue feature ablation: results (validation only)

Sample B, cell D, buffer 0, label version v3.2; fit on the train rows, scored on the validation rows. Plan: `plan.json` sha256 `72a17e9d4b935897d2c38fe5312156ffd209af6b46cb79b4acf0e5451cb4acb4`; inputs receipt sha256 `36d60a9bcc5a19aa572872f4dff277aefbbff7f861597b6bcd34f42d9a81168f`.
Run: 2026-12-09 15:24:46 UTC; CPU only, 2 CPUs, n_jobs 2; scikit-learn 1.6.1, LightGBM 4.6.0, numpy 2.4.6, pandas 2.2.3.

LightGBM version record: round 3 used 4.6.0; installed before this run: 4.6.0; action: none; installed after: 4.6.0; in use: 4.6.0.

## Reproduction gate (full set vs round 3)

The run stops only if a decision model (lgbm_logloss_optimal, linear_l2_missing_ind) fails the gate; a random-forest failure is a warning (plan revision 3).

| task | model | log loss (3-seed mean) | round 3 | |diff| | tolerance | same library versions | status |
|---|---|---|---|---|---|---|---|
| presence | lgbm_logloss_optimal | 0.488955 | 0.488955 | 0.000000 | 0.000001 | True | pass |
| presence | linear_l2_missing_ind | 0.490424 | 0.490365 | 0.000059 | 0.000500 | False | pass |
| presence | rf_logloss_optimal | 0.490254 | 0.490329 | 0.000076 | 0.003000 | False | pass |
| binary_class | lgbm_logloss_optimal | 0.561531 | 0.561531 | 0.000000 | 0.000001 | True | pass |
| binary_class | linear_l2_missing_ind | 0.562861 | 0.562823 | 0.000039 | 0.000500 | False | pass |
| binary_class | rf_logloss_optimal | 0.565638 | 0.565642 | 0.000004 | 0.003000 | False | pass |

CPU determinism (two identical full-set LightGBM fits, seed 42, tasks presence, binary_class, n_jobs 2): bit-identical = True. Against 4 threads (round 3): bit-identical = True, max |dp| 0.00e+00.

## Seed statistics check (measured)

- `lgbm_logloss_optimal` (presence): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 1.11e-16; the probability vectors of the 3 seed(s) differ by at most 0.00e+00. Coincide: **True**.
- `linear_l2_missing_ind` (presence): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 0.00e+00; the probability vectors of the 1 seed(s) differ by at most 0.00e+00. Coincide: **True**.
- `lgbm_logloss_optimal` (binary_class): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 1.11e-16; the probability vectors of the 3 seed(s) differ by at most 0.00e+00. Coincide: **True**.
- `linear_l2_missing_ind` (binary_class): over 25 feature sets and 75 comparisons, the seed-42 and 3-seed-mean statistics (log loss, average precision, ROC AUC) differ by at most 0.00e+00; the probability vectors of the 1 seed(s) differ by at most 0.00e+00. Coincide: **True**.

## Linear model: selected C per feature set

C chosen by the inner 5-fold group cross-validation on the train rows of each fit (round 3, full set: presence 10.0, binary_class 0.1). The folds are the round-3 `GroupKFold` split, pinned in the input zip and looked up by clump_id (plan revision 4), so a different scikit-learn / numpy version or CPU cannot change them (also in `fit_metadata.csv`).

| feature_set | presence | binary_class |
|---|---|---|
| full | 31.622777 | 0.100000 |
| drop_group_G1_sed_bulk | 1.000000 | 0.316228 |
| drop_group_G2_luminosity | 3.162278 | 0.100000 |
| drop_group_G3_70um | 10.000000 | 0.316228 |
| drop_group_G4_cold_dust | 3.162278 | 0.100000 |
| only_group_G1_sed_bulk | 0.100000 | 0.316228 |
| only_group_G2_luminosity | 1.000000 | 0.316228 |
| only_group_G3_70um | 100.000000 | 0.316228 |
| only_group_G4_cold_dust | 0.100000 | 0.316228 |
| drop_feat_mass | 10.000000 | 0.100000 |
| drop_feat_temp | 31.622777 | 0.100000 |
| drop_feat_l_bol | 3.162278 | 0.100000 |
| drop_feat_t_bol | 0.100000 | 1.000000 |
| drop_feat_lratio | 31.622777 | 0.100000 |
| drop_feat_surf_dens | 10.000000 | 1.000000 |
| drop_feat_l_bol_over_mass | 10.000000 | 0.100000 |
| drop_feat_f70_1kpc | 10.000000 | 0.100000 |
| drop_feat_f160_1kpc | 31.622777 | 0.100000 |
| drop_feat_f250_1kpc | 1.000000 | 0.100000 |
| drop_feat_f350_1kpc | 3.162278 | 0.100000 |
| drop_feat_f500_1kpc | 10.000000 | 0.100000 |
| drop_feat_color_70_250 | 10.000000 | 0.100000 |
| drop_feat_color_250_350 | 1.000000 | 0.100000 |
| det70_only | 1.000000 | 0.316228 |
| full_minus_G3_plus_det70 | 10.000000 | 0.316228 |

## Pre-registered verdict (presence, validation)

Rule: a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of Delta log loss (leave-that-group-out minus full) lies above 0 for BOTH `lgbm_logloss_optimal` and `linear_l2_missing_ind`; it is *removal_improves* if it lies below 0 for both; otherwise *not_important*. The component-cluster interval is secondary and does not enter the verdict. Delta > 0: removing the group hurts.

| group | features | lgbm delta [block 95%] | lgbm [component 95%] | linear delta [block 95%] | linear [component 95%] | verdict |
|---|---|---|---|---|---|---|
| G1_sed_bulk | mass, temp, surf_dens | 0.0173 [0.0086, 0.0278] | [0.0084, 0.0264] | 0.0144 [0.0050, 0.0250] | [0.0055, 0.0232] | important |
| G2_luminosity | l_bol, t_bol, lratio, l_bol_over_mass | 0.0033 [-0.0001, 0.0070] | [-0.0003, 0.0064] | 0.0033 [-0.0004, 0.0075] | [-0.0002, 0.0067] | not_important |
| G3_70um | f70_1kpc, color_70_250 | 0.0011 [-0.0030, 0.0048] | [-0.0024, 0.0048] | -0.0009 [-0.0065, 0.0040] | [-0.0072, 0.0053] | not_important |
| G4_cold_dust | f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350 | -0.0022 [-0.0047, 0.0002] | [-0.0049, 0.0006] | 0.0029 [-0.0004, 0.0062] | [-0.0011, 0.0068] | not_important |

Groups called important: 1 of 4 (G1_sed_bulk).

## Full-set validation metrics (3-seed mean)

| task | model | n | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 |
|---|---|---|---|---|---|---|---|---|
| binary_class | lgbm_logloss_optimal | 436 | 0.5615 | 0.5771 | 0.7140 | 0.1881 | 0.7500 | 0.6808 |
| binary_class | linear_l2_missing_ind | 436 | 0.5629 | 0.5762 | 0.7259 | 0.1876 | 0.7339 | 0.6699 |
| binary_class | rf_logloss_optimal | 436 | 0.5656 | 0.5844 | 0.7043 | 0.1899 | 0.7355 | 0.6494 |
| presence | lgbm_logloss_optimal | 1809 | 0.4890 | 0.4744 | 0.7382 | 0.1594 | 0.7706 | 0.5871 |
| presence | linear_l2_missing_ind | 1809 | 0.4904 | 0.4796 | 0.7293 | 0.1588 | 0.7761 | 0.6123 |
| presence | rf_logloss_optimal | 1809 | 0.4903 | 0.4693 | 0.7365 | 0.1597 | 0.7678 | 0.5808 |

| task | train base rate | validation base rate | constant-predictor log loss |
|---|---|---|---|
| presence | 0.2162 | 0.2427 | 0.5562 |
| binary_class | 0.4170 | 0.3188 | 0.6464 |

## Leave-one-group-out, all models (presence; descriptive for the random forest)

Delta log loss (feature set minus full), 3-seed mean, with the 0.5 degree sky-block 95% interval.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | 0.0173 [0.0086, 0.0278] | 0.0144 [0.0050, 0.0250] | 0.0241 [0.0140, 0.0350] |
| drop_group_G2_luminosity | 0.0033 [-0.0001, 0.0070] | 0.0033 [-0.0004, 0.0075] | 0.0084 [0.0035, 0.0137] |
| drop_group_G3_70um | 0.0011 [-0.0030, 0.0048] | -0.0009 [-0.0065, 0.0040] | -0.0016 [-0.0047, 0.0016] |
| drop_group_G4_cold_dust | -0.0022 [-0.0047, 0.0002] | 0.0029 [-0.0004, 0.0062] | -0.0002 [-0.0049, 0.0044] |

## Leave-one-group-out, component-cluster intervals (presence; secondary scheme)

The same differences with the `component`-cluster bootstrap 95% interval (secondary; not in the verdict).

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | 0.0173 [0.0084, 0.0264] | 0.0144 [0.0055, 0.0232] | 0.0241 [0.0149, 0.0338] |
| drop_group_G2_luminosity | 0.0033 [-0.0003, 0.0064] | 0.0033 [-0.0002, 0.0067] | 0.0084 [0.0036, 0.0132] |
| drop_group_G3_70um | 0.0011 [-0.0024, 0.0048] | -0.0009 [-0.0072, 0.0053] | -0.0016 [-0.0052, 0.0020] |
| drop_group_G4_cold_dust | -0.0022 [-0.0049, 0.0006] | 0.0029 [-0.0011, 0.0068] | -0.0002 [-0.0046, 0.0046] |

## Leave-one-group-out: Delta average precision (presence; descriptive)

Delta average precision (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | -0.0365 [-0.0602, -0.0088] | -0.0405 [-0.0668, -0.0154] | -0.0439 [-0.0640, -0.0210] |
| drop_group_G2_luminosity | -0.0048 [-0.0241, 0.0168] | -0.0117 [-0.0268, 0.0022] | -0.0377 [-0.0605, -0.0130] |
| drop_group_G3_70um | 0.0003 [-0.0130, 0.0166] | 0.0002 [-0.0156, 0.0189] | 0.0046 [-0.0079, 0.0157] |
| drop_group_G4_cold_dust | 0.0022 [-0.0100, 0.0159] | -0.0063 [-0.0140, 0.0020] | 0.0017 [-0.0107, 0.0158] |

## Leave-one-group-out: Delta ROC AUC (presence; descriptive)

Delta ROC AUC (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | -0.0398 [-0.0582, -0.0207] | -0.0254 [-0.0370, -0.0119] | -0.0513 [-0.0680, -0.0320] |
| drop_group_G2_luminosity | -0.0052 [-0.0109, -0.0001] | -0.0024 [-0.0095, 0.0049] | -0.0125 [-0.0205, -0.0048] |
| drop_group_G3_70um | -0.0021 [-0.0103, 0.0064] | 0.0051 [-0.0046, 0.0165] | 0.0010 [-0.0057, 0.0075] |
| drop_group_G4_cold_dust | 0.0042 [-0.0005, 0.0085] | -0.0032 [-0.0112, 0.0049] | 0.0008 [-0.0068, 0.0091] |

## Group-only sets (presence; descriptive)

Delta log loss vs full; positive: worse than the full set.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| only_group_G1_sed_bulk | 0.0055 [-0.0021, 0.0133] | 0.0181 [0.0051, 0.0307] | 0.0075 [-0.0018, 0.0162] |
| only_group_G2_luminosity | 0.0304 [0.0190, 0.0428] | 0.0398 [0.0251, 0.0565] | 0.0348 [0.0224, 0.0484] |
| only_group_G3_70um | 0.0328 [0.0224, 0.0452] | 0.0303 [0.0181, 0.0443] | 0.0395 [0.0280, 0.0518] |
| only_group_G4_cold_dust | 0.0539 [0.0383, 0.0717] | 0.0516 [0.0342, 0.0708] | 0.0631 [0.0442, 0.0836] |

## 70 micron controls (presence; descriptive)

`det70_only`: a single 0/1 detection flag. `full_minus_G3_plus_det70`: the G3 values replaced by that flag. Delta log loss vs full.

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| det70_only | 0.0367 [0.0238, 0.0514] | 0.0351 [0.0198, 0.0519] | 0.0353 [0.0219, 0.0506] |
| full_minus_G3_plus_det70 | -0.0004 [-0.0036, 0.0027] | -0.0058 [-0.0105, -0.0014] | 0.0004 [-0.0023, 0.0029] |

## Leave-one-feature-out (presence; descriptive)

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_feat_mass | 0.0001 [-0.0000, 0.0002] | -0.0008 [-0.0020, 0.0007] | -0.0008 [-0.0024, 0.0007] |
| drop_feat_temp | 0.0003 [-0.0003, 0.0009] | -0.0006 [-0.0019, 0.0007] | 0.0005 [-0.0008, 0.0018] |
| drop_feat_l_bol | 0.0003 [-0.0006, 0.0013] | 0.0013 [-0.0010, 0.0041] | -0.0003 [-0.0018, 0.0012] |
| drop_feat_t_bol | 0.0037 [0.0003, 0.0074] | 0.0040 [0.0005, 0.0076] | 0.0051 [0.0014, 0.0090] |
| drop_feat_lratio | 0.0004 [-0.0002, 0.0010] | 0.0000 [-0.0003, 0.0003] | 0.0002 [-0.0012, 0.0015] |
| drop_feat_surf_dens | 0.0188 [0.0101, 0.0296] | 0.0132 [0.0051, 0.0215] | 0.0245 [0.0144, 0.0351] |
| drop_feat_l_bol_over_mass | -0.0002 [-0.0006, 0.0002] | -0.0003 [-0.0013, 0.0009] | -0.0006 [-0.0021, 0.0009] |
| drop_feat_f70_1kpc | -0.0007 [-0.0025, 0.0012] | -0.0046 [-0.0092, -0.0002] | -0.0016 [-0.0034, 0.0001] |
| drop_feat_f160_1kpc | -0.0007 [-0.0025, 0.0009] | 0.0001 [-0.0013, 0.0015] | -0.0001 [-0.0024, 0.0020] |
| drop_feat_f250_1kpc | -0.0002 [-0.0007, 0.0003] | 0.0005 [-0.0008, 0.0019] | -0.0009 [-0.0026, 0.0007] |
| drop_feat_f350_1kpc | -0.0002 [-0.0007, 0.0004] | 0.0001 [-0.0009, 0.0012] | 0.0005 [-0.0011, 0.0022] |
| drop_feat_f500_1kpc | -0.0011 [-0.0027, 0.0004] | 0.0001 [-0.0021, 0.0023] | -0.0004 [-0.0024, 0.0016] |
| drop_feat_color_70_250 | -0.0001 [-0.0017, 0.0014] | -0.0043 [-0.0071, -0.0016] | 0.0007 [-0.0015, 0.0027] |
| drop_feat_color_250_350 | 0.0003 [-0.0001, 0.0006] | 0.0004 [-0.0008, 0.0016] | -0.0005 [-0.0027, 0.0015] |

## Grouped permutation importance (descriptive)

Increase in validation log loss when a unit is permuted (rows jointly within a group), mean over 20 repeats, full models, seed 42.

### presence

| unit | unit_kind | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|---|
| G1_sed_bulk | group | 0.0634 | 0.1217 | 0.0514 |
| G2_luminosity | group | 0.0097 | 0.2681 | 0.0166 |
| G3_70um | group | 0.0163 | 0.0408 | 0.0115 |
| G4_cold_dust | group | 0.0000 | 0.1069 | 0.0064 |
| mass | feature | 0.0000 | 0.0552 | -0.0010 |
| temp | feature | 0.0001 | 0.0236 | 0.0013 |
| l_bol | feature | -0.0009 | 0.2999 | 0.0011 |
| t_bol | feature | 0.0108 | 0.0548 | 0.0138 |
| lratio | feature | 0.0010 | 0.0002 | 0.0010 |
| surf_dens | feature | 0.0618 | 0.0411 | 0.0537 |
| l_bol_over_mass | feature | 0.0003 | 0.0055 | 0.0012 |
| f70_1kpc | feature | 0.0023 | 0.0264 | 0.0032 |
| f160_1kpc | feature | -0.0002 | 0.0014 | 0.0010 |
| f250_1kpc | feature | -0.0011 | 1.9595 | -0.0003 |
| f350_1kpc | feature | 0.0000 | 1.4521 | 0.0003 |
| f500_1kpc | feature | 0.0006 | 0.0038 | 0.0013 |
| color_70_250 | feature | 0.0069 | 0.0127 | 0.0026 |
| color_250_350 | feature | 0.0001 | 0.2688 | 0.0008 |

### binary_class

| unit | unit_kind | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|---|
| G1_sed_bulk | group | 0.0742 | 0.0894 | 0.0515 |
| G2_luminosity | group | 0.0197 | 0.0443 | 0.0300 |
| G3_70um | group | 0.0147 | -0.0010 | 0.0071 |
| G4_cold_dust | group | 0.0001 | 0.0232 | 0.0023 |
| mass | feature | 0.0004 | 0.0032 | 0.0003 |
| temp | feature | -0.0004 | 0.0026 | -0.0002 |
| l_bol | feature | 0.0006 | 0.0044 | 0.0007 |
| t_bol | feature | 0.0183 | 0.0538 | 0.0212 |
| lratio | feature | -0.0001 | 0.0027 | 0.0051 |
| surf_dens | feature | 0.0689 | 0.0873 | 0.0515 |
| l_bol_over_mass | feature | 0.0002 | 0.0025 | -0.0023 |
| f70_1kpc | feature | 0.0045 | 0.0002 | 0.0019 |
| f160_1kpc | feature | 0.0007 | 0.0006 | 0.0002 |
| f250_1kpc | feature | -0.0004 | 0.0018 | -0.0009 |
| f350_1kpc | feature | 0.0000 | 0.0002 | 0.0022 |
| f500_1kpc | feature | 0.0003 | 0.0070 | -0.0009 |
| color_70_250 | feature | 0.0037 | -0.0015 | 0.0036 |
| color_250_350 | feature | -0.0009 | 0.0004 | -0.0006 |

## Binary class (descriptive only)

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| drop_group_G1_sed_bulk | 0.0387 [0.0126, 0.0628] | 0.0296 [0.0044, 0.0517] | 0.0347 [0.0158, 0.0529] |
| drop_group_G2_luminosity | 0.0050 [-0.0038, 0.0138] | 0.0054 [-0.0029, 0.0129] | 0.0046 [-0.0063, 0.0161] |
| drop_group_G3_70um | -0.0003 [-0.0071, 0.0066] | -0.0034 [-0.0069, 0.0002] | -0.0011 [-0.0068, 0.0048] |
| drop_group_G4_cold_dust | -0.0021 [-0.0078, 0.0037] | 0.0006 [-0.0070, 0.0078] | -0.0077 [-0.0138, -0.0014] |

| feature_set | lgbm_logloss_optimal | linear_l2_missing_ind | rf_logloss_optimal |
|---|---|---|---|
| only_group_G1_sed_bulk | 0.0105 [-0.0117, 0.0325] | 0.0235 [-0.0008, 0.0476] | 0.0071 [-0.0130, 0.0281] |
| only_group_G2_luminosity | 0.0396 [0.0126, 0.0659] | 0.0423 [0.0104, 0.0721] | 0.0476 [0.0190, 0.0765] |
| only_group_G3_70um | 0.0479 [0.0251, 0.0689] | 0.0479 [0.0191, 0.0733] | 0.0494 [0.0290, 0.0716] |
| only_group_G4_cold_dust | 0.0806 [0.0528, 0.1083] | 0.0686 [0.0358, 0.0991] | 0.0798 [0.0516, 0.1059] |
| det70_only | 0.0452 [0.0237, 0.0652] | 0.0435 [0.0146, 0.0681] | 0.0406 [0.0199, 0.0605] |
| full_minus_G3_plus_det70 | -0.0003 [-0.0060, 0.0050] | -0.0035 [-0.0063, -0.0008] | -0.0027 [-0.0062, 0.0004] |

## Notes

- The intervals reflect the finite validation sample (resampling sky blocks or components); they do not include the variability of the training set, nor the choice of the three fixed hyper-parameter settings.
- Hyper-parameters are the round-3 values and were not re-tuned per feature set; a set with fewer columns may be disadvantaged by that.
- Whether the seed-42 and 3-seed-mean statistics coincide for the two decision models is measured above (section 'Seed statistics check').
- Leave-one-feature-out, permutation importance, group-only sets, controls, the random forest and every binary-class number are descriptive only.
- Permuting a single flux column breaks its strong correlation with the neighbouring bands (and with the colours built from them); a linear model that relies on those correlations can therefore show a very large permutation increase for one band although the information is shared. Read the permutation tables together with the group-level and leave-one-out tables.

