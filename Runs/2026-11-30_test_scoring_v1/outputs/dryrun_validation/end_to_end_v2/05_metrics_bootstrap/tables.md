# Round 2 / round 3 scoring: metrics and paired bootstrap (validation - DRY RUN, validation numbers)

Plan `Policies/round2_round3_test_plan_v1.json` sha256 `1f89b8744598a84526f204f5d54424e0a542a3d480c9cb1129608467d3aa01d2`; git HEAD `e2348b069ad2eba66453bb100246e3d6506a15f1`; bootstrap: 2000 replicates, seeds cluster 20261201, iid 20261202, 95% percentile, schemes ['cluster', 'iid'].

Difference = first - second; log loss, RMSE, MAE, Brier: lower is better (negative favours the first model); AP and ROC AUC: higher is better. Primary interval: paired cluster bootstrap over `shared_entity_component_id`; iid shown for comparison.

## C1

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | binary_class | shared | 428 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.5454 | 0.5576 | -0.0122 | [-0.0369, +0.0133] | no | [-0.0379, +0.0137] |
| B | binary_class | shared | 436 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.5440 | 0.5615 | -0.0176 | [-0.0426, +0.0086] | no | [-0.0425, +0.0070] |
| A | presence | shared | 1790 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.4802 | 0.4865 | -0.0062 | [-0.0177, +0.0057] | no | [-0.0182, +0.0060] |
| B | presence | shared | 1809 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.4821 | 0.4890 | -0.0068 | [-0.0182, +0.0045] | no | [-0.0179, +0.0051] |

## C2

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | binary_class | own_image | 561 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.5624 | 0.5724 | -0.0100 | [-0.0335, +0.0126] | no | [-0.0331, +0.0116] |
| B | binary_class | own_image | 569 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.5614 | 0.5708 | -0.0094 | [-0.0324, +0.0140] | no | [-0.0337, +0.0145] |
| A | mean_class | own_image | 561 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4221 | 0.4286 | -0.0064 | [-0.0182, +0.0039] | no | [-0.0172, +0.0037] |
| B | mean_class | own_image | 569 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4214 | 0.4280 | -0.0067 | [-0.0177, +0.0037] | no | [-0.0180, +0.0038] |
| A | presence | own_image | 2728 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4386 | 0.4648 | -0.0262 | [-0.0383, -0.0156] | **yes** | [-0.0378, -0.0156] |
| B | presence | own_image | 2759 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4392 | 0.4660 | -0.0268 | [-0.0383, -0.0154] | **yes** | [-0.0385, -0.0156] |

## C3

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | presence | shared | 1790 | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | 0.4746 | 0.4865 | -0.0119 | [-0.0239, -0.0001] | **yes** | [-0.0244, +0.0002] |
| A | presence | shared | 1790 | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | 0.4746 | 0.4802 | -0.0056 | [-0.0186, +0.0066] | no | [-0.0183, +0.0071] |
| A | presence | shared | 1790 | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | 0.4673 | 0.4865 | -0.0192 | [-0.0313, -0.0074] | **yes** | [-0.0315, -0.0071] |
| A | presence | shared | 1790 | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | 0.4673 | 0.4802 | -0.0130 | [-0.0259, -0.0004] | **yes** | [-0.0254, -0.0002] |
| B | presence | shared | 1809 | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | 0.4753 | 0.4890 | -0.0136 | [-0.0263, -0.0015] | **yes** | [-0.0256, -0.0014] |
| B | presence | shared | 1809 | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | 0.4753 | 0.4821 | -0.0068 | [-0.0197, +0.0061] | no | [-0.0199, +0.0053] |
| B | presence | shared | 1809 | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | 0.4692 | 0.4890 | -0.0198 | [-0.0319, -0.0077] | **yes** | [-0.0322, -0.0074] |
| B | presence | shared | 1809 | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | 0.4692 | 0.4821 | -0.0130 | [-0.0260, -0.0004] | **yes** | [-0.0254, -0.0007] |

## C3 side by side: validation versus test (log loss, presence)

| sample | first | second | validation diff | validation 95% cluster | test diff | test 95% cluster |
|---|---|---|---|---|---|---|
| A | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | -0.0119 | [-0.0239, -0.0001] | n/a | n/a |
| A | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | -0.0056 | [-0.0186, +0.0066] | n/a | n/a |
| A | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | -0.0192 | [-0.0313, -0.0074] | n/a | n/a |
| A | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | -0.0130 | [-0.0259, -0.0004] | n/a | n/a |
| B | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | -0.0136 | [-0.0263, -0.0015] | n/a | n/a |
| B | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | -0.0068 | [-0.0197, +0.0061] | n/a | n/a |
| B | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | -0.0198 | [-0.0319, -0.0077] | n/a | n/a |
| B | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | -0.0130 | [-0.0260, -0.0004] | n/a | n/a |

## Main metric per model

### round 2, binary_class (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:lightgbm | 0.5613 |
| A | own_cat_r2_shared_A | 2 | cat2:lightgbm | 0.5594 |
| A | own_image | 6 | img2:convnext_tiny__field_target | 0.5515 |
| A | shared_A | 8 | img2:convnext_tiny__field_target | 0.5355 |
| B | own_cat_r2_shared_B | 2 | cat2:lightgbm | 0.5613 |
| B | own_image | 6 | img2:convnext_tiny__field_target | 0.5520 |
| B | shared_B | 8 | img2:convnext_tiny__field_target | 0.5360 |

### round 2, mean_class (rmse)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:lightgbm | 0.4189 |
| A | own_cat_r2_shared_A | 2 | cat2:random_forest | 0.4184 |
| A | own_image | 6 | img2:convnext_tiny__field_target | 0.4154 |
| A | shared_A | 8 | img2:convnext_tiny__field_target | 0.4088 |
| B | own_cat_r2_shared_B | 2 | cat2:lightgbm | 0.4189 |
| B | own_image | 6 | img2:convnext_tiny__field_target | 0.4154 |
| B | shared_B | 8 | img2:convnext_tiny__field_target | 0.4088 |

### round 2, presence (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:random_forest | 0.5044 |
| A | own_cat_r2_shared_A | 2 | cat2:random_forest | 0.5062 |
| A | own_image | 6 | img2:brightness__brightness | 0.4336 |
| A | shared_A | 8 | img2:brightness__brightness | 0.4689 |
| B | own_cat_r2_shared_B | 2 | cat2:random_forest | 0.5422 |
| B | own_image | 6 | img2:brightness__brightness | 0.4342 |
| B | shared_B | 8 | img2:brightness__brightness | 0.4705 |

### round 3, binary_class (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.5606 |
| A | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.5624 |
| A | shared | 16 | img3:allsub__gray__convnext_tiny__field_target | 0.5454 |
| B | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.5637 |
| B | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.5614 |
| B | shared | 16 | img3:allsub__gray__convnext_tiny__field_target | 0.5440 |

### round 3, mean_class (rmse)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.4221 |
| B | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.4214 |

### round 3, presence (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.4884 |
| A | own_image | 11 | img3:ctrl_bright_ell__v1 | 0.4327 |
| A | shared | 16 | img3:ctrl_bright_ell__v1 | 0.4673 |
| B | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.4890 |
| B | own_image | 11 | img3:ctrl_bright_ell__v1 | 0.4333 |
| B | shared | 16 | img3:ctrl_bright_ell__v1 | 0.4692 |

Every model's every metric with intervals: `metrics_by_model.csv`; every pair (primary and secondary): `paired_differences.csv`.
