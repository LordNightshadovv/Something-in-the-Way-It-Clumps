# Round 2 / round 3 scoring: metrics and paired bootstrap (test)

Plan `Policies/round2_round3_test_plan_v1.json` sha256 `079ebd02d4dd09971ae486e6d0e5de3cb75c9f9cbbff7256c27dae9543fae5f5`; git HEAD `e0c223a70f761510a96c9d3431c26f53f937d714`; bootstrap: 2000 replicates, seeds cluster 20261201, iid 20261202, 95% percentile, schemes ['cluster', 'iid'].

Difference = first - second; log loss, RMSE, MAE, Brier: lower is better (negative favours the first model); AP and ROC AUC: higher is better. Primary interval: paired cluster bootstrap over `shared_entity_component_id`; iid shown for comparison.

## C1

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | binary_class | shared | 647 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.6597 | 0.6633 | -0.0036 | [-0.0286, +0.0199] | no | [-0.0278, +0.0199] |
| B | binary_class | shared | 648 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.6627 | 0.6649 | -0.0021 | [-0.0271, +0.0215] | no | [-0.0263, +0.0224] |
| A | presence | shared | 2471 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.4799 | 0.5015 | -0.0215 | [-0.0319, -0.0109] | **yes** | [-0.0319, -0.0111] |
| B | presence | shared | 2473 | img3:allsub__gray__convnext_tiny__field_target | cat3:lgbm_logloss_optimal | 0.4794 | 0.5018 | -0.0224 | [-0.0329, -0.0116] | **yes** | [-0.0328, -0.0122] |

## C2

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | binary_class | own_image | 831 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.6597 | 0.6561 | +0.0036 | [-0.0159, +0.0225] | no | [-0.0160, +0.0225] |
| B | binary_class | own_image | 833 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.6618 | 0.6572 | +0.0046 | [-0.0146, +0.0232] | no | [-0.0142, +0.0234] |
| A | mean_class | own_image | 831 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4520 | 0.4507 | +0.0013 | [-0.0069, +0.0091] | no | [-0.0069, +0.0088] |
| B | mean_class | own_image | 833 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4521 | 0.4506 | +0.0015 | [-0.0064, +0.0091] | no | [-0.0062, +0.0092] |
| A | presence | own_image | 3295 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4744 | 0.5339 | -0.0595 | [-0.0711, -0.0474] | **yes** | [-0.0705, -0.0477] |
| B | presence | own_image | 3299 | img3:allsub__gray__convnext_tiny__field_target | img3:ctrl_bright_ell__allsub | 0.4738 | 0.5339 | -0.0600 | [-0.0724, -0.0483] | **yes** | [-0.0717, -0.0482] |

## C3

| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | presence | shared | 2471 | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | 0.5050 | 0.5015 | +0.0035 | [-0.0105, +0.0154] | no | [-0.0093, +0.0166] |
| A | presence | shared | 2471 | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | 0.5050 | 0.4799 | +0.0250 | [+0.0121, +0.0374] | **yes** | [+0.0118, +0.0379] |
| A | presence | shared | 2471 | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | 0.5025 | 0.5015 | +0.0010 | [-0.0120, +0.0125] | no | [-0.0115, +0.0137] |
| A | presence | shared | 2471 | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | 0.5025 | 0.4799 | +0.0225 | [+0.0095, +0.0343] | **yes** | [+0.0099, +0.0348] |
| B | presence | shared | 2473 | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | 0.5045 | 0.5018 | +0.0027 | [-0.0102, +0.0162] | no | [-0.0102, +0.0160] |
| B | presence | shared | 2473 | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | 0.5045 | 0.4794 | +0.0251 | [+0.0121, +0.0377] | **yes** | [+0.0122, +0.0377] |
| B | presence | shared | 2473 | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | 0.5019 | 0.5018 | +0.0001 | [-0.0122, +0.0129] | no | [-0.0124, +0.0123] |
| B | presence | shared | 2473 | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | 0.5019 | 0.4794 | +0.0225 | [+0.0097, +0.0346] | **yes** | [+0.0104, +0.0349] |

## C3 side by side: validation versus test (log loss, presence)

| sample | first | second | validation diff | validation 95% cluster | test diff | test 95% cluster |
|---|---|---|---|---|---|---|
| A | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | -0.0119 | [-0.0239, -0.0001] | +0.0035 | [-0.0105, +0.0154] |
| A | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | -0.0056 | [-0.0186, +0.0066] | +0.0250 | [+0.0121, +0.0374] |
| A | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | -0.0192 | [-0.0313, -0.0074] | +0.0010 | [-0.0120, +0.0125] |
| A | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | -0.0130 | [-0.0259, -0.0004] | +0.0225 | [+0.0095, +0.0343] |
| B | img3:ctrl_bright_ell__nosub | cat3:lgbm_logloss_optimal | -0.0136 | [-0.0263, -0.0015] | +0.0027 | [-0.0102, +0.0162] |
| B | img3:ctrl_bright_ell__nosub | img3:allsub__gray__convnext_tiny__field_target | -0.0068 | [-0.0197, +0.0061] | +0.0251 | [+0.0121, +0.0377] |
| B | img3:ctrl_bright_ell__v1 | cat3:lgbm_logloss_optimal | -0.0198 | [-0.0319, -0.0077] | +0.0001 | [-0.0122, +0.0129] |
| B | img3:ctrl_bright_ell__v1 | img3:allsub__gray__convnext_tiny__field_target | -0.0130 | [-0.0260, -0.0004] | +0.0225 | [+0.0097, +0.0346] |

## Main metric per model

### round 2, binary_class (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:lightgbm | 0.6640 |
| A | own_cat_r2_shared_A | 2 | cat2:lightgbm | 0.6643 |
| A | own_image | 6 | img2:brightness_allsub__brightness | 0.6561 |
| A | shared_A | 8 | img2:convnext_tiny__field_target | 0.6589 |
| B | own_cat_r2_shared_B | 2 | cat2:lightgbm | 0.6640 |
| B | own_image | 6 | img2:brightness_allsub__brightness | 0.6572 |
| B | shared_B | 8 | img2:convnext_tiny__field_target | 0.6611 |

### round 2, mean_class (rmse)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:lightgbm | 0.4520 |
| A | own_cat_r2_shared_A | 2 | cat2:lightgbm | 0.4519 |
| A | own_image | 6 | img2:convnext_tiny__field_target | 0.4494 |
| A | shared_A | 8 | img2:convnext_tiny__field_target | 0.4458 |
| B | own_cat_r2_shared_B | 2 | cat2:lightgbm | 0.4520 |
| B | own_image | 6 | img2:convnext_tiny__field_target | 0.4495 |
| B | shared_B | 8 | img2:convnext_tiny__field_target | 0.4463 |

### round 2, presence (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| - | own_cat_r2_own | 2 | cat2:random_forest | 0.5755 |
| A | own_cat_r2_shared_A | 2 | cat2:random_forest | 0.5676 |
| A | own_image | 6 | img2:convnext_tiny__field_target | 0.4718 |
| A | shared_A | 8 | img2:convnext_tiny__field_target | 0.4772 |
| B | own_cat_r2_shared_B | 2 | cat2:random_forest | 0.5510 |
| B | own_image | 6 | img2:convnext_tiny__field_target | 0.4717 |
| B | shared_B | 8 | img2:convnext_tiny__field_target | 0.4771 |

### round 3, binary_class (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_cat_r3 | 5 | cat3:rf_logloss_optimal | 0.6639 |
| A | own_image | 11 | img3:ctrl_bright_ell__allsub | 0.6561 |
| A | shared | 16 | img3:allsub__gray__convnext_tiny__field_target | 0.6597 |
| B | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.6643 |
| B | own_image | 11 | img3:ctrl_bright_ell__allsub | 0.6572 |
| B | shared | 16 | img3:ctrl_bright_ell__allsub | 0.6624 |

### round 3, mean_class (rmse)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_image | 11 | img3:ctrl_bright_ell__allsub | 0.4507 |
| B | own_image | 11 | img3:ctrl_bright_ell__allsub | 0.4506 |

### round 3, presence (log_loss)

| sample | cohort | n models | best model | best value |
|---|---|---|---|---|
| A | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.5012 |
| A | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.4744 |
| A | shared | 16 | img3:allsub__gray__convnext_tiny__field_target | 0.4799 |
| B | own_cat_r3 | 5 | cat3:lgbm_logloss_optimal | 0.5015 |
| B | own_image | 11 | img3:allsub__gray__convnext_tiny__field_target | 0.4738 |
| B | shared | 16 | img3:allsub__gray__convnext_tiny__field_target | 0.4794 |

Every model's every metric with intervals: `metrics_by_model.csv`; every pair (primary and secondary): `paired_differences.csv`.
