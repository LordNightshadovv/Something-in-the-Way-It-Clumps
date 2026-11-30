### anomalous configuration, before / after (area none and logN)

| task | mode | area | metric | frozen | patched | change | selected penalty frozen -> patched | at edge frozen -> patched |
|---|---|---|---|---:|---:|---:|---|---|
| binary_class | - | logN | log_loss | 0.6658 | 0.5575 | -0.1083 | 100 -> 1 | True -> False |
| binary_class | - | none | log_loss | 0.6659 | 0.5575 | -0.1084 | 100 -> 1 | True -> False |
| mean_class | clipped | logN | rmse | 0.4237 | 0.4199 | -0.0037 | 10 -> 3.16228 | False -> False |
| mean_class | clipped | none | rmse | 0.4237 | 0.4199 | -0.0038 | 10 -> 3.16228 | False -> False |
| mean_class | unclipped | logN | rmse | 0.8946 | 0.4203 | -0.4743 | 100 -> 10 | True -> False |
| mean_class | unclipped | none | rmse | 0.8958 | 0.4204 | -0.4755 | 100 -> 10 | True -> False |
| presence | - | logN | log_loss | 0.4679 | 0.4459 | -0.0220 | 3.16228 -> 1 | False -> False |
| presence | - | none | log_loss | 0.4679 | 0.4459 | -0.0220 | 3.16228 -> 1 | False -> False |

### all other ResNet-18 configurations whose selected result changed: change of the metric (patched - frozen)

| task / mode | n changed | median | min | max | improved | worse |
|---|---:|---:|---:|---:|---:|---:|
| binary_class  | 60 | -0.0009 | -0.0060 | +0.0026 | 38 | 22 |
| mean_class clipped | 60 | -0.0003 | -0.0010 | +0.0013 | 50 | 10 |
| mean_class unclipped | 60 | -0.0004 | -0.0041 | +0.0013 | 52 | 8 |
| presence  | 60 | -0.0010 | -0.0044 | +0.0001 | 57 | 3 |

### paired differences of ResNet-18 configurations (minimum / maximum over the rows; `n` rows; intervals excluding zero (cluster 95%) in brackets)

| comparison | task | frozen min / max [excl. 0] | patched min / max [excl. 0] | frozen without the anomalous config min / max | patched without it min / max |
|---|---|---|---|---|---|
| rep_gray_imagenet_minus_gray | presence | +0.005 / +0.023 [2/4] | +0.002 / +0.005 [0/4] | +0.005 / +0.005 | +0.005 / +0.005 |
| rep_gray_imagenet_minus_gray | binary_class | +0.004 / +0.104 [2/4] | -0.006 / +0.002 [0/4] | +0.004 / +0.004 | +0.002 / +0.002 |
| rep_gray_imagenet_minus_gray | mean_class | -0.003 / +0.471 [2/8] | -0.003 / -0.003 [0/8] | -0.003 / -0.002 | -0.003 / -0.003 |
| ridge_clipped_minus_unclipped | mean_class | -0.472 / +0.000 [12/62] | -0.000 / +0.000 [2/62] | -0.004 / +0.000 | -0.000 / +0.000 |
| norm_allsub_minus_v1 | presence | -0.016 / +0.011 [2/24] | +0.002 / +0.010 [5/24] | -0.000 / +0.011 | +0.002 / +0.010 |
| norm_allsub_minus_v1 | binary_class | -0.092 / +0.012 [2/24] | -0.004 / +0.014 [0/24] | -0.008 / +0.012 | -0.004 / +0.012 |
| norm_allsub_minus_v1 | mean_class | -0.471 / +0.005 [2/48] | -0.001 / +0.005 [0/48] | -0.002 / +0.005 | -0.001 / +0.005 |
| norm_allsub_minus_nosub | presence | +0.001 / +0.007 [0/14] | +0.002 / +0.008 [3/14] | +0.001 / +0.007 | +0.002 / +0.008 |
| norm_allsub_minus_nosub | binary_class | +0.009 / +0.017 [0/14] | +0.005 / +0.015 [0/14] | +0.009 / +0.017 | +0.005 / +0.015 |
| norm_allsub_minus_nosub | mean_class | +0.002 / +0.009 [11/28] | +0.006 / +0.009 [12/28] | +0.002 / +0.009 | +0.006 / +0.009 |
| vs_constant | presence | -0.069 / -0.044 [62/62] | -0.070 / -0.056 [62/62] | -0.069 / -0.055 | -0.070 / -0.056 |
| vs_constant | binary_class | -0.106 / +0.001 [60/62] | -0.107 / -0.083 [62/62] | -0.106 / -0.081 | -0.104 / -0.083 |
| vs_constant | mean_class | -0.044 / +0.434 [122/124] | -0.043 / -0.032 [124/124] | -0.044 / -0.031 | -0.043 / -0.032 |
| vs_brightness_only_ellipse | presence | -0.022 / +0.035 [52/62] | -0.022 / +0.015 [46/62] | -0.022 / +0.019 | -0.022 / +0.015 |
| vs_brightness_only_ellipse | binary_class | -0.013 / +0.099 [2/62] | -0.011 / +0.011 [0/62] | -0.013 / +0.014 | -0.011 / +0.011 |
| vs_brightness_only_ellipse | mean_class | -0.009 / +0.470 [2/124] | -0.008 / +0.004 [0/124] | -0.009 / +0.005 | -0.008 / +0.004 |
| vs_brightness_only_field | presence | -0.036 / +0.011 [46/62] | -0.037 / -0.006 [50/62] | -0.036 / -0.003 | -0.037 / -0.006 |
| vs_brightness_only_field | binary_class | -0.038 / +0.075 [41/62] | -0.035 / -0.014 [45/62] | -0.038 / -0.011 | -0.035 / -0.014 |
| vs_brightness_only_field | mean_class | -0.018 / +0.462 [57/124] | -0.018 / -0.004 [54/124] | -0.018 / -0.003 | -0.018 / -0.004 |
| area_logN_minus_none | presence | -0.001 / -0.000 [21/22] | -0.001 / -0.000 [18/22] | -0.001 / -0.000 | -0.001 / -0.000 |
| area_logN_minus_none | binary_class | -0.002 / -0.000 [2/22] | -0.002 / +0.000 [2/22] | -0.002 / -0.000 | -0.002 / -0.000 |
| area_logN_minus_none | mean_class | -0.001 / +0.000 [19/44] | -0.001 / +0.000 [12/44] | -0.001 / +0.000 | -0.001 / -0.000 |
| rep_gray_clip_minus_gray | presence | -0.001 / +0.001 [0/4] | -0.001 / +0.001 [0/4] | -0.001 / +0.001 | -0.001 / +0.001 |
| rep_gray_clip_minus_gray | binary_class | -0.000 / +0.006 [0/4] | -0.000 / +0.001 [0/4] | -0.000 / +0.006 | -0.000 / +0.001 |
| rep_gray_clip_minus_gray | mean_class | +0.001 / +0.001 [0/8] | +0.001 / +0.001 [0/8] | +0.001 / +0.001 | +0.001 / +0.001 |
| rep_rgb2_minus_gray | presence | +0.004 / +0.007 [0/4] | +0.005 / +0.007 [1/4] | +0.004 / +0.007 | +0.005 / +0.007 |
| rep_rgb2_minus_gray | binary_class | +0.001 / +0.018 [0/4] | +0.002 / +0.011 [0/4] | +0.001 / +0.018 | +0.002 / +0.011 |
| rep_rgb2_minus_gray | mean_class | +0.000 / +0.005 [0/8] | +0.000 / +0.005 [0/8] | +0.000 / +0.005 | +0.000 / +0.005 |
| rep_rgb2_imagenet_minus_gray | presence | +0.001 / +0.010 [2/4] | +0.002 / +0.010 [2/4] | +0.001 / +0.010 | +0.002 / +0.010 |
| rep_rgb2_imagenet_minus_gray | binary_class | +0.011 / +0.014 [0/4] | +0.006 / +0.013 [0/4] | +0.011 / +0.014 | +0.006 / +0.013 |
| rep_rgb2_imagenet_minus_gray | mean_class | +0.001 / +0.004 [0/8] | +0.003 / +0.004 [0/8] | +0.001 / +0.004 | +0.003 / +0.004 |

### paired rows of the anomalous configuration (area none): difference [cluster 95% interval], frozen -> patched

| comparison | task / mode | frozen | patched |
|---|---|---|---|
| norm_allsub_minus_v1 | binary_class  | -0.0913 [-0.1783, -0.0363] | +0.0142 [-0.0036, +0.0309] |
| norm_allsub_minus_v1 | mean_class clipped | +0.0004 [-0.0077, +0.0089] | +0.0033 [-0.0055, +0.0117] |
| norm_allsub_minus_v1 | mean_class unclipped | -0.4715 [-0.9937, -0.0093] | +0.0030 [-0.0040, +0.0097] |
| norm_allsub_minus_v1 | presence  | -0.0159 [-0.0510, +0.0004] | +0.0045 [-0.0000, +0.0091] |
| rep_gray_imagenet_minus_gray | binary_class  | +0.1035 [+0.0450, +0.1926] | -0.0060 [-0.0214, +0.0093] |
| rep_gray_imagenet_minus_gray | mean_class clipped | +0.0001 [-0.0067, +0.0073] | -0.0031 [-0.0112, +0.0044] |
| rep_gray_imagenet_minus_gray | mean_class unclipped | +0.4708 [+0.0097, +0.9906] | -0.0026 [-0.0078, +0.0029] |
| rep_gray_imagenet_minus_gray | presence  | +0.0232 [+0.0066, +0.0579] | +0.0022 [-0.0028, +0.0069] |
| ridge_clipped_minus_unclipped | mean_class clipped | -0.4721 [-0.9956, -0.0114] | -0.0005 [-0.0047, +0.0035] |
| vs_brightness_only_ellipse | binary_class  | +0.0995 [+0.0402, +0.1860] | -0.0090 [-0.0325, +0.0132] |
| vs_brightness_only_ellipse | mean_class clipped | -0.0018 [-0.0122, +0.0084] | -0.0056 [-0.0163, +0.0051] |
| vs_brightness_only_ellipse | mean_class unclipped | +0.4703 [+0.0084, +0.9953] | -0.0052 [-0.0149, +0.0043] |
| vs_brightness_only_ellipse | presence  | +0.0346 [+0.0154, +0.0688] | +0.0126 [+0.0044, +0.0214] |
| vs_brightness_only_field | binary_class  | +0.0749 [+0.0193, +0.1629] | -0.0335 [-0.0633, -0.0074] |
| vs_brightness_only_field | mean_class clipped | -0.0099 [-0.0229, +0.0027] | -0.0137 [-0.0280, +0.0004] |
| vs_brightness_only_field | mean_class unclipped | +0.4617 [+0.0003, +0.9838] | -0.0137 [-0.0258, -0.0013] |
| vs_brightness_only_field | presence  | +0.0111 [-0.0091, +0.0445] | -0.0109 [-0.0211, -0.0016] |
| vs_constant | binary_class  | +0.0010 [-0.0482, +0.0812] | -0.1074 [-0.1398, -0.0751] |
| vs_constant | mean_class clipped | -0.0379 [-0.0516, -0.0245] | -0.0417 [-0.0567, -0.0267] |
| vs_constant | mean_class unclipped | +0.4342 [-0.0278, +0.9569] | -0.0413 [-0.0533, -0.0287] |
| vs_constant | presence  | -0.0436 [-0.0642, -0.0086] | -0.0655 [-0.0765, -0.0542] |
