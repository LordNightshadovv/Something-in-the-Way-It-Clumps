| sample | variant | model | accuracy | log loss |
|---|---|---|---:|---:|
| B | v1 | chance | 0.0539 | 2.9351 |
| B | v1 | pos_linear | 0.6633 | 1.1397 |
| B | v1 | pos_spline | 0.9881 | 0.0394 |
| B | v1 | summ_only | 0.1558 | 2.3671 |
| B | v1 | pos_linear+summ | 0.5995 | 1.1008 |
| B | v1 | pos_spline+summ | 0.9861 | 0.0421 |
| B | v1 | summ_only[z_summaries_only] | 0.1494 | 2.3771 |
| B | v1 | summ_only[brightness_only] | 0.1182 | 2.5183 |
| B | allsub | chance | 0.0539 | 2.9351 |
| B | allsub | pos_linear | 0.6633 | 1.1397 |
| B | allsub | pos_spline | 0.9881 | 0.0394 |
| B | allsub | summ_only | 0.0948 | 2.8271 |
| B | allsub | pos_linear+summ | 0.5723 | 1.1640 |
| B | allsub | pos_spline+summ | 0.9843 | 0.0452 |
| B | allsub | summ_only[z_summaries_only] | 0.0954 | 2.8183 |
| B | allsub | summ_only[brightness_only] | 0.0693 | 2.8921 |
| B | nosub | chance | 0.0539 | 2.9351 |
| B | nosub | pos_linear | 0.6633 | 1.1397 |
| B | nosub | pos_spline | 0.9881 | 0.0394 |
| B | nosub | summ_only | 0.3323 | 1.9347 |
| B | nosub | pos_linear+summ | 0.7206 | 0.9026 |
| B | nosub | pos_spline+summ | 0.9857 | 0.0440 |
| B | nosub | summ_only[z_summaries_only] | 0.2793 | 2.0323 |
| B | nosub | summ_only[brightness_only] | 0.1628 | 2.3644 |

| sample | variant | position model | delta accuracy (pos+summ - pos) | delta log loss | p global perm | p within-block perm | summaries-only acc / chance | R2 of l from summaries |
|---|---|---|---:|---:|---:|---:|---|---:|
| B | v1 | pos_linear | -0.0638 | -0.0390 | - | - | 0.156 / 0.054 | 0.605 |
| B | v1 | pos_spline | -0.0020 | +0.0027 | 0.048 | 0.048 | 0.156 / 0.054 | 0.605 |
| B | allsub | pos_linear | -0.0911 | +0.0242 | - | - | 0.095 / 0.054 | 0.153 |
| B | allsub | pos_spline | -0.0038 | +0.0058 | 0.286 | 0.048 | 0.095 / 0.054 | 0.153 |
| B | nosub | pos_linear | +0.0573 | -0.2372 | - | - | 0.332 / 0.054 | 0.652 |
| B | nosub | pos_spline | -0.0024 | +0.0046 | 0.429 | 0.095 | 0.332 / 0.054 | 0.652 |
