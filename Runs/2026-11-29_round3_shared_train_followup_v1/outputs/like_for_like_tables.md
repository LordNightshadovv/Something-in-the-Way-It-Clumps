# Like-for-like tables: catalogue vs own-train vs shared-train image probes (validation only)

**Validation only; every number is optimistic** (penalties, catalogue settings and model choices were made on these same validation clumps). All rows of a table are scored on the identical shared-validation clumps. `own-train` = the frozen round-3 probe, fitted on the image probe's own (larger) training set, penalty chosen on its own validation clumps; `shared-train` = the refit of this run on exactly the shared-train cohort the catalogue models use (penalty chosen on the shared-validation clumps). Intervals: 95% cluster bootstrap of the single model (percentile, 2,000 resamples). Catalogue models: mean over the seeds 42, 17, 103 of the per-seed metric (`mean3`); mean class: the round-2 re-run's saved shared-train regressors (the round-3 catalogue run has no mean-class task).

## presence, sample B (1809 validation clumps)

| model | training set (n) | log loss [95% cluster] | AP | ROC AUC |
|---|---|---|---|---|
| constant (shared-train mean) | shared-train (10302) | 0.5562 [0.5293, 0.5825] | 0.2427 | 0.5000 |
| LightGBM, log-loss-optimal (best catalogue) | shared-train (10302) | 0.4890 [0.4659, 0.5112] | 0.4744 | 0.7382 |
| random forest, log-loss-optimal | shared-train (10302) | 0.4903 [0.4668, 0.5135] | 0.4697 | 0.7363 |
| linear L2 + missing indicators | shared-train (10302) | 0.4904 [0.4658, 0.5141] | 0.4785 | 0.7295 |
| linear L2, no indicators | shared-train (10302) | 0.4922 [0.4674, 0.5153] | 0.4781 | 0.7273 |
| random forest, frozen | shared-train (10302) | 0.5169 [0.4864, 0.5501] | 0.4406 | 0.7158 |
| LightGBM, frozen | shared-train (10302) | 0.7497 [0.6862, 0.8162] | 0.4010 | 0.6717 |
| allsub resnet18 field [own] | own-train (10863) | 0.4909 [0.4659, 0.5135] | 0.4729 | 0.7314 |
| allsub resnet18 field [shared] | shared-train (10302) | 0.4917 [0.4670, 0.5149] | 0.4727 | 0.7296 |
| allsub resnet18 field_target [own] | own-train (10863) | 0.4852 [0.4612, 0.5076] | 0.4871 | 0.7437 |
| allsub resnet18 field_target [shared] | shared-train (10302) | 0.4860 [0.4621, 0.5083] | 0.4846 | 0.7425 |
| allsub convnext_tiny field [own] | own-train (10863) | 0.4881 [0.4643, 0.5107] | 0.4768 | 0.7373 |
| allsub convnext_tiny field [shared] | shared-train (10302) | 0.4884 [0.4644, 0.5111] | 0.4761 | 0.7370 |
| allsub convnext_tiny field_target [own] | own-train (10863) | 0.4821 [0.4572, 0.5061] | 0.4847 | 0.7447 |
| allsub convnext_tiny field_target [shared] | shared-train (10302) | 0.4828 [0.4579, 0.5068] | 0.4826 | 0.7433 |
| allsub bright_ell [own] | own-train (10863) | 0.5041 [0.4796, 0.5266] | 0.4468 | 0.7240 |
| allsub bright_ell [shared] | shared-train (10302) | 0.5036 [0.4805, 0.5256] | 0.4396 | 0.7230 |
| v1 bright_ell [own] | own-train (10863) | 0.4692 [0.4434, 0.4943] | 0.5395 | 0.7585 |
| v1 bright_ell [shared] | shared-train (10302) | 0.4688 [0.4430, 0.4933] | 0.5392 | 0.7594 |
| nosub bright_ell [own] | own-train (10863) | 0.4753 [0.4493, 0.4999] | 0.5214 | 0.7522 |
| nosub bright_ell [shared] | shared-train (10302) | 0.4754 [0.4493, 0.5000] | 0.5223 | 0.7521 |
| allsub bright_field [own] | own-train (10863) | 0.5187 [0.4968, 0.5397] | 0.3798 | 0.6894 |
| allsub bright_field [shared] | shared-train (10302) | 0.5184 [0.4967, 0.5397] | 0.3782 | 0.6878 |
| v1 bright_field [own] | own-train (10863) | 0.4980 [0.4715, 0.5239] | 0.4552 | 0.7187 |
| v1 bright_field [shared] | shared-train (10302) | 0.4979 [0.4710, 0.5241] | 0.4577 | 0.7192 |
| nosub bright_field [own] | own-train (10863) | 0.4992 [0.4731, 0.5245] | 0.4542 | 0.7176 |
| nosub bright_field [shared] | shared-train (10302) | 0.4991 [0.4726, 0.5246] | 0.4563 | 0.7176 |

## presence, sample A (1790 validation clumps)

| model | training set (n) | log loss [95% cluster] | AP | ROC AUC |
|---|---|---|---|---|
| constant (shared-train mean) | shared-train (10257) | 0.5538 [0.5287, 0.5786] | 0.2408 | 0.5000 |
| LightGBM, log-loss-optimal (best catalogue) | shared-train (10257) | 0.4865 [0.4638, 0.5098] | 0.4729 | 0.7402 |
| random forest, log-loss-optimal | shared-train (10257) | 0.4881 [0.4647, 0.5105] | 0.4688 | 0.7360 |
| linear L2 + missing indicators | shared-train (10257) | 0.4888 [0.4642, 0.5136] | 0.4768 | 0.7291 |
| linear L2, no indicators | shared-train (10257) | 0.4912 [0.4676, 0.5161] | 0.4758 | 0.7260 |
| random forest, frozen | shared-train (10257) | 0.5232 [0.4878, 0.5645] | 0.4333 | 0.7165 |
| LightGBM, frozen | shared-train (10257) | 0.7583 [0.6903, 0.8235] | 0.4037 | 0.6682 |
| allsub resnet18 field [own] | own-train (10815) | 0.4918 [0.4697, 0.5137] | 0.4650 | 0.7335 |
| allsub resnet18 field [shared] | shared-train (10257) | 0.4918 [0.4695, 0.5139] | 0.4658 | 0.7329 |
| allsub resnet18 field_target [own] | own-train (10815) | 0.4856 [0.4629, 0.5090] | 0.4817 | 0.7390 |
| allsub resnet18 field_target [shared] | shared-train (10257) | 0.4857 [0.4627, 0.5093] | 0.4812 | 0.7388 |
| allsub convnext_tiny field [own] | own-train (10815) | 0.4863 [0.4635, 0.5097] | 0.4744 | 0.7373 |
| allsub convnext_tiny field [shared] | shared-train (10257) | 0.4862 [0.4631, 0.5096] | 0.4747 | 0.7376 |
| allsub convnext_tiny field_target [own] | own-train (10815) | 0.4802 [0.4570, 0.5043] | 0.4818 | 0.7451 |
| allsub convnext_tiny field_target [shared] | shared-train (10257) | 0.4806 [0.4572, 0.5049] | 0.4810 | 0.7443 |
| allsub bright_ell [own] | own-train (10815) | 0.5016 [0.4767, 0.5248] | 0.4532 | 0.7241 |
| allsub bright_ell [shared] | shared-train (10257) | 0.5011 [0.4775, 0.5230] | 0.4462 | 0.7233 |
| v1 bright_ell [own] | own-train (10815) | 0.4673 [0.4415, 0.4925] | 0.5386 | 0.7589 |
| v1 bright_ell [shared] | shared-train (10257) | 0.4672 [0.4416, 0.4932] | 0.5387 | 0.7588 |
| nosub bright_ell [own] | own-train (10815) | 0.4746 [0.4505, 0.4999] | 0.5178 | 0.7512 |
| nosub bright_ell [shared] | shared-train (10257) | 0.4746 [0.4503, 0.5002] | 0.5174 | 0.7510 |
| allsub bright_field [own] | own-train (10815) | 0.5160 [0.4946, 0.5369] | 0.3767 | 0.6855 |
| allsub bright_field [shared] | shared-train (10257) | 0.5158 [0.4943, 0.5366] | 0.3771 | 0.6866 |
| v1 bright_field [own] | own-train (10815) | 0.4938 [0.4678, 0.5193] | 0.4682 | 0.7203 |
| v1 bright_field [shared] | shared-train (10257) | 0.4937 [0.4676, 0.5192] | 0.4691 | 0.7206 |
| nosub bright_field [own] | own-train (10815) | 0.4959 [0.4703, 0.5204] | 0.4591 | 0.7186 |
| nosub bright_field [shared] | shared-train (10257) | 0.4958 [0.4700, 0.5206] | 0.4600 | 0.7186 |

## binary_class, sample B (436 validation clumps)

| model | training set (n) | log loss [95% cluster] | AP | ROC AUC |
|---|---|---|---|---|
| constant (shared-train mean) | shared-train (2199) | 0.6464 [0.6318, 0.6615] | 0.3188 | 0.5000 |
| LightGBM, frozen (best catalogue) | shared-train (2199) | 0.5615 [0.5258, 0.5998] | 0.5771 | 0.7140 |
| linear L2 + missing indicators | shared-train (2199) | 0.5628 [0.5195, 0.6093] | 0.5762 | 0.7259 |
| linear L2, no indicators | shared-train (2199) | 0.5637 [0.5201, 0.6107] | 0.5968 | 0.7270 |
| random forest, frozen | shared-train (2199) | 0.5656 [0.5306, 0.6025] | 0.5845 | 0.7043 |
| allsub resnet18 field [own] | own-train (2300) | 0.5535 [0.5153, 0.5956] | 0.5728 | 0.7329 |
| allsub resnet18 field [shared] | shared-train (2199) | 0.5523 [0.5129, 0.5958] | 0.5767 | 0.7343 |
| allsub resnet18 field_target [own] | own-train (2300) | 0.5468 [0.5107, 0.5851] | 0.6047 | 0.7468 |
| allsub resnet18 field_target [shared] | shared-train (2199) | 0.5451 [0.5087, 0.5844] | 0.6091 | 0.7481 |
| allsub convnext_tiny field [own] | own-train (2300) | 0.5496 [0.5119, 0.5891] | 0.5988 | 0.7372 |
| allsub convnext_tiny field [shared] | shared-train (2199) | 0.5489 [0.5109, 0.5885] | 0.5920 | 0.7374 |
| allsub convnext_tiny field_target [own] | own-train (2300) | 0.5440 [0.5008, 0.5888] | 0.6225 | 0.7402 |
| allsub convnext_tiny field_target [shared] | shared-train (2199) | 0.5433 [0.5007, 0.5887] | 0.6186 | 0.7403 |
| allsub bright_ell [own] | own-train (2300) | 0.5534 [0.5136, 0.5931] | 0.5906 | 0.7318 |
| allsub bright_ell [shared] | shared-train (2199) | 0.5542 [0.5136, 0.5945] | 0.5839 | 0.7315 |
| v1 bright_ell [own] | own-train (2300) | 0.5471 [0.5042, 0.5907] | 0.5955 | 0.7413 |
| v1 bright_ell [shared] | shared-train (2199) | 0.5462 [0.5028, 0.5911] | 0.6003 | 0.7433 |
| nosub bright_ell [own] | own-train (2300) | 0.5543 [0.5122, 0.5966] | 0.5715 | 0.7332 |
| nosub bright_ell [shared] | shared-train (2199) | 0.5538 [0.5109, 0.5972] | 0.5720 | 0.7330 |
| allsub bright_field [own] | own-train (2300) | 0.5883 [0.5539, 0.6242] | 0.5389 | 0.6680 |
| allsub bright_field [shared] | shared-train (2199) | 0.5881 [0.5532, 0.6247] | 0.5434 | 0.6680 |
| v1 bright_field [own] | own-train (2300) | 0.5731 [0.5354, 0.6109] | 0.5542 | 0.7019 |
| v1 bright_field [shared] | shared-train (2199) | 0.5721 [0.5332, 0.6108] | 0.5530 | 0.7031 |
| nosub bright_field [own] | own-train (2300) | 0.5763 [0.5415, 0.6113] | 0.5453 | 0.7075 |
| nosub bright_field [shared] | shared-train (2199) | 0.5754 [0.5397, 0.6116] | 0.5464 | 0.7080 |

## binary_class, sample A (428 validation clumps)

| model | training set (n) | log loss [95% cluster] | AP | ROC AUC |
|---|---|---|---|---|
| constant (shared-train mean) | shared-train (2187) | 0.6480 [0.6333, 0.6638] | 0.3224 | 0.5000 |
| LightGBM, frozen (best catalogue) | shared-train (2187) | 0.5576 [0.5215, 0.5952] | 0.5978 | 0.7227 |
| random forest, frozen | shared-train (2187) | 0.5623 [0.5280, 0.5981] | 0.6016 | 0.7148 |
| linear L2 + missing indicators | shared-train (2187) | 0.5625 [0.5194, 0.6073] | 0.5901 | 0.7311 |
| linear L2, no indicators | shared-train (2187) | 0.5631 [0.5186, 0.6102] | 0.5977 | 0.7316 |
| allsub resnet18 field [own] | own-train (2286) | 0.5570 [0.5227, 0.5928] | 0.5954 | 0.7413 |
| allsub resnet18 field [shared] | shared-train (2187) | 0.5548 [0.5152, 0.5983] | 0.5783 | 0.7363 |
| allsub resnet18 field_target [own] | own-train (2286) | 0.5487 [0.5112, 0.5883] | 0.6096 | 0.7466 |
| allsub resnet18 field_target [shared] | shared-train (2187) | 0.5472 [0.5098, 0.5870] | 0.6122 | 0.7490 |
| allsub convnext_tiny field [own] | own-train (2286) | 0.5513 [0.5133, 0.5918] | 0.6003 | 0.7365 |
| allsub convnext_tiny field [shared] | shared-train (2187) | 0.5509 [0.5128, 0.5915] | 0.5909 | 0.7369 |
| allsub convnext_tiny field_target [own] | own-train (2286) | 0.5454 [0.5032, 0.5909] | 0.6269 | 0.7398 |
| allsub convnext_tiny field_target [shared] | shared-train (2187) | 0.5453 [0.5028, 0.5915] | 0.6222 | 0.7398 |
| allsub bright_ell [own] | own-train (2286) | 0.5552 [0.5165, 0.5956] | 0.5929 | 0.7324 |
| allsub bright_ell [shared] | shared-train (2187) | 0.5564 [0.5171, 0.5972] | 0.5880 | 0.7322 |
| v1 bright_ell [own] | own-train (2286) | 0.5485 [0.5062, 0.5935] | 0.6026 | 0.7437 |
| v1 bright_ell [shared] | shared-train (2187) | 0.5481 [0.5041, 0.5949] | 0.6046 | 0.7423 |
| nosub bright_ell [own] | own-train (2286) | 0.5568 [0.5145, 0.5998] | 0.5736 | 0.7322 |
| nosub bright_ell [shared] | shared-train (2187) | 0.5566 [0.5140, 0.6004] | 0.5741 | 0.7326 |
| allsub bright_field [own] | own-train (2286) | 0.5894 [0.5548, 0.6263] | 0.5410 | 0.6713 |
| allsub bright_field [shared] | shared-train (2187) | 0.5895 [0.5544, 0.6275] | 0.5424 | 0.6706 |
| v1 bright_field [own] | own-train (2286) | 0.5755 [0.5371, 0.6160] | 0.5572 | 0.7018 |
| v1 bright_field [shared] | shared-train (2187) | 0.5749 [0.5355, 0.6164] | 0.5551 | 0.7025 |
| nosub bright_field [own] | own-train (2286) | 0.5794 [0.5436, 0.6174] | 0.5450 | 0.7039 |
| nosub bright_field [shared] | shared-train (2187) | 0.5788 [0.5426, 0.6173] | 0.5439 | 0.7042 |

## mean_class, sample B (436 validation clumps)

| model | training set (n) | RMSE (clipped [1, 2]) [95% cluster] | MAE |
|---|---|---|---|
| constant (shared-train mean) | shared-train (2199) | 0.4518 [0.4423, 0.4616] | 0.4267 |
| LightGBM regressor (round 2) (best catalogue) | shared-train (2199), round 2 | 0.4186 [0.4022, 0.4351] | 0.3801 |
| random-forest regressor (round 2) | shared-train (2199), round 2 | 0.4209 [0.4026, 0.4390] | 0.3784 |
| allsub resnet18 field [own] | own-train (2300) | 0.4180 [0.4021, 0.4335] | 0.3810 |
| allsub resnet18 field [shared] | shared-train (2199) | 0.4182 [0.4020, 0.4339] | 0.3806 |
| allsub resnet18 field_target [own] | own-train (2300) | 0.4161 [0.4009, 0.4313] | 0.3815 |
| allsub resnet18 field_target [shared] | shared-train (2199) | 0.4160 [0.4005, 0.4314] | 0.3808 |
| allsub convnext_tiny field [own] | own-train (2300) | 0.4172 [0.3996, 0.4350] | 0.3752 |
| allsub convnext_tiny field [shared] | shared-train (2199) | 0.4174 [0.4013, 0.4332] | 0.3812 |
| allsub convnext_tiny field_target [own] | own-train (2300) | 0.4136 [0.3960, 0.4319] | 0.3692 |
| allsub convnext_tiny field_target [shared] | shared-train (2199) | 0.4137 [0.3960, 0.4319] | 0.3687 |
| allsub bright_ell [own] | own-train (2300) | 0.4224 [0.4057, 0.4404] | 0.3821 |
| allsub bright_ell [shared] | shared-train (2199) | 0.4231 [0.4060, 0.4411] | 0.3823 |
| v1 bright_ell [own] | own-train (2300) | 0.4176 [0.3998, 0.4351] | 0.3730 |
| v1 bright_ell [shared] | shared-train (2199) | 0.4176 [0.3999, 0.4354] | 0.3727 |
| nosub bright_ell [own] | own-train (2300) | 0.4195 [0.4024, 0.4365] | 0.3754 |
| nosub bright_ell [shared] | shared-train (2199) | 0.4193 [0.4026, 0.4359] | 0.3766 |
| allsub bright_field [own] | own-train (2300) | 0.4302 [0.4153, 0.4460] | 0.3919 |
| allsub bright_field [shared] | shared-train (2199) | 0.4304 [0.4153, 0.4461] | 0.3916 |
| v1 bright_field [own] | own-train (2300) | 0.4255 [0.4099, 0.4415] | 0.3861 |
| v1 bright_field [shared] | shared-train (2199) | 0.4253 [0.4095, 0.4416] | 0.3850 |
| nosub bright_field [own] | own-train (2300) | 0.4279 [0.4130, 0.4429] | 0.3923 |
| nosub bright_field [shared] | shared-train (2199) | 0.4279 [0.4127, 0.4434] | 0.3912 |

## mean_class, sample A (428 validation clumps)

| model | training set (n) | RMSE (clipped [1, 2]) [95% cluster] | MAE |
|---|---|---|---|
| constant (shared-train mean) | shared-train (2187) | 0.4528 [0.4432, 0.4623] | 0.4280 |
| random-forest regressor (round 2) (best catalogue) | shared-train (2187), round 2 | 0.4177 [0.3999, 0.4354] | 0.3763 |
| LightGBM regressor (round 2) | shared-train (2187), round 2 | 0.4180 [0.4008, 0.4339] | 0.3799 |
| allsub resnet18 field [own] | own-train (2286) | 0.4189 [0.4043, 0.4346] | 0.3820 |
| allsub resnet18 field [shared] | shared-train (2187) | 0.4191 [0.4042, 0.4349] | 0.3819 |
| allsub resnet18 field_target [own] | own-train (2286) | 0.4167 [0.4023, 0.4322] | 0.3822 |
| allsub resnet18 field_target [shared] | shared-train (2187) | 0.4168 [0.4024, 0.4325] | 0.3820 |
| allsub convnext_tiny field [own] | own-train (2286) | 0.4179 [0.4011, 0.4350] | 0.3764 |
| allsub convnext_tiny field [shared] | shared-train (2187) | 0.4183 [0.4019, 0.4352] | 0.3765 |
| allsub convnext_tiny field_target [own] | own-train (2286) | 0.4147 [0.3965, 0.4326] | 0.3709 |
| allsub convnext_tiny field_target [shared] | shared-train (2187) | 0.4150 [0.3968, 0.4323] | 0.3706 |
| allsub bright_ell [own] | own-train (2286) | 0.4231 [0.4062, 0.4399] | 0.3826 |
| allsub bright_ell [shared] | shared-train (2187) | 0.4237 [0.4069, 0.4405] | 0.3830 |
| v1 bright_ell [own] | own-train (2286) | 0.4183 [0.4006, 0.4357] | 0.3735 |
| v1 bright_ell [shared] | shared-train (2187) | 0.4183 [0.4004, 0.4357] | 0.3734 |
| nosub bright_ell [own] | own-train (2286) | 0.4202 [0.4040, 0.4369] | 0.3776 |
| nosub bright_ell [shared] | shared-train (2187) | 0.4202 [0.4039, 0.4371] | 0.3775 |
| allsub bright_field [own] | own-train (2286) | 0.4301 [0.4152, 0.4452] | 0.3918 |
| allsub bright_field [shared] | shared-train (2187) | 0.4303 [0.4152, 0.4454] | 0.3916 |
| v1 bright_field [own] | own-train (2286) | 0.4258 [0.4104, 0.4414] | 0.3860 |
| v1 bright_field [shared] | shared-train (2187) | 0.4257 [0.4100, 0.4415] | 0.3853 |
| nosub bright_field [own] | own-train (2286) | 0.4286 [0.4139, 0.4432] | 0.3930 |
| nosub bright_field [shared] | shared-train (2187) | 0.4286 [0.4139, 0.4435] | 0.3923 |

