# Frozen-network image probe v1 (stage 3A): ResNet-18 and ConvNeXt-Tiny features, validation results

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-27.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output in this directory (on the Mac and on pt10) and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote the [probe plan](../../Policies/image_probe_plan_v1.md), the [freeze record](../../Policies/image_cutout_policy_v1_2_freeze.md) and the task brief). The user chose the input method, the networks, the buffer and the machine and authorised the data copy to pt10 and the two weight downloads. Code imported from earlier work: `load_inputs` of the [dataset run](../2026-11-27_image_cutouts_v2/README.md) (written by an earlier Claude Sonnet subagent; attribution unchanged).
Independence: implementation, tests and analysis by the same agent. NOT an independent check. The independent recomputation test of the saved features (`tests/test_saved_features.py`) is by the same author.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this run may write only inside this directory); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-27, Claude Sonnet subagent: initial version.

## What this is

The probe defined in [`Policies/image_probe_plan_v1.md`](../../Policies/image_probe_plan_v1.md) (SHA-256 `f042da4caec6eec7b37367512873c7710fff689f9ae6411f2a16c5ce348f6259`, verified at the start, by `build_export.py` and `make_provenance.py`; the file was not edited). Two ImageNet-1k networks, ResNet-18 and ConvNeXt-Tiny, stay frozen. Each of the five normalised bands of a clump is fed through the network as its own image; field-averaged and ellipse-weighted features are pooled from the final feature map; simple L2 classifiers are fitted on the training clumps; the penalty is chosen on the validation clumps. **Test data were not used and did not leave the Mac.** Samples B (main) and A, buffer 0', cell D labels, three tasks (presence, binary class, mean class). Every number below is a validation number; the validation scores are optimistic because the penalty was tuned on them.

Nothing in the repository outside this directory was changed. On pt10 only `~/astro-probe-20261127/` was used (one disclosed exception: see deviation 7).

## Headline (validation, sample B, field + target, without the validity number; the plan's main configuration)

| Configuration | presence: log loss [95% CI] | binary class: log loss [95% CI] | mean class: RMSE [95% CI] |
|---|---:|---:|---:|
| constant (training rate / mean) | 0.5095 [0.4895, 0.5295] | 0.6649 [0.6523, 0.6775] | 0.4616 [0.4539, 0.4697] |
| brightness-only | 0.4342 [0.4136, 0.4554] | 0.5665 [0.5318, 0.6028] | 0.4255 [0.4101, 0.4399] |
| ResNet-18 field + target | 0.4433 [0.4243, 0.4619] | 0.5624 [0.5292, 0.5993] | 0.4250 [0.4115, 0.4388] |
| ConvNeXt-Tiny field + target | 0.4356 [0.4158, 0.4551] | 0.5520 [0.5129, 0.5920] | 0.4155 [0.4004, 0.4310] |

Paired difference to the brightness-only control (configuration minus control; negative = better than the control): ResNet-18 field + target, presence: 0.0092 [-0.0000, 0.0190]; ConvNeXt-Tiny field + target, presence: 0.0014 [-0.0087, 0.0105]; ResNet-18 field + target, binary_class: -0.0041 [-0.0282, 0.0226]; ConvNeXt-Tiny field + target, binary_class: -0.0144 [-0.0420, 0.0142]; ResNet-18 field + target, mean_class: -0.0005 [-0.0108, 0.0101]; ConvNeXt-Tiny field + target, mean_class: -0.0100 [-0.0210, 0.0018].

All other configurations and metrics are in the full tables below; every number comes from `outputs/results_validation.csv`.

## Where and how it ran

- **pt10** (RTX 3090 24 GB, driver 570.124.06, 32-core i9-14900K, 31 GB RAM). Work directory `~/astro-probe-20261127/`: `venv` (created from `~/miniconda3/envs/comfyui/bin/python3.10` with `--system-site-packages`; nothing installed: `pip list --local` shows only pip 23.0.1 and setuptools 65.5.0), `torch_home` (weights), `export` (data copy), `features`, `fits`, `fits_native`, `outputs`, `logs`, `tmp` (joblib memmaps), `scripts`, `tests`. Python 3.10.15, torch 2.5.0+cu124, torchvision 0.20.0+cu124, numpy 1.26.4, scikit-learn 1.5.2, scipy 1.14.1, pandas 2.2.3, joblib 1.4.2 (`outputs/environment.json`). `TORCH_HOME` pointed into the work directory. Long jobs were started with `setsid nohup`, logged to `logs/` and are restartable (feature shards are written atomically and skipped on restart; each classifier configuration writes its json/npz when finished and is skipped on restart).
- **Mac** (Python 3.9.18, numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0): export build, tests, aggregation (bootstrap, tables). One process each, `nice -n 10`, at most 2 BLAS threads; the longest Mac step was the test run (about 20 s) (aggregation: 3.4 s wall, 175% of one core of 10). No GPU work and no model fitting on the Mac.
- **Weights** (user-authorised download, official URLs only, `torchvision` 0.20.0 `IMAGENET1K_V1`): `resnet18-f37072fd.pth`, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`, 46,830,571 bytes, from `https://download.pytorch.org/models/resnet18-f37072fd.pth` (644.7 s); `convnext_tiny-983f1562.pth`, SHA-256 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`, 114,419,221 bytes, from `https://download.pytorch.org/models/convnext_tiny-983f1562.pth` (180.4 s). Both were downloaded with torch.hub's `check_hash=True` (the first 8 hex digits of the SHA-256 must equal the digits embedded in the file name: `f37072fd`, `983f1562`; the download would have raised otherwise) and the prefix was checked again against the full SHA-256 (`outputs/weights_hashes.json`). The extraction script re-hashes the file before every use. The official URLs did not fail (the link from pt10 is slow: 73 kB/s on average for the first file, 634 kB/s for the second); no mirror or other source was used.

## Data export (train and validation only)

`scripts/build_export.py` (Mac) calls `load_inputs(sample, 0, partition, task=None, drop_ellipse=True, drop_validity=True)` for `partition` in {train, validation} only (never `allow_test`), so the normalised bands are exactly the loader's (training-only constants of the sample and buffer; nearest-valid fill; background subtraction at 70 and 160 um; arcsinh; standardisation). Rows: train first (order of `ids_train_buffer_0arcmin.csv`), then validation.

| Sample | Clumps | Train | Validation | Clumps with filled pixels | Filled pixels |
|---|---:|---:|---:|---:|---:|
| B | 14,035 | 11,201 | 2,834 | 81 (49 train, 32 validation) | 1,948 |
| A | 13,954 | 11,152 | 2,802 | 0 | 0 |

Files (`export_manifest.json` has every SHA-256; `outputs/export_meta/` keeps the index, labels and manifest): `{S}_X.npy` (n, 5, 50, 50) float32 normalised bands; `{S}_ellipse.npy` uint8; `{S}_filled.npy` (n, 5, 50, 50) uint8 (1 = filled in the loader); `{S}_index.csv` (clump id, partition, array row, longitude); `{S}_labels.csv` (cell D labels and eligibility of the three tasks, from the train and validation `y_` files only, cell D columns only); `{S}_brightness.npy`, `{S}_brightness_allsub.npy` (20 brightness features each); `B_validity.npy` (fraction of filled pixels over all five bands). 3.6 GB in all. Sample A is normalised with A's own constants, so `A_X.npy` is a separate array.

**Proof that no test data are in the export and none was used.** (1) No test id: the 3,450 clumps with section `test` in `arrays/index.csv` (clump id, section and longitude only) share no id with either export (0 of 14,035 and 0 of 13,954); (2) no test-section clump: the maximum longitude in both exports is 46.9657 deg and 0 clumps have l >= 47; the section of every exported id in the index is train or validation; (3) A is a subset of B; (4) the labels were read only from `y_{train,validation}_buffer_0arcmin.csv`, and the script refuses any other partition name; no `diagnostics_` file and no test `y_`, `ids_` or split file was opened; (5) the scripts and tests contain no `allow_test=True` and no test file name (a static test, `test_scripts_do_not_unlock_or_open_test_files`); (6) the export tests (`tests/test_lib_and_export.py`) re-read the written files and repeat (1) to (3). The test arrays of the dataset (`raw_bands.npy` and so on) were read only at the rows of train and validation clumps. After copying, the SHA-256 of all 16 export files on pt10 equal the Mac's (`export_sha256_mac.txt`, `export_sha256_pt10.txt`).

**The export equals the loader.** The arrays are the loader's output. In addition `test_export_X_equals_independent_normalisation_from_raw_arrays` recomputes 150 random clumps plus 40 clumps with filled pixels per sample from the raw arrays with a loop written from the JSON definition (fill, subtract, arcsinh, z) and finds a maximum difference below 1e-5 (float32 rounding; measured by the assertion); `test_export_X_equals_load_inputs_directly` compares the whole validation and training blocks of sample B with a fresh `load_inputs` call (equal bit for bit).

## Definitions and the literal readings taken

- **Band images.** Each normalised band (50 x 50) is enlarged to 224 x 224 by bilinear interpolation (`F.interpolate`, `align_corners=False`, no antialiasing) and copied into three identical colour channels. No ImageNet mean/std. One image per (clump, band): 5 images per clump (70,175 images for B per network). Filled pixels enter as filled (the loader's nearest-valid values).
- **Final feature map.** ResNet-18: output of `layer4` (512 x 7 x 7; post-ReLU). ConvNeXt-Tiny: output of `features` (768 x 7 x 7), i.e. before the classifier's LayerNorm2d. `test_feature_map_shape_and_head_consistency` shows that average pooling these maps and applying the network's own head reproduces the network's output.
- **Field feature** = mean over the 7 x 7 map. **Target feature** = mean weighted by the ellipse area in each cell: each cell covers 32 of the 224 pixels, i.e. [i, i+1) x 50/7 pixels of the cutout; the weight of cell (i, j) is the exact overlap area of that cell with the ellipse mask (pixel-centre ellipse of the dataset), normalised to sum to 1 (`probe_lib.ellipse_cell_weights`; verified against an independent 7-fold-replication block sum, a full mask gives 1/49 everywhere).
- **Validity number (B only)** = number of filled pixels over all five bands divided by 12,500, taken from the filled masks. "With validity" appends this one standardised column.
- **Feature sets.** field only: 5 bands x D (2,560 ResNet, 3,840 ConvNeXt); field + target: 10 x D (5,120; 7,680). B is run with and without the validity column; A has no validity column.
- **Classifiers.** Logistic regression with L2 penalty (presence and binary class, validation log loss) and ridge regression (mean class, validation RMSE; predictions not clipped), scikit-learn `LogisticRegression(solver="lbfgs", tol=1e-4, max_iter=1000)` and `Ridge`, intercept not penalised, features standardised with the training rows' mean and standard deviation, no class weighting. Rows of a task = the clumps of the partition that have the task's eligibility flag and a non-null label (the loader's rule). Train and validation clumps only.
- **Penalty grid, reading declared before any result.** The plan says "penalty strength ... 13 values, 10^-4 to 10^2, evenly spaced in log" and does not say how the number maps to scikit-learn's parameters, which are inverse to each other (`C` for logistic, `alpha` for ridge). I read the number as one common strength lambda in "mean loss + (lambda / 2) * ||w||^2" (so the same numbers mean the same thing for the logistic and the ridge model and for tasks of different size): logistic `C = 1 / (n_train * lambda)`, ridge `alpha = n_train * lambda` (`probe_lib.sk_param`, tested against the explicit objective). The grid is `np.logspace(-4, 2, 13)`. The selected penalty of every configuration is in the tables (a `*` marks the first or last grid value); `outputs/native_reading/` holds a supplementary run that passes the same 13 numbers directly as `C` / `alpha` (see below). The reading was fixed before any fit.
- **Selection.** For each configuration, the penalty with the smallest validation main metric (ties: stronger penalty). The three fits that did not converge in 1,000 iterations are all at lambda = 1e-4 (ConvNeXt-Tiny field only, presence; B twice, A once); none was selected. All selected fits converged.
- **Constant control:** training rate (presence, binary class) or training mean (mean class) of the same sample and task, evaluated on the same validation clumps (its average precision equals the validation prevalence; its balanced accuracy is 0.5).
- **Brightness-only control** (same classifier, same grid, same rows). Per band, four numbers: total (sum) and peak (maximum) of x = stored pixel minus stored background, over the valid real pixels inside the ellipse and over the valid real pixels in the whole 50 x 50 field (filled pixels never enter), each transformed by sign(v) * log1p(|v|); 20 features, standardised. "Background-subtracted" follows the dataset convention of the normalisation JSON: the stored background is removed at 70 and 160 um only (SPIRE bands as stored). Because "background-subtracted" could also mean removing the stored background in all five bands, a second control that does so is reported as the labelled variant `brightness-only (variant: background removed in all bands)`; the first one is the primary control and was fixed as such before any result.
- **Bootstrap.** 1,000 resamples of the validation clumps of each (sample, task), drawn once per (sample, task) with a fixed seed (20261127 + 1000 * sample index + 10 * task index) and shared by every configuration, so differences are paired; percentile 95% intervals of every reported metric and of the paired difference in the main metric against the constant and against the primary brightness-only control (the paired differences are an addition to the plan). Resampling is done by clump counts (a weighted version of each metric, tested against explicit resamples). The intervals do not include the optimism of tuning the penalty on the same clumps and do not include the variability of the training set or of the fit.

## Results

Validation clumps: sample B presence 2,754 (positives 569, 20.66%), binary class 569 (positives 212, 37.26%), mean class 569 (mean 1.4192); sample A presence 2,723 (561), binary class 561 (211), mean class 561. Training rows: B 10,835 (rate 0.2123) / 2,300 (0.4196) / 2,300 (mean 1.4536); A 10,787 / 2,286 / 2,286. `diff` = configuration minus reference, so negative is better for log loss and RMSE. Catalogue-model scores of earlier runs used other IDs and are not shown (never a matched comparison, as the plan says).

### Sample B, task presence (validation clumps 2,754; training 10,835)

| Configuration | features | penalty | log_loss [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | average_precision | accuracy | brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.5095 [0.4895, 0.5295] | - | - | 0.207 [0.191, 0.222] | 0.793 [0.778, 0.809] | 0.164 [0.155, 0.173] |
| resnet18 field (no validity) | 2560 | 0.316 | 0.4481 [0.4284, 0.4677] | -0.0614 [-0.0737, -0.0494] | 0.0139 [0.0043, 0.0233] | 0.441 [0.401, 0.485] | 0.801 [0.787, 0.817] | 0.142 [0.134, 0.150] |
| resnet18 field +validity | 2561 | 0.316 | 0.4481 [0.4284, 0.4677] | -0.0615 [-0.0738, -0.0493] | 0.0139 [0.0043, 0.0234] | 0.441 [0.401, 0.485] | 0.802 [0.788, 0.818] | 0.142 [0.134, 0.150] |
| resnet18 field+target (no validity) | 5120 | 1 | 0.4433 [0.4243, 0.4619] | -0.0662 [-0.0782, -0.0542] | 0.0092 [-0.0000, 0.0190] | 0.448 [0.408, 0.493] | 0.803 [0.788, 0.818] | 0.141 [0.133, 0.148] |
| resnet18 field+target +validity | 5121 | 1 | 0.4433 [0.4241, 0.4617] | -0.0663 [-0.0782, -0.0543] | 0.0091 [-0.0002, 0.0187] | 0.448 [0.408, 0.493] | 0.803 [0.788, 0.818] | 0.141 [0.133, 0.148] |
| convnext_tiny field (no validity) | 3840 | 0.316 | 0.4430 [0.4228, 0.4625] | -0.0665 [-0.0791, -0.0544] | 0.0088 [-0.0012, 0.0179] | 0.453 [0.413, 0.496] | 0.803 [0.788, 0.818] | 0.141 [0.133, 0.149] |
| convnext_tiny field +validity | 3841 | 0.316 | 0.4427 [0.4227, 0.4624] | -0.0668 [-0.0798, -0.0546] | 0.0086 [-0.0013, 0.0175] | 0.454 [0.416, 0.497] | 0.804 [0.788, 0.818] | 0.141 [0.133, 0.149] |
| convnext_tiny field+target (no validity) | 7680 | 1 | 0.4356 [0.4158, 0.4551] | -0.0739 [-0.0863, -0.0610] | 0.0014 [-0.0087, 0.0105] | 0.469 [0.428, 0.513] | 0.808 [0.793, 0.823] | 0.139 [0.131, 0.147] |
| convnext_tiny field+target +validity | 7681 | 1 | 0.4355 [0.4158, 0.4551] | -0.0740 [-0.0864, -0.0612] | 0.0013 [-0.0088, 0.0106] | 0.469 [0.428, 0.513] | 0.808 [0.793, 0.823] | 0.139 [0.131, 0.147] |
| brightness-only | 20 | 0.0001* | 0.4342 [0.4136, 0.4554] | -0.0753 [-0.0881, -0.0621] | - | 0.487 [0.444, 0.529] | 0.810 [0.795, 0.825] | 0.137 [0.129, 0.146] |
| brightness-only (variant: background removed in all bands) | 20 | 0.00316 | 0.4639 [0.4447, 0.4834] | -0.0456 [-0.0571, -0.0327] | 0.0297 [0.0218, 0.0382] | 0.405 [0.368, 0.447] | 0.798 [0.784, 0.813] | 0.147 [0.139, 0.155] |

### Sample B, task binary_class (validation clumps 569; training 2,300)

| Configuration | features | penalty | log_loss [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | average_precision | accuracy | balanced_accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.6649 [0.6523, 0.6775] | - | - | 0.373 [0.334, 0.411] | 0.627 [0.589, 0.666] | 0.500 [0.500, 0.500] |
| resnet18 field (no validity) | 2560 | 1 | 0.5688 [0.5397, 0.6000] | -0.0961 [-0.1243, -0.0699] | 0.0023 [-0.0212, 0.0273] | 0.641 [0.572, 0.710] | 0.703 [0.664, 0.740] | 0.648 [0.611, 0.687] |
| resnet18 field +validity | 2561 | 1 | 0.5685 [0.5396, 0.5999] | -0.0964 [-0.1243, -0.0701] | 0.0020 [-0.0214, 0.0269] | 0.643 [0.575, 0.711] | 0.703 [0.664, 0.740] | 0.648 [0.611, 0.687] |
| resnet18 field+target (no validity) | 5120 | 1 | 0.5624 [0.5292, 0.5993] | -0.1025 [-0.1351, -0.0704] | -0.0041 [-0.0282, 0.0226] | 0.647 [0.579, 0.718] | 0.696 [0.661, 0.733] | 0.650 [0.613, 0.688] |
| resnet18 field+target +validity | 5121 | 1 | 0.5623 [0.5291, 0.5992] | -0.1026 [-0.1353, -0.0705] | -0.0042 [-0.0283, 0.0224] | 0.647 [0.579, 0.718] | 0.696 [0.661, 0.733] | 0.650 [0.613, 0.688] |
| convnext_tiny field (no validity) | 3840 | 1 | 0.5615 [0.5271, 0.5981] | -0.1034 [-0.1373, -0.0713] | -0.0049 [-0.0307, 0.0202] | 0.665 [0.598, 0.730] | 0.703 [0.664, 0.742] | 0.659 [0.621, 0.698] |
| convnext_tiny field +validity | 3841 | 1 | 0.5614 [0.5272, 0.5978] | -0.1035 [-0.1375, -0.0714] | -0.0051 [-0.0309, 0.0200] | 0.665 [0.598, 0.731] | 0.703 [0.664, 0.742] | 0.659 [0.621, 0.698] |
| convnext_tiny field+target (no validity) | 7680 | 1 | 0.5520 [0.5129, 0.5920] | -0.1129 [-0.1491, -0.0751] | -0.0144 [-0.0420, 0.0142] | 0.687 [0.620, 0.751] | 0.719 [0.682, 0.759] | 0.677 [0.637, 0.717] |
| convnext_tiny field+target +validity | 7681 | 1 | 0.5518 [0.5128, 0.5915] | -0.1131 [-0.1494, -0.0753] | -0.0146 [-0.0424, 0.0140] | 0.687 [0.621, 0.751] | 0.717 [0.680, 0.757] | 0.676 [0.636, 0.717] |
| brightness-only | 20 | 0.001 | 0.5665 [0.5318, 0.6028] | -0.0985 [-0.1311, -0.0649] | - | 0.651 [0.580, 0.718] | 0.736 [0.699, 0.773] | 0.695 [0.656, 0.733] |
| brightness-only (variant: background removed in all bands) | 20 | 0.00316 | 0.5708 [0.5380, 0.6024] | -0.0941 [-0.1242, -0.0662] | 0.0043 [-0.0063, 0.0148] | 0.656 [0.587, 0.719] | 0.712 [0.675, 0.747] | 0.664 [0.625, 0.701] |

### Sample B, task mean_class (validation clumps 569; training 2,300)

| Configuration | features | penalty | rmse [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | mae |
|---|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.4616 [0.4539, 0.4697] | - | - | 0.439 [0.427, 0.451] |
| resnet18 field (no validity) | 2560 | 10 | 0.4258 [0.4140, 0.4378] | -0.0358 [-0.0461, -0.0263] | 0.0003 [-0.0099, 0.0104] | 0.392 [0.379, 0.406] |
| resnet18 field +validity | 2561 | 3.16 | 0.4258 [0.4118, 0.4400] | -0.0358 [-0.0482, -0.0233] | 0.0003 [-0.0114, 0.0120] | 0.384 [0.369, 0.399] |
| resnet18 field+target (no validity) | 5120 | 10 | 0.4250 [0.4115, 0.4388] | -0.0366 [-0.0492, -0.0251] | -0.0005 [-0.0108, 0.0101] | 0.386 [0.372, 0.400] |
| resnet18 field+target +validity | 5121 | 10 | 0.4251 [0.4115, 0.4389] | -0.0365 [-0.0492, -0.0250] | -0.0005 [-0.0108, 0.0102] | 0.386 [0.372, 0.400] |
| convnext_tiny field (no validity) | 3840 | 10 | 0.4197 [0.4062, 0.4340] | -0.0419 [-0.0544, -0.0294] | -0.0058 [-0.0166, 0.0052] | 0.379 [0.365, 0.394] |
| convnext_tiny field +validity | 3841 | 10 | 0.4197 [0.4062, 0.4339] | -0.0419 [-0.0544, -0.0294] | -0.0058 [-0.0166, 0.0052] | 0.379 [0.365, 0.394] |
| convnext_tiny field+target (no validity) | 7680 | 10 | 0.4155 [0.4004, 0.4310] | -0.0461 [-0.0607, -0.0317] | -0.0100 [-0.0210, 0.0018] | 0.367 [0.352, 0.383] |
| convnext_tiny field+target +validity | 7681 | 10 | 0.4155 [0.4004, 0.4310] | -0.0461 [-0.0607, -0.0318] | -0.0100 [-0.0210, 0.0018] | 0.367 [0.352, 0.383] |
| brightness-only | 20 | 0.01 | 0.4255 [0.4101, 0.4399] | -0.0361 [-0.0512, -0.0219] | - | 0.382 [0.366, 0.397] |
| brightness-only (variant: background removed in all bands) | 20 | 0.0001* | 0.4288 [0.4137, 0.4423] | -0.0328 [-0.0468, -0.0193] | 0.0033 [-0.0041, 0.0119] | 0.391 [0.376, 0.405] |

### Sample A, task presence (validation clumps 2,723; training 10,787)

| Configuration | features | penalty | log_loss [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | average_precision | accuracy | brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.5087 [0.4899, 0.5285] | - | - | 0.206 [0.192, 0.221] | 0.794 [0.779, 0.808] | 0.164 [0.155, 0.172] |
| resnet18 field | 2560 | 0.316 | 0.4489 [0.4294, 0.4676] | -0.0599 [-0.0735, -0.0474] | 0.0153 [0.0053, 0.0246] | 0.434 [0.391, 0.482] | 0.801 [0.787, 0.816] | 0.143 [0.135, 0.150] |
| resnet18 field+target | 5120 | 1 | 0.4433 [0.4248, 0.4617] | -0.0654 [-0.0780, -0.0534] | 0.0097 [0.0001, 0.0188] | 0.443 [0.402, 0.490] | 0.803 [0.788, 0.817] | 0.141 [0.134, 0.148] |
| convnext_tiny field | 3840 | 0.316 | 0.4430 [0.4237, 0.4622] | -0.0658 [-0.0785, -0.0533] | 0.0094 [-0.0000, 0.0183] | 0.451 [0.407, 0.492] | 0.804 [0.790, 0.819] | 0.141 [0.134, 0.149] |
| convnext_tiny field+target | 7680 | 1 | 0.4353 [0.4164, 0.4549] | -0.0735 [-0.0861, -0.0615] | 0.0017 [-0.0080, 0.0109] | 0.468 [0.427, 0.511] | 0.809 [0.794, 0.823] | 0.139 [0.131, 0.146] |
| brightness-only | 20 | 0.0001* | 0.4336 [0.4136, 0.4540] | -0.0752 [-0.0889, -0.0625] | - | 0.486 [0.443, 0.534] | 0.811 [0.796, 0.826] | 0.137 [0.129, 0.145] |
| brightness-only (variant: background removed in all bands) | 20 | 0.00316 | 0.4628 [0.4439, 0.4811] | -0.0460 [-0.0579, -0.0338] | 0.0292 [0.0216, 0.0373] | 0.412 [0.370, 0.460] | 0.802 [0.788, 0.817] | 0.146 [0.139, 0.154] |

### Sample A, task binary_class (validation clumps 561; training 2,286)

| Configuration | features | penalty | log_loss [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | average_precision | accuracy | balanced_accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.6662 [0.6536, 0.6788] | - | - | 0.376 [0.337, 0.415] | 0.624 [0.585, 0.663] | 0.500 [0.500, 0.500] |
| resnet18 field | 2560 | 1 | 0.5711 [0.5409, 0.6022] | -0.0951 [-0.1205, -0.0689] | 0.0033 [-0.0206, 0.0266] | 0.646 [0.580, 0.713] | 0.704 [0.668, 0.740] | 0.651 [0.617, 0.688] |
| resnet18 field+target | 5120 | 1 | 0.5645 [0.5287, 0.6023] | -0.1017 [-0.1338, -0.0691] | -0.0033 [-0.0275, 0.0224] | 0.651 [0.588, 0.722] | 0.699 [0.660, 0.736] | 0.654 [0.615, 0.693] |
| convnext_tiny field | 3840 | 1 | 0.5621 [0.5268, 0.5955] | -0.1041 [-0.1352, -0.0748] | -0.0056 [-0.0321, 0.0198] | 0.668 [0.607, 0.734] | 0.704 [0.667, 0.740] | 0.660 [0.623, 0.697] |
| convnext_tiny field+target | 7680 | 1 | 0.5515 [0.5128, 0.5897] | -0.1147 [-0.1492, -0.0804] | -0.0162 [-0.0435, 0.0092] | 0.692 [0.636, 0.753] | 0.717 [0.679, 0.752] | 0.676 [0.639, 0.714] |
| brightness-only | 20 | 0.001 | 0.5678 [0.5332, 0.6053] | -0.0984 [-0.1307, -0.0641] | - | 0.656 [0.591, 0.724] | 0.738 [0.702, 0.774] | 0.699 [0.660, 0.739] |
| brightness-only (variant: background removed in all bands) | 20 | 0.00316 | 0.5724 [0.5394, 0.6077] | -0.0938 [-0.1232, -0.0628] | 0.0046 [-0.0072, 0.0154] | 0.657 [0.594, 0.724] | 0.713 [0.676, 0.750] | 0.668 [0.630, 0.708] |

### Sample A, task mean_class (validation clumps 561; training 2,286)

| Configuration | features | penalty | rmse [95% CI] | diff vs constant [95% CI] | diff vs brightness-only [95% CI] | mae |
|---|---:|---:|---:|---:|---:|---:|
| constant | - | - | 0.4624 [0.4545, 0.4704] | - | - | 0.440 [0.428, 0.451] |
| resnet18 field | 2560 | 10 | 0.4268 [0.4140, 0.4395] | -0.0356 [-0.0463, -0.0250] | 0.0006 [-0.0097, 0.0109] | 0.393 [0.379, 0.407] |
| resnet18 field+target | 5120 | 10 | 0.4236 [0.4096, 0.4376] | -0.0388 [-0.0515, -0.0265] | -0.0026 [-0.0125, 0.0082] | 0.384 [0.369, 0.399] |
| convnext_tiny field | 3840 | 10 | 0.4201 [0.4050, 0.4344] | -0.0423 [-0.0547, -0.0295] | -0.0061 [-0.0177, 0.0048] | 0.380 [0.365, 0.395] |
| convnext_tiny field+target | 7680 | 10 | 0.4155 [0.3985, 0.4309] | -0.0469 [-0.0621, -0.0322] | -0.0107 [-0.0227, 0.0004] | 0.368 [0.351, 0.384] |
| brightness-only | 20 | 0.01 | 0.4262 [0.4101, 0.4414] | -0.0362 [-0.0510, -0.0226] | - | 0.382 [0.366, 0.398] |
| brightness-only (variant: background removed in all bands) | 20 | 0.0001* | 0.4294 [0.4145, 0.4436] | -0.0330 [-0.0468, -0.0188] | 0.0032 [-0.0039, 0.0120] | 0.391 [0.376, 0.406] |

`*` = selected penalty is the first or last value of the grid.  Differences: configuration minus reference (negative = better for log loss and RMSE), paired over the same bootstrap resamples.


Files with the same numbers: `outputs/results_validation.csv` (every configuration, all metrics, point estimate and interval, paired differences, selected penalty and grid-edge flag), `outputs/grid_results.csv` (all 624 fits: sample, task, network, feature set, validity, penalty, scikit-learn parameter, every validation metric, training main metric, iterations, converged flag, fit seconds, selected flag), `outputs/selected_configs.csv`, `outputs/val_predictions_{S}_{task}.csv` (per validation clump: the selected prediction of every configuration, the constant and the controls), `outputs/fits/` (per-configuration json and the 13 prediction vectors).

### Supplementary: the other reading of the penalty grid (not used for any selection above)

The same 13 numbers were also passed directly as scikit-learn's `C` (logistic) and `alpha` (ridge), everything else unchanged (`fit_probe.py --reading native`; results in `outputs/native_reading/`, same file layout, same bootstrap seeds). Under the primary reading the selected logistic C of the network configurations is 1/(n*lambda) = 2.9e-4 (lambda 0.316, presence) to 9.2e-5 (lambda 1, presence) or 4.3e-4 (lambda 1, binary class), and the selected ridge alpha is n*lambda = 23,000 (lambda 10, mean class). Other reading, network configurations: 6 of 24 logistic configurations select the first grid value (C = 1e-4, the strongest penalty of that grid) and 12 of 12 ridge configurations select the last (alpha = 100, the strongest penalty of that grid); their mean-class validation RMSE ranges from 0.5183 to 0.7685 against the constant's 0.4616 (B) and 0.4624 (A), and 12 of 12 are worse than the constant. The logistic log losses of the 24 network configurations (both samples) differ from the primary reading's by at most 0.0007. The brightness-only presence control under the primary reading selected the weakest penalty of its grid (lambda = 1e-4, C = 0.92; edge); in the other reading, where C goes up to 100, it selects C = 31.6 and scores 0.4316 [0.4113, 0.4528] against 0.4342 [0.4136, 0.4554] (sample A: C = 100, the last value, 0.4309 against 0.4336; sample B, ConvNeXt-Tiny field + target minus this brightness-only control: +0.0038 against +0.0014 in the primary reading). Fits not converged in 1,000 iterations in this run: 16 of 624 (selected fits: 0). Sample B, configurations without the validity number (`*` = first or last grid value); the primary column is the lambda of the mean-loss form above, the other column the raw `C` or `alpha`.

| Task | Configuration (sample B, no validity) | Primary reading: selected lambda, score | Other reading: selected C (logistic) or alpha (ridge), score | non-converged fits in the 13 (other reading) |
|---|---|---|---|---:|
| presence | resnet18 field | 0.316, 0.4481 | 0.000316, 0.4482 | 0 |
| presence | resnet18 field+target | 1, 0.4433 | 0.0001*, 0.4432 | 0 |
| presence | convnext_tiny field | 0.316, 0.4430 | 0.000316, 0.4430 | 5 |
| presence | convnext_tiny field+target | 1, 0.4356 | 0.0001*, 0.4355 | 0 |
| presence | brightness-only | 0.0001*, 0.4342 | 31.6, 0.4316 | 0 |
| presence | constant | n/a, 0.5095 | n/a, 0.5095 | - |
| binary_class | resnet18 field | 1, 0.5688 | 0.000316, 0.5693 | 0 |
| binary_class | resnet18 field+target | 1, 0.5624 | 0.000316, 0.5618 | 0 |
| binary_class | convnext_tiny field | 1, 0.5615 | 0.000316, 0.5618 | 0 |
| binary_class | convnext_tiny field+target | 1, 0.5520 | 0.000316, 0.5521 | 0 |
| binary_class | brightness-only | 0.001, 0.5665 | 0.316, 0.5665 | 0 |
| binary_class | constant | n/a, 0.6649 | n/a, 0.6649 | - |
| mean_class | resnet18 field | 10, 0.4258 | 100*, 0.5871 | 0 |
| mean_class | resnet18 field+target | 10, 0.4250 | 100*, 0.7591 | 0 |
| mean_class | convnext_tiny field | 10, 0.4197 | 100*, 0.5183 | 0 |
| mean_class | convnext_tiny field+target | 10, 0.4155 | 100*, 0.5648 | 0 |
| mean_class | brightness-only | 0.01, 0.4255 | 10, 0.4255 | 0 |
| mean_class | constant | n/a, 0.4616 | n/a, 0.4616 | - |

## Sanity tests

Mac, `outputs/tests_mac.log`: 28 passed (24 of the library and the export, 4 on the outputs). pt10, `outputs/logs/tests_pt10.log`: 29 passed (21 torch tests with random-initialised models on CPU and GPU, 8 on the saved features with the real weights).

| Required check | Test |
|---|---|
| band replication and resize | `test_band_images_shape_replication_and_order` (3 identical channels; image index = clump * 5 + band; equals an independent numpy bilinear resize within 5e-5, a float32 rounding bound), `..._no_colour_normalisation_and_range_kept`, `..._pixel_to_block_geometry` |
| pooling weights sum to 1; equal the plain mean for a full mask | `test_ellipse_weights_sum_to_one_and_full_mask_is_uniform`, `test_pooling_full_mask_equals_plain_mean_and_weights_normalised[cpu, cuda]` |
| ellipse downsampling | `test_cell_overlap_matrix_rows_cover_the_field`, `test_ellipse_downsampling_matches_independent_block_sum` (difference < 1e-12), `test_ellipse_weights_localisation_and_empty_mask_rejected` |
| no weight updates; eval mode; no_grad | `test_no_weight_update_eval_mode_no_grad[both nets]` (SHA-256 of all parameters and buffers before = after, three passes), `test_extract_refuses_training_mode`, `test_state_hash_detects_changes`; in production `extract_features.py` compares the same hash before and after every (sample, network): equal in all four (`outputs/extraction_summary.json`) |
| feature determinism | `test_feature_determinism_same_batch[both nets, cpu and cuda]`; and the 200-clump rerun below |
| export has no test ids; labels aligned with ids | `test_export_contains_no_test_clump[B, A]`, `test_export_labels_aligned_with_ids_and_equal_to_loader_labels[B, A]` (the exported labels equal `load_inputs(..., task=...)` labels and ids for every task and partition), `test_export_eligible_counts_match_dataset_readme` |
| saved features are right | `test_saved_features_equal_independent_recomputation[B/A x 2 nets]`: 5 to 7 clumps per case through the real weights with a forward hook, numpy resize, block-sum weights, float64 pooling; maximum difference below 2e-4 of the feature scale |

**GPU determinism (200 clumps, `outputs/determinism_gpu.json`).** For each sample and network, 8 production batches of 25 clumps (200 clumps, seed 20261127) were recomputed. With the identical batch composition the features are bit-identical to the saved ones (maximum absolute difference 0.0, 100% of values identical, field and target, all four cases). With batches of 7 clumps instead of 25 (different composition) the maximum absolute difference over the four cases is 3.24e-05 (1.9e-06 at most of the largest feature value of that case; the fraction of bit-identical values is between 4% and 51%). Settings: strict fp32 (no TF32), `cudnn.deterministic=True`, `cudnn.benchmark=False`.

## Timing, memory and size

- Weights download 644.7 s (ResNet-18) and 180.4 s (ConvNeXt-Tiny); data copy to pt10 about 2.5 min (3.6 GB, about 20 MB/s); export build 5.0 s (B) and 3.7 s (A) plus checks.
- Feature extraction (`outputs/extraction_summary.json`; wall seconds for 14,035 / 13,954 clumps, 5 images each): B resnet18 14.4 s (5012 images/s); B convnext tiny 64.2 s (1103 images/s); A resnet18 14.4 s (4984 images/s); A convnext tiny 64.7 s (1087 images/s). Batch 25 clumps (125 images). Peak GPU memory allocated 884 / 892 MiB (ResNet-18, B / A) and 1,629 / 1,627 MiB (ConvNeXt-Tiny); reserved 930 / 934 and 2,384 / 2,388 MiB; `nvidia-smi` total used 1,555 to 1,569 MiB (ResNet-18) and 3,019 to 3,023 MiB (ConvNeXt-Tiny) while running (about 320 MiB were already in use by other processes before the run). The GPU was otherwise idle.
- Classifier fits (CPU, 8 worker processes with 2 threads each): primary grid 376 s wall for all 48 configurations (624 fits; sum of single-fit seconds 1736 s); per-fit seconds are in `grid_results.csv`. The supplementary run: 593 s wall (`outputs/logs/fit_native.log`; 3668 s summed single-fit seconds).
- Saved features: 8 float32 files, 1.4 GB (`outputs/features/`, copied back from pt10, SHA-256 equal on both sides); fits 96 files (a few MB).

## Deviations from the plan, literal readings, and things not done

1. **Penalty grid mapping** is a reading (above); a supplementary run with the other reading is reported separately.
2. **Added to the plan:** the brightness-only variant (background removed in all bands), paired bootstrap differences against the controls, and the supplementary other-reading run. None was used for selection.
3. **Brightness "total"** is the plain sum of x over the pixels (not divided by the area); the transform is sign(v) * log1p(|v|), with v in MJy/sr (the plan names no constant).
4. **Extraction details the plan leaves open:** `align_corners=False`; ConvNeXt feature map taken before its LayerNorm2d; strict fp32 with deterministic cudnn; batches of 25 clumps; the target weights are the exact ellipse-area overlap per cell (not a resized or thresholded mask).
5. **Three of 624 fits did not converge in 1,000 iterations** (lowest penalty, ConvNeXt-Tiny field, presence; none selected). `tol` 1e-4 (scikit-learn default).
   **Grid-edge selections (primary reading).** Only the controls reach an edge: the brightness-only presence control (B and A) selects the weakest penalty of the grid (lambda = 1e-4), and the variant control selects it for the mean class. Network configurations select interior values (lambda 0.316, 1 or 10 of the 1e-4 to 100 grid). With a weaker penalty than the grid allows (the other reading goes to C = 100) the primary brightness-only presence control scores 0.0026 (B) and 0.0027 (A) lower in log loss, so in the primary tables that control is limited by the grid (see the supplementary section).
6. **Interval caveat.** The selected penalty was tuned on the validation clumps and then the same clumps scored; the bootstrap holds the selected model fixed.
7. **External access beyond the two authorised weight downloads.** The first run of `capture_environment.py` called `pip list`, which performs pip's own version self-check against PyPI (the output showed "A new release of pip is available") and updated the file `~/.cache/pip/selfcheck/385fc0e1ad71751ae9e6c5efe6ed6b8c71340675b2d948a73b5e9084` on pt10 (modified 2026-11-27 23:09; outside the work directory; I did not delete or restore it). No package was downloaded or installed. The script now passes `--disable-pip-version-check`, and `outputs/environment.json` is from the corrected rerun. Everything else outside the work directory on pt10 is unchanged as far as I can tell: a search of the home directory (to depth 5, excluding the work directory) for files modified in the previous hour listed only desktop-session caches (tracker, gstreamer, ibus, nautilus, gtk bookmarks; the machine rebooted at 22:26) apart from that pip file; I did not use them.
8. **Weights download was slow** (73 kB/s and 634 kB/s on average; 10.7 min for the first file) but did not fail.
9. **Data volume.** The export carries A's normalised images separately (A's constants differ) and an all-zero `A_filled.npy` (A has no filled pixel) for uniformity. The 3.6 GB export stays in the Mac scratch directory (only its index, labels and manifest are in `outputs/export_meta/`); the 1.4 GB of features are in `outputs/features/` as requested. I did not touch any `.gitignore` (outside the write scope); the supervisor may want to ignore `outputs/features/`.
10. **Not done:** field recognition (plan: not part of v1, still required before the paper); re-running the catalogue models on the new IDs (postponed by the user); any test scoring; any other network, layer, pooling or classifier; refitting on train + validation; `Reviews/AUTHORSHIP.md` (outside the write scope); git (read-only).
11. `provenance.json` was written before this README and does not list it.

## Files

| Path | Content |
|---|---|
| `scripts/probe_lib.py` | numpy helpers: ellipse cell weights, brightness features, penalty grid and mapping, metrics, weighted bootstrap metrics |
| `scripts/probe_torch.py` | band images, backbones, feature map, pooling, parameter hash |
| `scripts/build_export.py` | train + validation export and its verification (Mac) |
| `scripts/fetch_weights.py` | official weight download with hash check (pt10) |
| `scripts/extract_features.py`, `determinism_gpu.py`, `capture_environment.py` | feature extraction, GPU rerun, environment (pt10) |
| `scripts/fit_probe.py` | classifier grid (pt10; `--reading native` for the supplementary run) |
| `scripts/aggregate.py`, `make_provenance.py` | selection, bootstrap, tables, provenance (Mac) |
| `tests/test_lib_and_export.py`, `test_outputs.py` (Mac), `test_probe_torch.py`, `test_saved_features.py` (pt10) | the tests above |
| `outputs/features/` | 8 float32 feature files `{B,A}_{resnet18,convnext_tiny}_{field,target}.npy`, shape (n, 5, D), row order of `outputs/export_meta/{S}_index.csv` |
| `outputs/export_meta/`, `export_sha256_*.txt` | export index, labels, manifest, checksums |
| `outputs/fits/`, `grid_results.csv`, `selected_configs.csv`, `results_validation.csv`, `results_tables.md`, `val_predictions_*.csv`, `aggregate_summary.json` | classifier results |
| `outputs/native_reading/` | supplementary other-reading results |
| `outputs/weights_hashes.json`, `extraction_summary.json`, `determinism_gpu.json`, `environment.json`, `provenance.json`, `tests_mac.log`, `logs/` | provenance, timings, environment, logs |

## How to rerun

```bash
export PYTHONDONTWRITEBYTECODE=1
# Mac: export (train + validation only), then copy with rsync and compare checksums
python scripts/build_export.py --out <export_dir>
# pt10, in ~/astro-probe-20261127 with the venv interpreter, TORCH_HOME=$PWD/torch_home, PROBE_WORK=$PWD:
python -I scripts/fetch_weights.py ; python -I scripts/extract_features.py ; python -I scripts/determinism_gpu.py
OMP_NUM_THREADS=2 JOBLIB_TEMP_FOLDER=$PWD/tmp python -I scripts/fit_probe.py --jobs 8
# Mac: copy features and fits back, then
python scripts/aggregate.py ; python scripts/make_provenance.py
```
