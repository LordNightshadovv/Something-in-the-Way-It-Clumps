# Round 3 image probe v2: the saved probe heads (540 configurations, train and validation only)

Author: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9. Date 2026-11-29. This README replaces the placeholder of the same name (which said "not yet trained"). Revision: 2026-11-29, round-3 training run (train and validation only): README written after the run; same-agent implementation and run, NOT an independent check.

**Status: `validation_only`.** The user approved training (train and validation) on 2026-11-29; test scoring is NOT approved and no step of the run opened, copied, loaded or scored a held-out file. Label version v3.2 (presence policy v3.2, round 3). Primary background variant `allsub`; `v1` and `nosub` are comparison variants. The experiment record, results and freeze are in `Runs/2026-11-28_image_probe_v2/` (`README.md`, `outputs/results_tables_v2.md`, `FROZEN_round3.json`).

## What is stored here

`2026-11-28_image_probe_v2__label_v3_2/` holds 1,082 files, 347,058,882 bytes (333 MiB), written by `scripts/fit_probe_v2.py` on pt10 (RTX 3090 host, CPU fits) and copied back with rsync, then verified file by file (`shasum -a 256 -c` against the list computed on pt10: 0 differences; `manifest.csv` rewritten on the Mac is byte-identical to the one written on pt10):

| files | content |
|---|---|
| `<key>.npz` (540) | the linear head of one configuration, allow_pickle-free: `coef` (19 or 20 penalties x p), `intercept`, `lam`, `sk_param`, `grid_index`, `feature_mean`, `feature_scale` (training statistics), `area`, `area_scale`, `has_area`, `classes`, `kind`, `task`, `penalty`, `feature_names` (controls only) |
| `<key>.json` (540) | sidecar: configuration (`spec`), `label_version` v3.2 and its receipt, `primary_variant` / `is_primary_variant`, training / validation row counts, the feature layout, which grid indices are saved and the `roles` (grid indices the aggregation selects), solver settings, SHA-256 of every input file (features or brightness array, the export's labels and index) and of the npz |
| `manifest.csv` | path, SHA-256, bytes, kind, key of every other file (sha256 of the manifest: `f2a63c41d8f81db72202060d367881131af089430bbeaf360aab180571211400`) |
| `saving.json` | the saving decision: mode `auto` -> `all` (estimate 0.3448 GB for all penalties, limit 2 GB), 540 configurations, bytes on disk |

`<key>` = `{sample}__b{buffer}__{variant}__{rep}__{net}__{ln}__{featset}__{area}__{task}` for the CNN probes (for example `B__b0__allsub__gray__resnet18__none__field_target__logN__presence`) and `{sample}__b{buffer}__ctrl_{net}__{variant}__{area}__{task}` for the brightness / area controls. 420 CNN heads (140 per task) and 120 control heads (40 per task). **Every penalty of the grid is saved** (lambda 1e-7 ... 1e2 in 19 steps, plus the unregularised option for models with at most 64 features), so a head can be re-scored at any penalty; the penalty the aggregation selected on the validation clumps is the validation minimiser recorded in `Runs/2026-11-28_image_probe_v2/outputs/results_validation_v2.csv` (`selected_penalty`), not a property of the file. The largest file is 1.29 MB; no file exceeds 5 MiB, so no `.gitignore` line was needed (the directory adds 347 MB to the repository if committed).

## What is NOT stored

- **The frozen backbones** (ResNet-18 and ConvNeXt-Tiny ImageNet weights, SHA-256 `f37072fd...07ec` and `983f1562...cd3d`) are external and hash-pinned (registry rows `shared_resnet18_imagenet`, `shared_convnext_tiny_imagenet`); nothing here fine-tunes them.
- **The extracted features** (44 jobs, 96 files, 14,921,074,688 bytes) stay on pt10 (`~/astro-probe-20261128/features`) and are not copied to `Models/` or git. Their manifest (path, bytes, shape, SHA-256 per file) is `Runs/2026-11-28_image_probe_v2/outputs/pt10_logs/features_manifest_v2.csv` (SHA-256 `b49a07dc8b9264ae2626bd377354c96f8ddf2f2819d7b21bb2e3d07f8d8883a4`). They can be regenerated bit for bit: a second extraction of four jobs and the v1-variant features of image probe v1 gave identical SHA-256.
- **The export arrays** (8.57 GB, on pt10 and in the Mac session scratch directory; manifest SHA-256 `14d0cdc8...6a43`, kept in `Runs/2026-11-28_image_probe_v2/outputs/export_meta_v3_2/`).

## How to use a head

```python
import numpy as np
z = np.load("<key>.npz", allow_pickle=False)           # never allow_pickle
# F: the features of the configuration, (n, p) float, laid out as in the sidecar ("feature_layout": field, then target, each 5 images x dim, C order);
# for area != "none" append log N_ellipse (export index column log_n_ellipse) and multiply it by area_scale after standardising
X = (F - z["feature_mean"]) / z["feature_scale"]       # (the area column is handled by Runs/2026-11-28_image_probe_v2/scripts/v2_heads.SavedHead.standardize)
row = int(np.flatnonzero(z["grid_index"] == k)[0])     # k = index into the 19 / 20 penalties
raw = X @ z["coef"][row] + z["intercept"][row]         # mean class: the raw (unclipped) value; the primary scoring clips it to [1, 2]
prob = 1 / (1 + np.exp(-raw))                          # presence, binary class: probability of class 1
```
`scripts/v2_heads.py` (`SavedHead`, `python3 scripts/v2_heads.py --manifest DIR` to rewrite `manifest.csv` and check the sidecars) is the supported reader. **Verified after the fit** (`scripts/verify_heads_v2.py`, on pt10, `Runs/2026-11-28_image_probe_v2/outputs/pt10_logs/heads_verification_v2.json`): all 540 heads, 10,380 penalty heads, applied to the validation rows of the very features and brightness arrays they were fitted on, reproduce the fit's stored raw validation predictions to a maximum absolute difference of 2.3e-13 (tolerance 1e-12), and the stored standardisation equals the one recomputed from the training rows exactly (0.0).

## Things to know before using a head

- **Non-converged penalties.** 68 configurations (66 presence, 2 binary class; 49 ConvNeXt-Tiny, 17 ResNet-18, 2 brightness controls) have at least one penalty whose lbfgs fit hit `max_iter` = 1000 without converging (397 of the 10,380 grid fits, all at penalty <= 1e-3, almost all 1e-7 ... 1e-4). The heads are saved as fitted. Two **selected** heads are non-converged: the field-only brightness control with the v1 background rule plus the free area column, presence, samples A and B, penalty 1e-7. No CNN head that the aggregation selected is non-converged; the selection of the core CNN configurations is at penalties 0.316 to 31.6, far from the small penalties that fail to converge.
- **Grid edges.** 41 selections lie at an edge (29 at the unregularised option of low-dimensional controls, 8 at lambda = 100 for the log N-only control, 4 at lambda = 100 for ResNet-18 field + target [v1, gray_imagenet] in sample B); none of the core `gray` CNN selections of the three background variants is at an edge. List: `outputs/edge_flags_v2.csv`.
- **Training sets.** Each probe was trained on its own sample's train presence-eligible (or class-eligible) clumps, not on the tabular fair comparison's shared-train set; the validation set of a task is the whole validation partition of the sample with an eligible label (B presence 2,759, A presence 2,728; binary class 569 / 561; mean class 569 / 561).
- **Selection on validation.** The penalty of a reported score was chosen on the same validation clumps it is scored on (bootstrap intervals do not include that optimism); a held-out score of these heads would need a separate dated freeze and the user's explicit approval.
- The registry (`../../registry.csv`) lists one row per head (`model_id` `r3_probe_v2_<key>`, storage `git`, status `validation_only`); `Models/README.md` row counts and layout text still describe the earlier state and are for the supervisor to update.
