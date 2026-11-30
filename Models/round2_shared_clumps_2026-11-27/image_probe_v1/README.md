# Round 2 image probes: refit and saved (2026-11-29)

The round-2 image probes (`Runs/2026-11-27_image_probe_v1` and the probe refits inside `Runs/2026-11-27_catalogue_rerun_shared_v1`) kept only validation predictions: the `.npz` files in `Runs/2026-11-27_image_probe_v1/outputs/fits/` hold the single key `val_pred`, with no coefficients or intercepts.

On 2026-11-29 the save-run `Runs/2026-11-29_round2_save_v1` refit them from the extracted features (frozen ResNet-18 and ConvNeXt-Tiny ImageNet backbones, brightness-only controls) at the penalties that round 2 selected, and saved the logistic and ridge weights here. Train and validation clumps only; no held-out file was read, copied or scored. The freeze record is `../FROZEN.json`. The refits ran on pt10 with the stack of round 2 (scikit-learn 1.5.2, scipy 1.14.1, numpy 1.26.4), where every refit reproduces round 2's validation predictions **bit for bit (max abs difference 0.0 for all 90)**. On another stack (scikit-learn 1.3.0 / scipy 1.11.4) the L-BFGS logistic path differs by up to 5.6e-3.

## What is stored

| Subfolder | Models | What | Registry ids |
|---|---:|---|---|
| `v1_selected/` | 48 | every image-probe-v1 configuration (sample x network or control x feature set x validity x task), refit on the probe's own training clumps at the penalty selected in v1 | `r2_probe_v1_<stem>` |
| `catrerun_refit_shared/` | 18 | the catalogue re-run's `refit_shared` fits (ResNet-18, ConvNeXt-Tiny field+target, brightness-only; shared-train clumps; the probe's selected penalty) | `r2_catrerun_refit_shared__<S>__<task>__<net>` |
| `catrerun_combos/` | 24 | the exploratory linear combinations (catalogue block alone, + brightness, + ResNet-18, + ConvNeXt-Tiny) at the penalty the re-run selected on the shared-validation clumps; exploratory, not a selection | `r2_catrerun_combo_<name>__<S>__<task>` |
| (aliases) | 18 | the re-run's `refit_probe_own` entries are the same fit as 18 of the v1 models; registered as aliases of those files, not stored twice | `r2_catrerun_refit_probe_own__<S>__<task>__<net>` |

90 models, each one `.npz` and one `.json` sidecar: 9.1 MB in all (v1 4.9 MB, shared 2.1 MB, combos 2.2 MB). No file is above 5 MiB. Registry status `validation_only`. Task names: `presence`, `binary_class` (logistic probes) and `mean_class` (ridge probes).

## Format and loading

`np.load(path, allow_pickle=False)`; numeric arrays only, no pickle. Keys: `coef (p,)`, `intercept ()`, `mu (p,)`, `sd (p,)`, `penalty ()`, `sk_param ()`, `penalty_index ()`, `n_train ()`, `n_iter ()`, `is_logistic ()`, `val_pred (n_val,)`, and for combos `cat_median (14,)`. For a raw feature row `x`: `x_std = (x - mu) / sd`; logistic `p = 1 / (1 + exp(-(x_std @ coef + intercept)))`; ridge `x_std @ coef + intercept`. Combo models take `x = [14 catalogue features (non-finite -> NaN, signed log1p on the first 12, NaN -> cat_median), then the feature block]`. The sidecar holds the feature-set id, penalty, `sk_param`, `n_train`, the SHA-256 of the clump lists, the source feature files and the comparison with round 2. For every model a prediction recomputed from the saved arrays alone equals scikit-learn's (checked by the save-run).

```python
import numpy as np
z = np.load("v1_selected/B__resnet18__field_target__none__presence.npz", allow_pickle=False)
p = 1 / (1 + np.exp(-(((F - z["mu"]) / z["sd"]) @ z["coef"] + float(z["intercept"]))))     # F: (n, 5120) raw CNN features
```

## Provenance

The CNN features, the probe export (brightness arrays, validity) and the probe fits are not in git; they live on pt10 (`~/astro-probe-20261127`) and were verified by SHA-256 against the round-1 probe provenance. The frozen ImageNet backbones are external files identified by SHA-256 in `../../registry.csv` (rows `shared_resnet18_imagenet`, `shared_convnext_tiny_imagenet`). Details of the save-run are in `Runs/2026-11-29_round2_save_v1/README.md`.

## Authorship and revision history

Original version (the "weights were not saved" note): author not recorded in the file.

- 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: the weights were saved by `Runs/2026-11-29_round2_save_v1`; this README rewritten to describe what is stored.
