# Round 2 image probe v1: weights were not saved

`Runs/2026-11-27_image_probe_v1/outputs/fits/` holds 96 files: 48 fits, each as one `.npz` and one `.json`. Inspection (npz opened with `allow_pickle=False`, json read as text) found:

- every `.npz` has exactly one key, `val_pred`: float64 validation predictions, shape (13, n_validation), one row per penalty on the grid (n_validation 561, 569, 2723 or 2754 depending on sample and task);
- every `.json` holds the configuration (`sample`, `net`, `feature_set`, `validity`, `task`, `reading`, `n_train`, `n_val`, `n_features`, `main_metric`, `max_iter`, `tol`), the per-penalty `grid` of validation and training scores, and timing.

None of the 96 files contains coefficients or intercepts, so none was copied here. The logistic and ridge probe weights of round 2 were not saved. The probes can be refit cheaply from the extracted features with `Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py` (features are produced by `extract_features.py` on the GPU machine and are not tracked in git).

The frozen ImageNet backbones (ResNet-18, ConvNeXt-Tiny) used by these probes are external files, identified by SHA-256 in the registry (`../../registry.csv`, rows `shared_resnet18_imagenet` and `shared_convnext_tiny_imagenet`).
