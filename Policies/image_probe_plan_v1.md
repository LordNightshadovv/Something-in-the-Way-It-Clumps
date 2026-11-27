# Image probe plan v1 (frozen-network features, stage 3A)

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-27.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user chose band-by-band input, a frozen-network probe with a simple classifier, ResNet-18 with ConvNeXt-Tiny as comparison, the catalogue models' buffer, and pt10 for computation, and postponed re-running the catalogue models on the new IDs. Claude (Opus) chose the remaining details and wrote this record.
Independence: plan written before any image-model result. Not a review.
Attribution evidence: current chat and this write record.
Revision history: 2026-11-27, Claude: initial version, before feature extraction.

## Scope

Implements stage 3A of the research proposal on the dataset `Runs/2026-11-27_image_cutouts_v2/` under the [frozen image specification](image_cutout_policy_v1_2_freeze.md). It settles how the input layers enter a pretrained network, which the freeze left open. **Test data are not used.** Choices are made on validation; a separate dated freeze must precede any test scoring.

## Inputs

- **Buffer:** 0′, the catalogue models' setting.
- **Samples:** B (main) and A, from the dataset's loader with its training-only normalization. Cell D labels.
- **Networks [user]:** torchvision ResNet-18 and ConvNeXt-Tiny, ImageNet-1k weights from the official PyTorch download, verified by hash. All weights stay fixed; batch normalization stays in inference mode.
- **One band at a time [user].** Each normalized band (50 × 50) is enlarged to 224 × 224 by bilinear interpolation and copied into all three colour channels. ImageNet colour normalization is not applied, because the bands are already standardized. Filled pixels in B enter as filled.
- **Features per band,** from the network's final feature map (ResNet-18: 512; ConvNeXt-Tiny: 768):
  - **field:** average over the whole map;
  - **target:** average weighted by the ellipse area covered by each map cell. This replaces the ellipse layer.
- **Validity (B only):** one extra number, the fraction of filled pixels over all bands. This replaces the validity layer.
- **Feature sets:** field only (no ellipse information), and field + target (main). B is reported with and without the validity number.

## Tasks and classifiers

| Task | Model | Main validation score | Also reported |
|---|---|---|---|
| Presence (main) | logistic regression, L2 penalty | log loss | average precision, accuracy at 0.5, Brier score |
| Binary class | logistic regression, L2 penalty | log loss | average precision, accuracy, balanced accuracy |
| Mean class | ridge regression | RMSE | MAE |

- Features are standardized with training statistics. No class weighting.
- The penalty strength is chosen on validation from a fixed grid of 13 values, 10⁻⁴ to 10², evenly spaced in log.
- **Controls on the same IDs:** a constant (training rate or mean) and a brightness-only model. The brightness model uses, per band, the background-subtracted total and peak over valid real pixels inside the ellipse and in the field (log-transformed with a sign-preserving transform), with the same classifier and grid.
- Validation scores are optimistic because the penalty is tuned on them. Report the selected configuration and the full grid, with bootstrap 95% intervals over validation clumps (1,000 resamples).

## Comparisons and limits

- **Catalogue models:** not re-run on these IDs (postponed by the user). Earlier catalogue validation scores used other IDs. They may be shown for context only, never as a matched comparison.
- **Field recognition (v1 section 9)** is not part of this plan and remains required before the paper.
- **Probe results are not the headline result.** They become one only after a dated freeze and a single test evaluation.
