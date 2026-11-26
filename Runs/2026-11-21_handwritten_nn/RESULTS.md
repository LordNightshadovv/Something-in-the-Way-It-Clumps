# Hand-written 14→4→1 networks: results (Cell D, buffer 0)

| field | value |
|---|---|
| Authoring agent / tool | Claude Code, desktop app (Code tab) |
| Model | claude-opus-5-5. Reasoning effort not verified. |
| Date | 2026-11-21 |
| Session ID | unknown |
| Contributors | Claude (Opus) wrote every weight, the revision reasoning and this report. A Sonnet subagent (requested at xhigh effort) wrote the blinded harness scripts. The user designed the experiment. |
| Independence | This run did not create the benchmarks it is compared with (`Runs/2026-11-21_cell_D_neural`, `Runs/2026-11-21_week9_maruccia`), and none of their outputs were opened before `FROZEN.json` was written. |

## Protocol summary
- **Data.** `load_split(..., "D", 0, task=...)` with the 14 base features.
  - Presence: 10 284 train, 1 815 validation, 2 464 test clumps.
  - Mean class: 2 199 / 437 / 649 clumps.
- **Preprocessing.** Identical to the gradient-trained benchmark: per-task training median fill, then raw-scale z-score.
- **Weights.** Every weight was written by reasoning. v0 was frozen (SHA-256 recorded) before any target was seen. Up to three revisions per task used training diagnostics only. See `REVISION_LOG.md`.
- **Finals.** `presence_v2` and `regression_v3`, frozen in `FROZEN.json` before validation/test labels or benchmark outputs were opened.
- **Disclosed deviation.** The mean-class input table is the presence-positive subset, so presence v0 saw class-conditional input summaries and the implied base rate (about 0.21). The mean-class v0 is clean.

## Held-out scores

### Detected-YSO presence (log loss ↓, AP ↑, acc@0.5 ↑)

| model | val LL | val AP | val acc | test LL | test AP | test acc |
|---|---|---|---|---|---|---|
| constant (train rate 0.214) | 0.554 | 0.241 | 0.759 | 0.584 | 0.263 | 0.737 |
| **hand-written v0 (first)** | 0.619 | 0.316 | 0.701 | 0.594 | 0.396 | 0.712 |
| **hand-written v2 (final)** | 0.501 | 0.450 | 0.769 | 0.539 | 0.489 | 0.735 |
| linear (logistic) | 0.496 | 0.480 | 0.779 | 0.527 | 0.531 | 0.746 |
| random forest | 0.504 | 0.429 | 0.765 | 0.579 | 0.540 | 0.771 |
| LightGBM | 0.744 | 0.413 | 0.753 | 0.814 | 0.495 | 0.759 |
| gradient NN, **16 units** (selected; 3 seeds) | 0.482–0.487 | 0.494–0.500 | 0.778–0.782 | 0.505–0.507 | 0.564–0.573 | 0.769–0.772 |
| gradient NN, 4 units (best config; validation only) | 0.484–0.486 (mean 0.4852) | — | — | not saved | — | — |

The benchmark's validation log loss was used for early stopping and to choose the configuration, so its validation numbers are optimistic. The hand-written network never saw validation, which makes **test** the fair comparison. The four-unit gradient presence networks were not kept: only their validation scores exist in `presence_trials.csv`, so they have no test score.

### Mean class (RMSE ↓, MAE ↓; each eligible clump weighted equally)

| model | val RMSE | val MAE | test RMSE | test MAE |
|---|---|---|---|---|
| constant (train mean 1.452) | 0.452 | 0.426 | 0.460 | 0.431 |
| **hand-written v0 (first)** | 0.487 | 0.451 | 0.482 | 0.442 |
| **hand-written v3 (final)** | **0.4195** | 0.380 | 0.4577 | 0.4115 |
| linear (sigmoid-link) | 0.433 | 0.382 | 0.458 | 0.419 |
| random forest | 0.421 | 0.379 | 0.457 | 0.410 |
| LightGBM | 0.419 | 0.380 | 0.452 | 0.411 |
| gradient NN, **4 units** (selected width; 3 seeds) | 0.420–0.422 | 0.374–0.375 | 0.457–0.463 | 0.414–0.415 |

Full table: `outputs/comparison_with_benchmarks.csv`. Per-row predictions: `outputs/predictions_{task}_{split}.csv`.

## Reading the results
- **Neither first attempt beat the constant baseline.** Both v0 networks were worse than the constant on every proper score and every split. The physics priors produced useful *ranking* for presence (test AP 0.40 vs 0.26), but the scale, the bias and several signs were wrong.
- **Feedback did nearly all the work.** Three training-only revisions brought presence test log loss from 0.594 to 0.539 and AP from 0.40 to 0.49. Mean-class test RMSE went from 0.482 to 0.458.
- **The mean-class network matches the trained models.** On test it is within 0.006 RMSE of LightGBM and ties the four-unit gradient networks, random forest and linear. Every model is only about 0.002–0.008 RMSE better than the constant on test, so this target leaves little signal for anyone. On validation the hand-written net (0.4195) ties the best benchmark, even though the benchmark selected on validation.
- **The presence network sits in the middle of the pack.** On test log loss it beats random forest and LightGBM. It is 0.012 behind logistic regression and 0.033 behind the 16-unit gradient network, and it is last of the trained models on test AP.
- **Presence calibration broke on test.** The mean prediction was 0.168 against an observed 0.263. Test clumps sit lower on the training surface-density z-scale, yet their detection rate at a given within-split rank is higher (quintile rates 0.08 → 0.51 vs 0.09 → 0.39 on train). The absolute surface-density mapping did not transfer across the spatial split, though the ranking did. Validation went the other way and was slightly over-predicted (0.265 vs 0.241).

## Which ideas held up on unseen clumps
Source: `outputs/heldout_idea_checks.txt`. Results are rates or means by group on validation and test, which were not used for any choice.

| idea (unit) | origin | validation | test | verdict |
|---|---|---|---|---|
| Higher surface density means more detected candidates | v0 prior, reinforced by leak | 0.09 → 0.48 across quintiles; `dense_surface` AP(h) 0.43 | 0.08 → 0.51; AP(h) 0.43 | **Held strongly.** Best single presence unit. |
| Bounded "diffuse, low-mass, cold" absence unit | v0 | mean h 0.09 (y=1) vs 0.26 (y=0) | 0.28 vs 0.71 | **Held.** |
| `t_bol` step near 24–29 K (protostellar) | v0 idea, threshold fixed in v1 | 0.17 / 0.25 / 0.34 by band | 0.19 / 0.18 / 0.46 | **Held.** |
| Temperature raises presence | v0, removed in v1 | flat (0.22–0.27) | flat (0.25–0.28) | **Correctly dropped.** |
| Bluer 70 µm colour (more evolved) raises presence | v0 prior, reversed in v1 | red 0.42 > blue 0.28 > no 70 µm 0.15 | 0.56 > 0.39 > 0.18 | **The v0 prior was wrong; the revised "red detected 70 µm = embedded" unit held.** |
| Very luminous clumps raise presence | v0, removed | — | — | Dropped on training evidence, not tested held-out. |
| Mean class starts near 1.6 (Class II-rich) | v0 prior | observed 1.37 | 1.49 | **Wrong.** Class I dominates (median 1). |
| Diffuse or starless clumps carry Class II-rich (field) candidates | v0 (as cold/no-protostar), widened in v1–v3 | no 70 µm: 1.53 vs about 1.25–1.32 detected; corr(h, y) +0.36 | 1.55 vs 1.38–1.47; +0.20 | **Held.** Strongest mean-class idea. |
| Dense clumps are Class I-rich | v0 | surface-density quintiles 1.53 → 1.24 | 1.60 → 1.34 | **Held** as a gradient. The `dense_embedded` unit itself is nearly linear (active for 97–99% of rows). |
| Protostellar or warm, and red 70 µm, lowers mean class | v1 (flipped from v0's "evolved → Class II") | corr(h, y) −0.13; `t_bol` > 29 K: 1.25 | −0.13; 1.43 | **Held**, more weakly on test. |
| Highly evolved clumps (high L/M, warm) turn Class II | v0 prior | — | — | **Wrong sign on training; removed.** On held-out data warm clumps are not Class II-rich either. |
| Luminous or massive (distant) clumps lose Class II | v0 | corr −0.04 | corr −0.12 | Weak but the right sign. |

**Overall.** The ideas that survived are the ones the training feedback confirmed or corrected:
- surface density;
- a starless/protostellar split read through `t_bol` and 70 µm detection;
- the reading that red detected 70 µm means embedded and young.

My prior pictures of "evolved = more Class II" and "bluer 70 µm = more YSOs" were wrong, and both were caught on training data before freezing. The raw-scale z-scores made heavy-tailed features almost useless except as tail flags. Units built in the bounded negative direction (absence, diffuse) were the most robust way to use them.
