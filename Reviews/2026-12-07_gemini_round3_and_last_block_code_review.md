# Independent Code Review: Round 3 Frozen Image Probe, Shared-Train Refit, and Week 11 Last-Block Fine-Tuning

```text
Authoring agent/tool: Antigravity (primary assistant; Gemini)
Model / reasoning effort: unknown (exact backend identifier not verified; session UI displayed Gemini 4 Neon (High) during code inspection and diagnosis, with standard execution hand-off for file creation)
Date: 2026-12-07
Source chat/session: d46affb2-6861-4cb9-8620-b3eed0b8ab80
Contributors and roles: Antigravity primary assistant inspected the Round 3 image probe scripts/configs/outputs, shared-train refit scripts/outputs, saved heads, Week 11 last-block notebook, and week11_inputs.zip archive, executed read-only stdlib Python parity/inspection checks, and authored the diagnosis; execution hand-off wrote this review file and updated Reviews/AUTHORSHIP.md at the user's request.
Independence: independent reviewer (no code, notebooks, policies, or datasets in this repository were authored by Antigravity or in this session)
Attribution evidence: current chat session d46affb2-6861-4cb9-8620-b3eed0b8ab80 and write record
Revision history: 2026-12-07, Antigravity (Gemini): initial review documented in Reviews/ at the user's request
```

---

## Scope and Inspected Artifacts

- **Repository commit (`git HEAD`):** `33446f9e`
- **Inspected locally (read-only):**
  - Round 3 frozen image probe: `Runs/2026-11-28_image_probe_v2/configs/rerun_config.json`, `Runs/2026-11-28_image_probe_v2/scripts/{extract_features_v2.py, probe_torch_v2.py, fit_probe_v2.py, v2_heads.py, v2_lib.py, v2_metrics.py, probe_lib_v1.py, repr_plans.py, v2_norm.py, build_export_v2.py, v2_data.py, v2_labels.py, aggregate_v2.py}`, and `Runs/2026-11-28_image_probe_v2/outputs/{results_validation_v2.csv, edge_flags_v2.csv, aggregate_summary_v2.json, field_recognition_gate.md, normalization_constants_v2.json, pt10_logs/extraction_checks_v2.json}`.
  - Standardization remediation check: `Runs/2026-11-29_issue3_gray_imagenet_fix_v1/README.md`.
  - Round 3 shared-train refit: `Runs/2026-11-29_round3_shared_train_followup_v1/scripts/{01_refit_shared_train.py, st_lib.py}`, `Runs/2026-11-29_round3_shared_train_followup_v1/outputs/{refit_results_shared_train.csv, like_for_like_tables.md, heads_verification_shared_train.json, cohort/cohort_rows.csv, fits/B__b0__allsub__gray__convnext_tiny__none__field_target__none__presence.{json,npz}}`, and `Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/B__b0__allsub__gray__convnext_tiny__none__field_target__none__presence.{json,npz}`.
  - Week 11 last-block fine-tuning: `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb` (local copy with empty `outputs: []`) and all 7 members of `Runs/2026-12-06_last_block_colab/week11_inputs.zip` (`head.npz`, `images.npy`, `pool.npy`, `probe_torch_v2.py`, `receipt.json`, `repr_plans.py`, `rows.csv`).
- **Not accessible:**
  - The executed Colab notebook with saved cell outputs.
  - The Google Drive run directory `My Drive/AstroWeek11/runs/20261206T100444685357Z/`.

---

## Executive Summary

Overall, the **data plumbing, leakage discipline, feature extraction, and Round 3 → Week 11 handoff are clean and verified** (bit-for-bit head/reference parity, intact gradient flow, and zero train/validation cluster overlap).

However, there is **one major training-objective flaw in `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb`** (compounded by a high AdamW minibatch noise floor) that will reliably cause **all three arms — including `head_only` — to degrade on epoch 1 and revert to epoch 0**, regardless of whether last-block fine-tuning could improve predictions. In Round 3, there is also a **known numerical standardization bug affecting ResNet-18** (still unpatched in the shared-train refit, though ConvNeXt-Tiny is unaffected) and an **L-BFGS convergence flaw in `logN_free` controls**.

---

## Findings by Severity

### High Severity

#### 1. ~1,000× L2 regularization mismatch on the 7,680-dim linear head (`Week11_last_block.ipynb`)
- **Location:** `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb` — Section 6 (`train_arm`, lines 310–344).
- **Evidence & mechanism:**
  - The Round 3 head loaded from `week11_inputs.zip/head.npz` was fit by minimizing
    $$\frac{1}{n}\sum_{i=1}^n \text{BCE}(z_i, y_i) + \frac{\lambda}{2}\|w\|_2^2 \quad \text{with logit } z_i = w^\top x_i + b \text{ and } \lambda = 1.0$$
    (`Runs/2026-11-28_image_probe_v2/scripts/fit_probe_v2.py` lines 82–88; `Runs/2026-11-29_round3_shared_train_followup_v1/outputs/fits/B__b0__allsub__gray__convnext_tiny__none__field_target__none__presence.json` lines 268–279). That penalty keeps $\|w_0\|_2 = 0.1766$ (RMS $|w_{0,j}| \approx 0.0020$, $\max |w_{0,j}| = 0.0096$) with `train_log_loss = 0.4232` and `val_log_loss = 0.4828`.
  - In `train_arm`, `loss = F.binary_cross_entropy_with_logits(logits, labels)` **omits the explicit $\frac{\lambda}{2}\|w\|_2^2$ term completely** and relies only on `AdamW(..., lr=1e-4, weight_decay=0.01)` at `batch_size = 16`.
  - In `AdamW`, decoupled weight decay shrinks $w_j$ by only $\eta \cdot \text{wd} = 10^{-6}$ per step ($\approx 0.064\%$ over a 644-step epoch). In steady state, decoupled `wd` behaves like an L2 penalty of $\lambda_{\text{eff}} \approx \text{wd} \cdot \sigma_g$, where the minibatch gradient RMS for standardized features at $B=16$ is $\sigma_g \approx \sqrt{p(1-p)/16} \approx 0.10$, giving $\lambda_{\text{eff}} \approx 10^{-3}$ — **~1,000× weaker than $\lambda = 1.0$**.
  - The Round 3 grid JSON shows that on these exact frozen features, dropping $\lambda$ from $1.0$ to $10^{-3}$ collapses `train_log_loss` from `0.4232` to `0.0873` while **`val_log_loss` blows up from `0.4828` to `1.2260`** (and even at $\lambda = 0.1$, `val_log_loss` jumps to `0.5106`).
  - Furthermore, because $w_0$ is the stationary point of $\text{BCE} + \frac{1.0}{2}\|w\|_2^2$, the full-batch gradient of unregularized BCE at epoch 0 is $\nabla_w \text{BCE}(w_0) = -w_0$, pushing every coordinate outward toward overfitting from step 1.
- **Impact:** Even the `head_only` control arm immediately un-regularizes and overfits the 7,680-dim head in epoch 1, and `fine_tune_A` / `fine_tune_B` inherit the same head blowup before the last ConvNeXt block can meaningfully adapt. Retaining epoch 0 in all three arms therefore reflects **head under-regularization**, not a clean negative result on last-block fine-tuning.
- **Smallest fix:** Add the exact Round 3 head penalty to the training loss:
  `loss = F.binary_cross_entropy_with_logits(logits, labels) + 0.5 * 1.0 * model.linear.weight.pow(2).sum()`
  and set `weight_decay=0.0` on `model.linear` (avoiding double-penalizing `weight` and stopping decay on `bias`).
- **Diagnostic check:** Run `head_only` first; since epoch 0 is already the global convex minimum of that objective, `val_log_loss` should remain near `0.48284` (within ~`±0.001`) rather than jumping upward on epoch 1.

#### 2. High AdamW minibatch noise floor and cold-start shock (`Week11_last_block.ipynb`)
- **Location:** `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb` — Section 4 (`batch_size = 16`, line 185) and Section 6 (`head_rate = 1e-4`, constant LR, no warmup, lines 311–342).
- **Evidence & mechanism:**
  - Even after restoring $\frac{1.0}{2}\|w\|_2^2$, running constant-LR `AdamW(lr=1e-4)` at `batch_size = 16` injects large minibatch noise into a 7,680-dim linear layer whose true RMS weight is only `0.0020`.
  - Near the regularized minimum (curvature $H_{jj} \approx \lambda + \overline{p(1-p)} \approx 1.17$, minibatch gradient std $\sigma_g \approx 0.10$), Adam's stationary per-coordinate noise is $\sigma_w \approx \sqrt{\frac{\eta \sigma_g}{2H}} \approx 0.0021 \approx w_{\text{rms}}$, adding $\Delta\|w\|_2^2 \approx 7680 \times 0.0021^2 \approx 0.034$ (comparable to $\|w_0\|_2^2 = 0.0312$) and raising validation log loss purely from minibatch noise.
  - AdamW also initializes with cold `exp_avg_sq = 0`, so the first ~10–20 steps take full $\pm \eta$ steps (`sign(g)`) on already-converged weights without warmup.
- **Smallest fix:** Increase training batch size (e.g., `64` or `128`, or use gradient accumulation), add a linear warmup (e.g., 5–10% of steps) plus cosine LR decay to `0`, and lower `head_rate` (e.g., `1e-5`–`3e-5`).
- **Diagnostic check:** Verify `head_only` stays within `±0.0005` of `0.48284` after epochs 1–2 and `||w - w_0||_2` remains small.

#### 3. Unguarded near-zero training standard deviation in Round 3 and shared-train ResNet-18 probes
- **Location:** `Runs/2026-11-28_image_probe_v2/scripts/probe_lib_v1.py` (`standardize`, lines 139–144) and `Runs/2026-11-28_image_probe_v2/scripts/v2_lib.py` (`standardize_with_area`, `standardization_params`, lines 134–173), imported unchanged by `Runs/2026-11-28_image_probe_v2/scripts/fit_probe_v2.py` (line 135) and `Runs/2026-11-29_round3_shared_train_followup_v1/scripts/01_refit_shared_train.py` (line 72).
- **Evidence & status:**
  - `sd = np.where(sd > 0, sd, 1.0)` only guards exact zero variance. Sparse post-ReLU ResNet-18 channels active on 1–2 training clumps receive `sd` around `1e-7`–`1e-6`, amplifying validation z-scores to `10^3`–`10^5` (`|z|` up to `99,312` in binary class and `142,527` in presence for `v1/gray_imagenet`, and `685`–`1,491` in primary `allsub/gray`).
  - `Runs/2026-11-29_issue3_gray_imagenet_fix_v1/README.md` documents the diagnosis and winsorization patch (`±10`) applied to Round 3 own-train ResNet-18 refits (`v1/gray_imagenet/resnet18` binary-class log loss `0.6659 → 0.5575`; `allsub/gray` shifted by ~`0.001`–`0.004`).
  - However, `01_refit_shared_train.py` imports the **unpatched** frozen `fit_probe_v2.py`, so the **shared-train ResNet-18 refits still carry this bug**.
  - **ConvNeXt-Tiny is immune** because its features are dense and signed (in `week11_inputs.zip/head.npz`, `min(scale) = 0.0262`, zero columns `< 1e-3`).
- **Smallest fix:** Floor `sd` (e.g., `max(sd, 1e-3)` or `0.01 * median(sd)`) or winsorize standardized CNN features before any future ResNet-18 refits.

---

### Moderate Severity

#### 4. Indiscriminate `weight_decay = 0.01` on biases, LayerNorm, and `layer_scale` (`Week11_last_block.ipynb`)
- **Location:** `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb` — Section 6 (lines 324–327).
- **Issue:** Passing `model.linear.parameters()` and `model.block.parameters()` with a single `weight_decay=0.01` decays `model.linear.bias` (`-1.5065`, unpenalized in Round 3), `CNBlock`'s `LayerNorm` weight/bias, conv/linear biases, and ConvNeXt's per-channel `layer_scale` parameter.
- **Smallest fix:** Split `model.block` parameters into decay (`p.ndim >= 2` and not norm/`layer_scale`) vs `weight_decay=0.0` (1D parameters, biases, norms, `layer_scale`), and set `weight_decay=0.0` on `model.linear` once the explicit L2 loss term is added.

#### 5. `logN_free` (`×100` scaling) breaks L-BFGS convergence on selected Round 3 controls
- **Location:** `Runs/2026-11-28_image_probe_v2/scripts/v2_lib.py` (`AREA_SCALE["logN_free"] = 100.0`, line 112) and `Runs/2026-11-28_image_probe_v2/scripts/fit_probe_v2.py` (lines 86–91).
- **Evidence:** Multiplying the standardized `log_n_ellipse` column by `100` inflates its variance by `10,000×`, ill-conditioning L-BFGS (`max_iter=1000`). In `Runs/2026-11-28_image_probe_v2/outputs/results_validation_v2.csv`, the **selected** model failed to converge (`selected_converged == False`) in two configurations (`A` and `B`, `b0`, `presence`, `bright_field [v1] + logN_free`, at `lam=1e-7`, with 4 and 6 non-converged grid points respectively), and `fit_probe_v2.py` selects non-converged points without fallback. In addition, `area_only + logN_free` scales its sole column by `100×`, shifting its effective penalty down by `10,000×` and forcing all 8 `area_only + logN_free` configs onto the strong grid edge `lam = 100.0` (`Runs/2026-11-28_image_probe_v2/outputs/edge_flags_v2.csv`).
- **Smallest fix:** Exclude `area_only + logN_free` (redundant with `area_only + logN` + `lam=0`), and use a smaller scale (e.g., `10×`) or a higher `max_iter` / `newton-cg` solver for low-dimensional controls.

#### 6. Cross-GPU baseline mismatch in paired comparisons (`Week11_last_block.ipynb`)
- **Location:** `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb` — Section 7 (lines 461–475, 504).
- **Issue:** `pred['frozen']` is populated from `reference` (computed on pt10 RTX 3090 in Round 3), whereas `pred[arm]` is recomputed on the Colab GPU via `expit(validate(restored(arm)))`. Even when an arm keeps epoch 0 (identical weights), `row_loss(pred[arm]) - row_loss(pred['frozen'])` is non-zero due to cross-GPU fp32 rounding (~`1e-5`), producing a misleading tiny non-zero `delta` and bootstrap interval.
- **Smallest fix:** Set `pred['frozen'] = baseline_prob` (and optionally log `max(abs(baseline_prob - reference))`) so retained epoch-0 checkpoints yield exact `0.0` deltas.

---

### Low Severity (Latent Operational & Cleanliness Bugs)

These did not corrupt the completed Round 3 or shared-train outputs (which passed independent verification), but can fail or mislead on restarts or reuse:

7. **Head-saving guard bypassed on group skip (`fit_probe_v2.py`):** `run_all` (lines 260–262) skips an entire feature group when all fit `.json`/`.npz` files exist without calling `saver.has(s)`, bypassing the fail-closed `RuntimeError` inside `run_spec` (lines 122–124).
8. **Non-atomic final `.npy` save and early skip (`extract_features_v2.py`):** Line 90 skips any job whose output `.npy` files exist before updating `summary[key]` (line 196), while lines 141–142 write those `.npy` files non-atomically via `np.save(...)` (unlike the atomic shards on lines 128–130). A crash mid-write leaves a truncated `.npy` silently skipped on restart.
9. **Hardcoded `"penalty": "l2"` metadata for `lam == 0.0` (`v2_heads.py`):** Line 172 saves `"penalty": "l2"` even when `lam[0] == 0.0` (unregularized). `sk_param` correctly stores `NaN` and `SavedHead.predict_raw` is unaffected.
10. **Minor `log_loss` clipping inconsistency (`Week11_last_block.ipynb`):** Section 6 uses `sklearn.metrics.log_loss` (`eps="auto"` $\approx 2.22\times 10^{-16}$ in sklearn ≥ 1.5), whereas Section 7 `row_loss` and `probe_lib_v1.log_loss` clip at `1e-15`. Identical on well-calibrated probabilities (`[0.024, 0.897]`), diverging only if extreme overfitting produces $|z| > 35$.
11. **Diagnostics & runtime ergonomics (`Week11_last_block.ipynb`):** Logging `train_loss = np.nan` at epoch 0 hides the epoch-0 → epoch-1 jump (recording epoch-0 training log loss `0.4232` makes overfitting immediately obvious); `patience = 2` with `max_epochs = 5` can stop prematurely once warmup is introduced; and fancy-indexing a 9.1 GB disk memmap (`cache[idx]`) with random 16-element slices can cause heavy disk paging on 12.7 GB Colab RAM.

---

## Scientific and Design Limitations (Not Code Bugs)

1. **`ln="none"` and `rep="gray"` carried forward despite Round 3 ablation gains:** In Round 3's `B / b0 / presence / allsub / convnext_tiny / field_target` ablations (`Runs/2026-11-28_image_probe_v2/outputs/results_validation_v2.csv`), applying ConvNeXt's pretrained `LayerNorm2d` after pooling (`ln="pooled"`) beat `ln="none"` (`0.4375` vs `0.4392` log loss; `0.4739` vs `0.4599` AP), and multi-band stacking (`rgb2`, letting CNN filters see cross-band spectral gradients directly) improved further (`0.4342` log loss; `0.4695` AP) with 60% fewer features (`3,072` vs `7,680`). Week 11 intentionally started from the primary `gray / ln=none` reference, so this is a design constraint rather than a bug.
2. **Cluster bootstrap underestimates spatial uncertainty (`Week11_last_block.ipynb` Section 7):** In `week11_inputs.zip/rows.csv`, the `1,809` validation clumps span `1,753` unique `cluster_id`s (97% singletons) packed into just `4` contiguous Hi-GAL tiles (`11, 13.2, 15.4, 17.6`, with `tile = 17.6` spanning the `glon ≈ 17.0°` boundary: 523 train clumps at `[17.03, 18.78]` and 123 valid clumps at `[16.50, 16.97]`). Unlike `aggregate_v2.py` (lines 172–174), `Week11_last_block.ipynb` omits the 0.5° spatial-block bootstrap, making its cluster CIs nearly i.i.d.
3. **Validation selection optimism in embedding export (`Week11_last_block.ipynb` Section 8):** Exporting `fine_tune_A` or `fine_tune_B` after selecting learning rate and early stopping on `valid` and then evaluating downstream fusion on the same `valid` set adds selection optimism. Also note that `branch = 'head_only'` exports the exact same embedding as `'frozen'` because `self.block` is untouched.
4. **Frozen `center`/`scale` buffers during fine-tuning:** Keeping `center`/`scale` frozen preserves epoch-0 continuity, though `min(scale) = 0.0262` means any activation drift in low-variance channels is amplified up to `38×` into the linear head. Refitting the linear head on the fine-tuned features afterward would absorb any scale shift cleanly.

---

## Verified Invariants (What Checked Out Cleanly)

- **Zero leakage and exact cohort alignment:** `rows.csv` in `week11_inputs.zip` matches `Runs/2026-11-29_round3_shared_train_followup_v1/outputs/cohort/cohort_rows.csv` (`10,302` train, `1,809` valid) in exact row order, clump IDs, and labels; `0` cluster overlap; strict longitude separation (`valid ≤ 16.9701°`, `train ∈ [17.0299°, 46.9657°]`).
- **Bit-for-bit head and prediction handoff:** `week11_inputs.zip/head.npz` (`mean`, `scale`, `coef`, `bias`) is byte-identical to row 14 (`lam = 1.0`) of `Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/B__b0__allsub__gray__convnext_tiny__none__field_target__none__presence.npz`, and `rows.csv` `reference_probability` matches `val_pred_raw[14]` to `0.0` max absolute difference (`log_loss = 0.482842603019`). `probe_torch_v2.py` and `repr_plans.py` in `week11_inputs.zip` match `Runs/2026-11-28_image_probe_v2/scripts/` byte-for-byte.
- **Pooling geometry, tensor layout, and gradient flow:** `cell_overlap_matrix` (`probe_lib_v1.py` lines 55–80) matches ConvNeXt-Tiny's exact non-overlapping stride-32 downsampling + `align_corners=False` bilinear resize; `ellipse.repeat_interleave(5, dim=0)` and `torch.cat((field.reshape(n, -1), target.reshape(n, -1)), dim=1)` in `PresenceModel.embedding` match Round 3's `clump * 5 + band` layout; `pool.npy` is `float32`; `copy.deepcopy(final_block).requires_grad_(tune_block)` enables gradients on all `CNBlock` parameters including `layer_scale`; and keeping `.eval()` disables `StochasticDepth` without blocking backpropagation (ConvNeXt has no BatchNorm).
- **Round 3 penalty mapping and head saving:** `C = 1 / (n_train * lam)` for `LogisticRegression` and `alpha = n_train * lam` for `Ridge` exactly match the declared `mean loss + (lam / 2) ||w||^2` objective, and `Runs/2026-11-29_round3_shared_train_followup_v1/outputs/heads_verification_shared_train.json` confirms `0.0` max prediction and standardization discrepancy across all 1,176 saved heads.
