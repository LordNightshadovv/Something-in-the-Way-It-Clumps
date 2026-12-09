# Fresh-session debugging prompt

Please independently debug the sample B, v3.2 YSO presence training pipeline in this repository. Work from the commit containing this handoff. Start with a read-only assessment and report findings with severity, repository-relative paths, cell or function names, and the evidence for each finding. Distinguish confirmed bugs from scientific limitations. Follow the root `AGENTS.md` for review authorship if creating a review document.

Trace these entry points in order, following their imports and reading the corresponding run configurations as needed.

1. **Frozen image probe.** `Runs/2026-11-28_image_probe_v2/configs/rerun_config.json`, `Runs/2026-11-28_image_probe_v2/scripts/extract_features_v2.py`, `probe_torch_v2.py`, `fit_probe_v2.py`, and `v2_heads.py` in that scripts directory. Inspect the five-band representation, field and ellipse pooling, feature order, classifier fitting, penalty selection and saved standardization.
2. **Shared-cohort refit.** `Runs/2026-11-29_round3_shared_train_followup_v1/scripts/01_refit_shared_train.py` and its sibling `st_lib.py`. Check clump IDs, partitions, labels, and saved-head selection against the run's `outputs/` and `Models/round3_post_antigravity/image_probe_v2_shared_train/`.
3. **Catalogue comparator.** `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/02_fit_tabular.py` and sibling `tfc_models.py`. Check which LightGBM configuration and exactly which 14 inputs the fusion comparison uses.
4. **Last-block fine-tuning.** `Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb`, especially sections 3, 5, 6 and 7. Trace gradient flow, initialization, stochastic depth, optimizer groups, batch order, validation and checkpoint reload. Verify that epoch zero is eligible and that the three arms differ only as intended. The observed Colab run reproduced frozen validation log loss 0.482843 on 1,809 clumps and retained epoch zero in all three arms after two epochs. Check the implementation before interpreting that outcome.
5. **Fusion.** `Runs/2026-12-06_fusion_colab/Week11_fusion.ipynb` and `Runs/2026-12-06_fusion_colab/scripts/{build_inputs.py,build_notebook.py}`. Check the frozen embedding join, train-only preprocessing, exact 7,680 versus 7,694 input widths, linear penalty, per-seed neural training, paired cluster resampling, and reference scores. Assess whether the comparisons support a claim that catalogue inputs add predictive information. Real-embedding fusion performance was unmeasured when this handoff was written.

For earlier catalogue training, the Week 9 tree sweep is in `Runs/2026-11-21_week9_maruccia/scripts/sweep_cell_d.py` and the tabular neural training loop is in `Runs/2026-11-21_cell_D_neural/train.py`.

**Reproduction inputs.** The exact `week11_inputs.zip` for the fine-tuning notebook is a private release asset. From an authenticated clone, use `gh release download workspace-backup-2026-11-01 --pattern week11_inputs.zip --dir Runs/2026-12-06_last_block_colab`. Its SHA-256 is `0225dea573ec8cd8eaee66a1ecb7ee19ac0efc1358dfcb573b4f8aa637fbcd5f`. The fusion notebook embeds its smaller catalogue bundle. Its real image embeddings and the fine-tuning checkpoints and epoch histories are in the owner's Google Drive under `My Drive/AstroWeek11/runs/20261206T100444685357Z/`. State which artifacts you could inspect. Use train and validation for debugging; keep held-out evaluation separate. For each material issue, suggest the smallest correction and a check that would catch it.

## Week 11 last-block results by run

These rounds refer to the two Week 11 fine-tuning attempts. Both used Sample B, the v3.2 presence label, 10,302 training clumps and 1,809 validation clumps.

**Round 1 · 6 December 2026.** The frozen validation log loss was 0.482843. All three training arms retained epoch 0 after two epochs. A subsequent code check found that the training loss omitted the saved head’s explicit L2 penalty. AdamW also applied weight decay to the head and its intercept. This limits the interpretation of the first attempt as evidence about last-block fine-tuning. The original checkpoints and histories are under `My Drive/AstroWeek11/runs/20261206T100444685357Z/`. See the [bug diagnosis](../../Reviews/2026-12-07_codex_week11_fine_tuning_and_fusion_review.md).

**Round 2 · 7 December 2026 · corrected L4 rerun.** All arms restored the saved head objective, mean binary cross-entropy plus ½λ‖w‖² with λ = 1 and an unpenalized intercept. Head AdamW decay was disabled, block decay was restricted to eligible weights, and the head learning rate was reduced from 1e-4 to 1e-5 at batch size 16. Paired comparisons used the frozen predictions recomputed on the L4. Frozen validation log loss reproduced to six decimal places, with maximum absolute logit difference 1.65e-6 from the saved reference.

| Arm | Selected epoch | Validation log loss ↓ | Average precision ↑ | Brier score ↓ |
|---|---:|---:|---:|---:|
| Frozen | 0 | 0.482843 | 0.482631 | 0.157799 |
| Head only | 1 | 0.479972 | 0.496074 | 0.156543 |
| Fine-tune A | 1 | 0.478875 | 0.506034 | 0.156071 |
| Fine-tune B | 1 | 0.480028 | 0.507964 | 0.156491 |

All three trained arms stopped after epoch 3. Fine-tune A had the lowest validation log loss. Its paired difference versus frozen was −0.003968 (95% cluster-bootstrap interval −0.007224 to −0.001087). Versus head only, the difference was −0.001097 (−0.003077 to +0.000788), leaving the incremental benefit of updating the block uncertain. These are validation results. The run ended before fusion branch selection or export.

Round 2 scores, predictions, per-arm checkpoints and epoch histories are under `My Drive/AstroWeek11/runs/20261207T084448262765Z/`. The table and paired differences above come from the [executed Colab notebook](https://colab.research.google.com/drive/1G1VN2laPfp7EjZG1_jUa9TyEyj-ThVUI).

Local Mac copies of both fine-tuning attempts and the completed 6 December frozen-embedding fusion run are indexed in the [Week 11 model archive](../../Models/README.md#week-11-colab-archive--december-2026). The fusion run predates the corrected L4 attempt.
