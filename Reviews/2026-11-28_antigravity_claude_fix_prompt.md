# Prompt for Claude: Fixing Audited Security, ML, and Pipeline Bugs

```text
Authoring agent/tool: Antigravity (primary assistant)
Model / reasoning effort: unknown (exact backend identifiers not verified; session UI displayed Gemini 4 Neon (High) during prompt planning, with standard execution hand-off)
Date: 2026-11-28
Source chat/session: 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e
Contributors and roles: Antigravity primary assistant drafted this remediation prompt from the 2026-11-28 independent audit at the user's request, incorporating the user's guidance on presence-task conflict handling (P3) and preserving intentional UKIDSS-only clump nulling.
Independence: independent reviewer drafting remediation instructions for another agent (Claude)
Attribution evidence: current chat session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e and write record
Revision history: 2026-11-28, Antigravity: initial remediation prompt
```

---

> **How to use this document:** Hand the prompt block below directly to Claude Code. It is grounded in the independent audit [2026-11-28_antigravity_ml_and_pipeline_code_audit.md](2026-11-28_antigravity_ml_and_pipeline_code_audit.md) and reflects the user's explicit decisions on upstream label handling (`P3` approved for presence-task remediation; UKIDSS-only clump nulling preserved; `P1`/`P2`/`P4` gated behind read-only diagnostics before any upstream change).

---

## Prompt for Claude

Please read `Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md` first, then address the audited security-hygiene, ML methodological, and pipeline bugs according to the phased instructions below.

### Non-Negotiable Guardrails

1. **Never overwrite frozen historical runs or manifests.** Do not modify files inside `Model Backups/`, any frozen run with verified SHA-256 receipts (`Runs/2026-10-20_g3_v1/`, `Runs/2026-10-22_g3_matching_policy_validation_v1/`, `Runs/2026-10-25_yso_classification_v2/`, `Runs/2026-11-02_evo_stats_v1/`, `Runs/2026-11-10_presence_label_v3/`, `Runs/2026-11-15_ml_dataset_v1/`, `Runs/2026-11-15_spatial_datasets_v1/`, `Runs/2026-11-15_model_ready_assembly_v1/`, `Runs/2026-11-21_presence_label_v3_1/`, `Runs/2026-11-21_model_ready_assembly_v2/`, `Runs/2026-11-21_week9_maruccia/`, `Runs/2026-11-21_handwritten_nn/`, `Runs/2026-11-26_tabpfn_v2/`), or existing files in `Reviews/`. Put new experiments, sensitivity runs, and corrected outputs in **new dated run directories** (e.g., `Runs/2026-11-28_*`) unless a step below explicitly targets an unfrozen script/directory without altering frozen SHA-256 receipts.
2. **Strict test-set discipline.** Do **NOT** open, read, or score held-out image `test` data (`47° <= l <= 60°`) or any `y_test_*` / `diagnostics_test_*` files in Phases 1–4. All ML fixes, ablations, and diagnostics must run on `train` and `validation` only (plus read-only checks on already-saved public/non-test metadata).
3. **Preserve intentional upstream policy choices.** Do **NOT** change Policy v3.1's rule that clumps with zero GLIMPSE and zero AllWISE detections (UKIDSS-only clumps; 13 parents) receive `has_detected_yso = null` (insufficient evidence). That behavior is intentional.
4. **Follow `AGENTS.md` and `Reviews/AUTHORSHIP.md`.** Every new review/report/README you write must include the required authorship block with verified model/session metadata (or `unknown` where unverified).

---

### Phase 1 — Security Hygiene, Provenance Locks & Concrete Code Bugs (Implement & Test)

Fix the following concrete engineering and hygiene issues in unfrozen scripts (or in new non-frozen copies where the original script is SHA-256-locked by a provenance receipt, clearly documenting which path is patched):

1. **Eliminate unsafe `pickle` deserialization (`S1`):**
   - In `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02b_presence_gpu_repeats.py`, cast string `clump_id` arrays to fixed-width Unicode (`dtype="U32"`) instead of `dtype=object` when saving `.npz` files, and in `04_reproduction_check.py` (line 94) load with `allow_pickle=False` (or verify SHA-256 against a pre-copy manifest before loading if reading historical `.npz` files).
   - In `Runs/2026-11-25_image_cutout_option_b_v1/scripts/rule_b_all.py` (lines 346–352) and any new/future scratch-checkpoint helpers, replace `pickle.load` on `--work-dir` `.pkl` caches with safe serialization (`.npz` with `allow_pickle=False`, Parquet, or JSON).
2. **Harden model weight & checkpoint verification (`S2`):**
   - In `Runs/2026-11-27_image_probe_v1/scripts/fetch_weights.py`, pin the full 64-character (256-bit) official SHA-256 digests for `resnet18-f37072fd.pth` and `convnext_tiny-983f1562.pth` rather than verifying only the 8-character filename prefix, and fix line 25 from `str(TORCH_HOME).startswith(str(WORK.resolve()))` to `TORCH_HOME.is_relative_to(WORK.resolve())`.
   - In `Runs/2026-11-26_tabpfn_v2/scripts/common.py` (or a new non-frozen wrapper if `FROZEN.json` locks `common.py`), ensure `make_model()` enforces `verify_checkpoint(task)` internally rather than relying only on callers.
3. **Add missing governance & metric parity to `Runs/2026-11-21_cell_D_neural/` (`S3`):**
   - Add a `README.md` with the required authorship block, a `FROZEN.json` / SHA-256 manifest recording existing saved artifacts without modifying the saved predictions, and a non-overwriting guard in `evaluate.py` so re-execution cannot silently overwrite `metrics.csv` or `{task}_{part}.csv`.
   - Without refitting any neural weights, compute and report `macro_f1` and `class1_recall` alongside `log_loss`, `AP`, and `accuracy` from the existing saved prediction CSVs (`{task}_{part}.csv`) so comparisons against `week9_maruccia` include the metrics the tree models were selected on.
4. **Fix subprocess fragility & tautological verification checks (`S4`):**
   - In `Runs/2026-11-27_image_probe_v1/scripts/capture_environment.py`, replace `shell=True` string interpolation (`f"{sys.executable} -m pip ..."`) with list-argument `subprocess.check_output([sys.executable, ...], shell=False)`.
   - In `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/08_provenance.py`, remove the hardcoded `/private/tmp/claude-502/...` path dependency and guard/parameterize the `ssh pt10` check so provenance verification does not break offline or after `/tmp` cleanup.
   - In `Runs/2026-11-27_image_cutouts_v2/scripts/run_checks_v2.py` (check #19, `inclusion_rederived`, lines 290–297), re-derive map-edge vs interior invalid-pixel connectivity directly from the mask/source geometry (or explicitly cross-check against `v03_rule_table`) instead of trusting `bh["NEDGE"]` from the builder's own FITS header.
   - In `Runs/2026-11-27_image_cutouts_v2/scripts/catalogue_assembly.py` (lines 182–187), replace the dynamic `a2.EXPECTED_SPLIT_DELTAS[section] = n_aff` overwrite with explicit per-sample expected delta assertions (`{"train": ..., "validation": ..., "test": ...}`) so the delta check cannot silently accept arbitrary drops.
5. **Fix Random Forest `0.50` tie-breaking, missingness indicators & determinism (`M6`):**
   - In new comparison/scoring scripts (mirroring `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py` and `05_aggregate.py`), save `model.predict(X)` explicitly and score hard labels using scikit-learn's `p > 0.5` rule rather than `probe_lib.accuracy` (`p >= 0.5`), eliminating the 19 Sample B and 14 Sample A `presence_random_forest` tie flips.
   - In any new neural or linear tabular models (`cell_D_neural`-style or `combo_catalogue_*`), add binary missingness indicator columns (especially for `f70_1kpc` and `color_70_250`, missing in 64–71% of `presence` rows) before median imputation and standardize heavy-tailed positive features after log transform (`log1p` or `log10`) so missing-70 µm non-detections are not collapsed onto detected-source medians.
   - For LightGBM runs, use deterministic CPU execution (`deterministic=True`, `force_col_wise=True`) or explicitly quantify multi-fit CUDA variance when reporting results, and remove redundant `leaf5_sqrt` from future classification/presence RF grids.

---

### Phase 2 — Image Normalization, Policy Gate & Probe Validation Fixes (New Dated Run, Validation Only)

Create a new validation-only run (e.g., `Runs/2026-11-28_image_probe_v2/`) using `train` and `validation` only:

1. **Fix SPIRE background normalization (`M1`):**
   - Compute training-only normalization constants where `BKGVAL` is subtracted on **all five bands (`70, 160, 250, 350, 500 µm`)** before `y = arcsinh(x / s_band)` and z-scoring `(y - mu_band) / sigma_band`.
   - Verify `z_bkg` distributions across `train` and `validation` (confirming elimination of the SPIRE regional offset on validation, and verifying zero shift in `z_bkg` without reading test labels).
   - Compare validation performance side-by-side against the unsubtracted-SPIRE pipeline so we can quantify how much of `image_probe_v1`'s skill came from diffuse SPIRE background level vs clump structure.
2. **Complete the pending `Policies/image_cutout_policy_v1.md §9` field-recognition gate (`S4`):**
   - On `train` and `validation` inputs (both unsubtracted-SPIRE and all-5-band-subtracted), test whether per-image summary features predict the source Hi-GAL FITS tile better than expected from sky position `(l, b)` alone.
   - Document clear instructions for the user to inspect the `make_sheets_v2.py` contact sheets before any future test unlock.
3. **Fix image-probe fairness and representation issues (`M3`):**
   - **Clip Ridge `mean_class` predictions to `[1.0, 2.0]`** (matching all tabular regressors) during both penalty selection and validation scoring, and check how clipping affects Sample A/B `ResNet-18` and `ConvNeXt-Tiny` rankings.
   - **Expand the penalty grid** for low-dimensional models (`brightness-only` and linear combinations) past `lambda = 1e-4` (e.g., down to `1e-7` or unregularized) so optimal penalties are interior rather than truncated at the grid edge.
   - **Control for clump angular area:** (a) evaluate CNN features augmented with explicit ellipse angular area (`log N_ellipse`), and (b) add an **ellipse-free `brightness-only` control** (field totals/peaks only) for fair comparison against `field`-only CNN probes.
   - **Test representation ablations on validation:** test `ConvNeXt-Tiny` features *after* `model.classifier[0]` (`LayerNorm2d(768)`), and evaluate multi-band input stacking / ImageNet-range input scaling vs single-band unclipped grayscale `[z, z, z]`.
4. **Upgrade bootstrap intervals & check buffer sensitivity (`M5`):**
   - Replace i.i.d. clump bootstrap CIs (`probe_lib.bootstrap_counts`) with cluster bootstrap over `shared_entity_component_id` plus a spatial-block / tile-grouped sensitivity CI to account for the `81.4%` within-validation sky overlap and shared boundary tiles (`HiGAL_l17.600_*`).
   - Run validation sensitivity at `buffer = 1'` and `buffer = 5'` (comparing against `buffer = 0'`) to check stability near `l = 17°`.

---

### Phase 3 — Fair Tabular vs Image Validation Comparison & Mid-IR Ablation (New Dated Run, Validation Only)

1. **Align `presence` selection metrics across model families (`M2`):**
   - On the identical shared `train` / `validation` cohorts (Sample B and Sample A), evaluate **both** the frozen `macro_f1@0.5`-selected Week 9 models (`original` LightGBM/RF) **and** the `log_loss`-optimal models from the same Week 9 sweep (`shallow` LightGBM, `leaf15` Random Forest), reporting `log_loss`, `AP`, `ROC AUC`, `Brier`, `accuracy`, and `macro_f1` consistently—and matching seed aggregation (`seed=42` vs 3-seed mean) across comparators.
2. **Execute the deferred `Policies/yso_classification_policy_v3.md §5` band-overlap ablation (`M4`):**
   - Compare tabular models on the shared validation cohort **with** vs **without** mid-IR-contaminated predictors (`t_bol`, `l_bol`, `lratio`, `l_bol_over_mass`, and explicitly verifying `f21`, `f22`, `f24`, `evol_flag` are never included), alongside `70–500 µm` Herschel-only catalogue features (`mass`, `temp`, `surf_dens`, `f70_1kpc..f500_1kpc`, `color_70_250`, `color_250_350`). This separates true tabular-vs-image modality differences from AllWISE `W4` / MIPS `24 µm` target-band overlap.

---

### Phase 4 — Upstream Label Fix (`P3`) & Read-Only Diagnostics (`P1`, `P2`, `P4`, `P5`)

1. **Fix `classification_conflict_class` in the `presence` target (`P3` — User-Approved Direction):**
   - Draft a short policy amendment (e.g., `Policies/yso_classification_policy_v3_2.md`) for user sign-off before freezing, and implement a new non-destructive presence-label run (`Runs/2026-11-28_presence_label_v3_2/`):
     - For the **presence** task (`has_detected_yso`), treat entities with `classification_conflict_class` (where one branch classifies as `Class I` and the other as `Class II` — i.e., **both surveys agree the source is a YSO**) as positive YSO detections (`has_detected_yso = 1`) rather than withholding them from `N_YSO` and setting conflict-only clumps to `null`.
     - Fix `has_detected_yso_s3_no_conflict_exclusion` so conflict-only clumps are never flipped to `0` ("no YSO").
     - Leave `mean_class` and `binary_class` untouched (still excluding `classification_conflict_class` from `(N_I + 2*N_II)/(N_I + N_II)` because Class I vs Class II is genuinely ambiguous there) unless the user separately asks to change them.
2. **Run read-only diagnostics on `P1`, `P2`, and `P4` and ask the user before changing upstream rules:**
   - **`P2` (Important clarification — DO NOT alter the UKIDSS-only clump `null` rule):** Keep the intentional Policy v3.1 rule that clumps with zero GLIMPSE/AllWISE detections (`N_glimpse + N_allwise == 0`) are `null`. Instead, run a **read-only diagnostic** on `Runs/2026-10-25_yso_classification_v2/outputs/cell_D_detection_labels.parquet` and `Runs/2026-10-22_g3_matching_policy_validation_v1/four_way/cell_D_detection_accounting.parquet` decomposing the `548` `unmatched_under_policy` native Class I/II YSOs excluded by `has_in_radius_candidate == True` (`count_eligible = False`) into:
     1. Those with `GW_candidate_count_within_radius > 0` (AllWISE cross-survey ambiguity), vs.
     2. Those with `GW_candidate_count_within_radius == 0` and `GU_candidate_count_within_radius > 0` (clean GLIMPSE YSOs with no AllWISE candidate within `2.0"`, disqualified solely because unused UKIDSS stars fell within `1.0"`).
     Report the exact entity and clump-level counts so the user can decide whether `has_in_radius_candidate` should be restricted to `GW` (or kept as-is).
   - **`P1` (`N_classified == 0` negatives):** Report a read-only validation sensitivity comparing metrics with vs without the `1,007` Cell D `has_detected_yso == 0` clumps where `N_classified == 0` (and `1,122` where `N_eligible_non_excess == 0`), and ask the user whether those unclassifiable clumps should also be masked to `null`.
   - **`P4` (`UW` edge deletion in Cells C & D):** Run a read-only count of how many non-triangle chains (`G1–U1` + `U1–W1` with failed `G1–W1`) were disconnected into separate entities by deleting `UW` edges on hub members in `build_four_way_detection_ledgers.py:47–49`.
3. **Non-destructive fixes for visual overlays & astrometric $\chi^2$ (`P5`):**
   - If any new blinded image-review overlays or crossmatch $\chi^2$ diagnostics are generated in future runs, fix the Galactic-to-ICRS `PA` transformation (replacing the buggy Equatorial `era/edec` offset formula in `prepare_blinded_image_review.py:87–88`) and remove the extra `cos(dec)` multiplier on already tangent-plane `dra`/`sigra` (`crossmatch_surveys_g3_v1.py:372–380`). Leave frozen October run outputs untouched.

### Acceptance Criteria & Reporting

- All unit and regression tests in each touched/new run must pass without skipped assertions (`pytest`), plus new targeted regression tests for:
  - `allow_pickle=False` `.npz` loading and full 256-bit weight hash checks,
  - `model.predict(X)` vs `p > 0.5` tie-breaking on exact `0.50` probabilities,
  - all-5-band background subtraction & zero `z_bkg` shift across splits,
  - Ridge `[1, 2]` clipping parity, and
  - `classification_conflict_class` presence counting (`has_detected_yso = 1` and `s3` consistency).
- Record full SHA-256 provenance manifests for every new run and report all validation changes clearly in new run READMEs with proper `Reviews/AUTHORSHIP.md` attribution. Do **not** score any held-out `test` partition until the user reviews the Phase 2–4 results and explicitly authorizes test evaluation.
