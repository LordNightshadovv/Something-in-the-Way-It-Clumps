# Independent Security and ML Methodological Code Audit

```text
Authoring agent/tool: Antigravity (primary assistant)
Model / reasoning effort: unknown (exact backend identifiers not verified; session UI displayed Gemini 4 Carbon (Medium) during the code audit and Gemini 4 Neon (High) during review planning, with standard execution hand-off)
Date: 2026-11-28
Source chat/session: 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e
Contributors and roles: Antigravity primary assistant conducted repository-wide security scans, direct code inspection, and quantitative verification against saved CSV/JSON outputs; three read-only Antigravity research subagents (ff267a70-d25d-4c6b-88cc-5f6bfbf21475, cff2b21f-6b0c-4fa0-a84f-20c8aa1eff69, 60b5c4eb-2775-40fe-81c1-16a60a82a163) performed line-by-line tabular ML, image ML/splits, pickle-opcode, and preprocessing/lineage audits. Review written and saved at the user's request.
Independence: independent reviewer (no code, policies, or datasets in this repository were authored by Antigravity)
Attribution evidence: current chat session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e, subagent transcripts, and write record
Revision history: 2026-11-28, Antigravity: initial review saved to Reviews/ with beginner-friendly summary and full technical findings
```

---

## Plain-English Summary (Beginner-Friendly Overview)

### 1. Is any of the code malicious or cheating?

**No.** Nothing in this codebase is trying to harm your computer, steal data, fake results, or secretly peek at the held-out test set.
- All download scripts only talk to legitimate astronomy archives and official model repositories (PyTorch and Hugging Face), all configuration files use safe YAML loading, git hooks are untouched `.sample` templates, and inspecting every saved model file (`.joblib` and `.npz`) at the binary instruction level showed zero hidden executable payloads.
- Where the pipelines claim the test set (`47° <= l <= 60°`) was locked away (`image_probe_v1`, `image_cutouts_v2`, `tabpfn_v2`, `handwritten_nn`, `catalogue_rerun_shared_v1`), the code genuinely blocked test-set access.

However, there are a few **safety-hygiene and quality-control gaps** (like forgetting to lock a door even though nobody broke in):
1. **Unsafe `pickle` loading on temporary/remote files (`S1`):** Python's `pickle` format can execute arbitrary code when a file is opened. A couple of scripts load `.pkl` scratch files in `/tmp` or `.npz` files copied back from the remote server (`pt10`) with `allow_pickle=True` without checking a cryptographic hash first. Saving plain string arrays instead of Python objects avoids this completely.
2. **Short weight hash checks in `fetch_weights.py` (`S2`):** When downloading ResNet-18 and ConvNeXt-Tiny weights, the script checked only the first 8 hex characters (32 bits) of the SHA-256 fingerprint instead of the full 64-character fingerprint, and ran inside a shared conda environment (`--system-site-packages`).
3. **Missing lock & incomplete metrics in `cell_D_neural` (`S3`):** Unlike the other benchmark runs, `2026-11-21_cell_D_neural` has no `README.md`, no `FROZEN.json` hash lock, overwrites output CSVs if rerun, and omitted `macro_f1` and `class1_recall` from its `metrics.csv`—even though those were the exact metrics the tree baselines had been optimized for.
4. **Skipped policy checks and circular self-tests (`S4`):** Before running `image_probe_v1`, three required sanity checks from `Policies/image_cutout_policy_v1.md` (an independent 64-clump check, user inspection of contact sheets, and a "field-recognition" check for telescope-tile artifacts) were skipped. Also, two validation scripts had checks that trusted builder-written headers or overwritten constants instead of verifying independently.

---

### 2. Main Machine Learning Flaws (Training, Validation & Testing)

These are the issues that **directly distort how good or bad your models look**, or will cause them to fail when tested on new parts of the Galaxy:

1. **The Image Normalization "Background Trap" (`M1` — Critical for Future Image Test Runs):**
   - For 70 and 160 µm images, the code subtracts the surrounding sky brightness (`BKGVAL`) before scaling, so empty sky always sits near `-0.2` across Validation, Train, and Test.
   - For **250, 350, and 500 µm (SPIRE)**, the code **does not subtract the sky background**, yet still divides by the local pixel noise (`BKGSIG`) before taking `arcsinh`. Because the inner Galaxy (`10°–47°`) has bright diffuse dust emission while the outer test region (`47°–60°`) is much darker, the entire SPIRE background drops by **`-1.23σ` to `-1.39σ`** in the held-out Test set!
   - Worse, subtracting SPIRE background in the `brightness-only` control made its validation log loss jump from `0.4342` to `0.4639` (`+0.0297`)—proving that **40% of the image probe's apparent skill over a constant baseline came from reading the unsubtracted diffuse background brightness**, not clump structure. Because Test has much lower background *and* a higher YSO presence rate (`25.4–26.3%` vs `21.2%` in Train), models trained on unsubtracted SPIRE will systematically under-predict YSOs on Test.

2. **Wrong Grading Metric Picked the Most Overfitted Tree Model (`M2` — Distorts Tabular Benchmarks):**
   - In `week9_maruccia`, the `presence` task is imbalanced (~21% "has YSO", ~79% "no YSO"). The hyperparameter sweep picked the winning LightGBM and Random Forest using **`macro_f1` at a fixed `0.5` probability cutoff** without class weighting.
   - A well-calibrated model predicts probabilities around `0.21` and rarely crosses `0.5`, so it gets punished under `macro_f1@0.5`. An **overfitted** model (`original` LightGBM: 800 trees, learning rate `0.2`) pushes probabilities to extremes (`0.0001` and `0.9999`), crossing `0.5` more often and winning `macro_f1` (`0.6103`), **even though its probability accuracy (`log_loss = 0.7438` on val, `0.8141` on test) is far worse than guessing the constant `0.21` base rate (`0.5541`)!**
   - Meanwhile, a gentler `shallow` LightGBM in the **exact same Week 9 sweep** had `log_loss = 0.4871` (competitive with ResNet-18 `0.4833` and Gradient NN `0.4845`), yet was discarded. Every later benchmark (`cell_D_neural`, `handwritten_nn`, `tabpfn_v2`, `catalogue_rerun_shared_v1`) switched to judging `presence` by `log_loss` and `AP` while keeping that overfitted `original` LightGBM frozen—making Catalogue LightGBM look artificially terrible (`0.7531` vs `brightness-only` `0.4702`).

3. **Unfair & Flawed Image Probe Setup (`M3`):**
   - **Grayscale blindness & out-of-range inputs:** Instead of feeding multi-band images together so a CNN can compare 70 µm vs 350 µm at the same pixel, each band is enlarged and copied 3 times into grayscale `[z, z, z]` with values spanning `[-3, +7.4]` (far outside ImageNet's `[-2.1, +2.6]` range). ConvNeXt-Tiny is also tapped *before* its final normalization layer (`LayerNorm2d`).
   - **Erasing clump size from the CNN:** Target pooling divides cell weights by total ellipse area (`area / tot`), wiping out how big the clump is on the sky (`49–686` pixels), whereas the simple `brightness-only` control receives both `ellipse_total` and `ellipse_peak`—whose log difference directly encodes clump area!
   - **Penalty grid cut off `brightness-only` too early:** On `presence`, the penalty grid stopped at `C <= 0.923`, artificially limiting `brightness-only` (`0.4342*`). When allowed up to `C = 31.6` in the supplementary run, `brightness-only` scored **`0.4316`**, beating both ResNet-18 (`0.4433`) and ConvNeXt-Tiny (`0.4356`).
   - **Unclipped Ridge predictions:** Catalogue regression models clip `mean_class` predictions to the valid `[1, 2]` range, while image-probe Ridge models do not—predicting impossible values down to **`0.3789`**. Simply clipping Ridge to `[1, 2]` drops Sample B ResNet-18 RMSE from `0.4184` to `0.4162`, changing the model rankings.

4. **Target-Band Circularity in Tabular Features (`M4`):**
   - The full assembly tables (`X_*.csv`) contain **`f22` (WISE 22 µm / `W4`)**, **`f24` (MIPS 24 µm)**, `f21`, and `evol_flag`. AllWISE `W4` is literally one of the bands used to create the YSO target labels!
   - Even when `data.py` drops those columns and keeps only the 14 `BASE_FEATURES`, Elia's `t_bol`, `l_bol`, and `lratio` were computed by integrating `21–24 µm` fluxes whenever present (median `t_bol / temp` jumps from `1.55` without mid-IR/70 µm to `2.62` with `21–24 µm`). Thus tabular models indirectly receive mid-IR YSO information that 70–500 µm Herschel images do not have.

5. **Hidden Sample Shifts, Bright-Clump Censorship & Overly Narrow Error Bars (`M5`):**
   - **Missing distances bias the tabular sample:** Requiring all 7 physical properties (`complete_physical=True`) drops only **5.2%** of `train` clumps, vs **34.6%** of `validation` and **25.0%** of `test`, shifting the `presence` rate from `21.4%` (train) to `24.1%` (val) to `26.3%` (test) and causing all tabular models to under-predict test probabilities.
   - **Bright Class I protostars censored in images:** Sample B drops **27.5%** of the top 1% brightest 250 µm clumps due to map holes; **92.3% (`12/13`)** of the YSO-hosting clumps dropped by Sample B are young Class I-dominated systems (`binary_class = 0`), compared to `59.0%` in kept clumps.
   - **Overlapping cutouts & shared tiles:** While zero cutouts directly overlap *across* Train/Val/Test, `image_probe_v1` used a `0'` buffer, **215 Validation + 670 Train clumps** share the exact same Hi-GAL tile (`HiGAL_l17.600_*`), and **81.4% of Validation cutouts physically overlap with neighboring Validation cutouts**. Treating rows as independent in `bootstrap_counts` makes confidence intervals too narrow.

6. **Smaller Implementation Bugs (`M6`):**
   - **Random Forest tie-flip:** `02_catalogue_fit.py` saved probabilities without saving `model.predict(X)`, and `05_aggregate.py` thresholded at `p >= 0.5` instead of sklearn's `p > 0.5`. That flipped **19 exact `0.50` ties** in Sample B (`0.7669` reported vs `0.7685` true) and **14 ties** in Sample A.
   - **Median filling erases missing-70 µm physics:** `f70_1kpc` and `color_70_250` are missing in `64–71%` of `presence` rows (a strong starless/no-YSO signal), yet neural and linear models fill missing values with the median of *detected* clumps without adding a "was missing" indicator column.
   - **GPU LightGBM nondeterminism & minor asymmetries:** CUDA `presence_lightgbm` varies by up to `0.124` in probability across identical `seed=42` runs; `leaf5` and `leaf5_sqrt` in the RF sweep were 100% identical duplicates; and `TabPFN`/`gradient NN` report 3-seed means while trees report `seed=42` only.

---

### 3. Upstream Preprocessing, Crossmatching & Label Flaws

Even if the ML code were perfect, some target labels (`y`) coming from the earlier crossmatching and YSO-classification steps have systematic issues:
1. **Unclassifiable clumps labeled "No YSO" (`P1`):** Policy v3.1 only masked **13 clumps** with zero raw GLIMPSE/AllWISE detections. Yet **72.1% of GLIMPSE** and **93.7% of AllWISE** detections fail quality cuts (`unclassified`). As a result, **1,007 Cell D clumps (`7.6%` of negatives)** and **1,678 Cell A clumps (`12.6%`)** are labeled `has_detected_yso = 0` even though **zero** sources in those clumps passed quality gates to be tested (`N_classified == 0`).
2. **2.05 million UKIDSS stars ignored for classification, yet used to veto ~10% of YSOs (`P2`):** G09 Phase 2 relies on shallow 2MASS (`146,635` sources fail `deferred_2mass_irac_identity`), ignoring all 2.05M deep UKIDSS detections—yet `has_in_radius_candidate` counts `GU` UKIDSS neighbors, disqualifying **547–622 genuine native YSOs** when unused UKIDSS stars sit within `1.0"`.
3. **Agreed YSOs withheld as "conflicts" (`P3`):** When GLIMPSE says Class I and AllWISE says Class II (`classification_conflict_class`, 72 Cell D entities), *both* surveys agree it is a YSO—yet it is excluded from `N_YSO`, masked to `null`, and in the `S3` sensitivity column **266 conflict-only clumps are flipped to `0` ("no YSO")**.
4. **Deleted `UW` edges in Cells C & D & survey footprint edges (`P4`–`P5`):** Deleting `UW` edges on hub members in Cells C & D drops `held_unresolved` to `0` and can split one physical source into two separate pairs. Across the Galaxy, GLIMPSE source density drops `2.5x` from Validation (`21.3`/clump) to Test (`8.5`/clump), **33 of 35 clumps with zero UKIDSS coverage** sit in a footprint hole right on the `l ≈ 47°` Train/Test boundary, and `prepare_blinded_image_review.py` drew visual-inspection "G3 ellipses" in Equatorial coordinates instead of Galactic coordinates (thankfully, the actual data filter `filter_catalogs_g3.py` used the correct Galactic frame).

---

## Detailed Technical Audit

### Trace of Verified Production Data Lineage

```text
[Raw Catalogs]
  ├─ Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv
  ├─ Maps & Catalog/Catalogs/HI-GAL CSC (Molinari 2016)/J_A+A_591_A149_higalpmw.fits
  ├─ Maps & Catalog/Catalogs/glimpse_higal_bulk.tbl
  ├─ Maps & Catalog/Catalogs/allwise_higal_bulk.tbl
  └─ .../ukidss_gps_dr8_wsa_crossid/ukidss_gps_dr8_all_pairings.parquet
        │
        ▼
1. Parent Clump Universe (N = 17,596 = 677 exact_name + 16,919 positional_strong <= 5"; 5,228 dropped)
   build_parent_clump_table.py -> higal_parent_clumps_v1.csv
   [NOTE: Legacy ellipse_footprint_filter/filter_catalogs_by_ellipse.py and root crossmatch_surveys.py
    are SUPERSEDED and do NOT feed downstream YSO/ML datasets.]
        │
        ▼
2. G3 Galactic-Frame Ellipse Filtering (283,213 GLIMPSE; 45,801 AllWISE; 2,048,652 UKIDSS)
   Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py
        │
        ▼
3. G3 Positional Crossmatch & 4-Cell Policy Ledgers (Cells A, B, C, D)
   Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/
   (crossmatch_surveys_g3_v1.py, compute_archive_proxy.py, compare_four_cells.py, build_four_way_detection_ledgers.py)
        │
        ▼
4. YSO Classification v2 -> Evo-Stats v1 -> Presence Label v3 (2026-11-10) -> Presence Label v3.1 (2026-11-21)
        │
        ▼
5. Spatial Splits v1 (2026-11-15) + ML Dataset v1 -> Model-Ready Assembly v1 -> Model-Ready Assembly v2 (2026-11-21)
   Feeds: week9_maruccia, cell_D_neural, handwritten_nn, tabpfn_v2, image_cutouts_v2, image_probe_v1, catalogue_rerun_shared_v1
```

---

### Part 1: Security, Deserialization & Governance Findings

| ID | Severity | Location | Finding & Impact |
|---|---|---|---|
| **S1** | **MEDIUM** | [02b_presence_gpu_repeats.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02b_presence_gpu_repeats.py#L59-L60), [04_reproduction_check.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/04_reproduction_check.py#L94), [rule_b_all.py](../Runs/2026-11-25_image_cutout_option_b_v1/scripts/rule_b_all.py#L346-L352) | `02b_presence_gpu_repeats.py` saves `clump_id` as `dtype=object` (pickle) inside `.npz` files on `pt10`, loaded on Mac via `np.load(..., allow_pickle=True)` before `08_provenance.py` hashes outputs. `rule_b_all.py` calls `pickle.load` on external `--work-dir` `.pkl` files before checking `tag`. Static `pickletools.genops` scan across all 20 `.joblib` and 168 `.npz` files confirmed zero malicious opcodes on disk. |
| **S2** | **MEDIUM** | [fetch_weights.py](../Runs/2026-11-27_image_probe_v1/scripts/fetch_weights.py#L24-L64), [tabpfn_v2/scripts/common.py](../Runs/2026-11-26_tabpfn_v2/scripts/common.py#L75-L145) | `fetch_weights.py` derives `w.url` from `torchvision` in a shared `--system-site-packages` conda env and verifies only the 8-hex-char (32-bit) filename hash prefix rather than full 256-bit SHA-256 digests (`weights_only=True` is enforced and recorded full digests in `weights_hashes.json` match official PyTorch `IMAGENET1K_V1` files). Line 25 `str(TORCH_HOME).startswith(str(WORK.resolve()))` is vulnerable to sibling-prefix bypass (`is_relative_to` should be used). In `tabpfn_v2`, `verify_checkpoint()` is called by CLI scripts but not inside `make_model()`. |
| **S3** | **MEDIUM** | [cell_D_neural/train.py](../Runs/2026-11-21_cell_D_neural/train.py#L13-L21), [cell_D_neural/evaluate.py](../Runs/2026-11-21_cell_D_neural/evaluate.py#L57-L80) | Missing `README.md`, `FROZEN.json`, SHA-256 manifest, and one-shot output lock (`evaluate.py` silently overwrites `metrics.csv` and prediction CSVs). `evaluate.py` omits `macro_f1` and `class1_recall` (the exact metrics tree baselines were tuned on; on `presence` test `macro_f1`, LightGBM `0.6060` and RF `0.5961` beat all 3 neural seeds `0.5734–0.5844`). |
| **S4** | **HIGH (Governance) / LOW (Shell)** | [run_checks_v2.py](../Runs/2026-11-27_image_cutouts_v2/scripts/run_checks_v2.py#L290-L297), [catalogue_assembly.py](../Runs/2026-11-27_image_cutouts_v2/scripts/catalogue_assembly.py#L182-L187), [capture_environment.py](../Runs/2026-11-27_image_probe_v1/scripts/capture_environment.py#L27-L45), [08_provenance.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/08_provenance.py#L63-L75) | Mandatory policy gates in [image_cutout_policy_v1.md](../Policies/image_cutout_policy_v1.md#L92-L101) (independent 64-clump check, user inspection of sheets, field-recognition test) were skipped before `image_probe_v1`. `run_checks_v2.py` check #19 trusts builder FITS header `NEDGE` instead of re-deriving map-edge connectivity; `catalogue_assembly.py` sets `EXPECTED_SPLIT_DELTAS[section] = n_aff` dynamically, making the delta check tautological. `capture_environment.py` uses `shell=True` with unquoted `{sys.executable}` (fails on `&`/spaces); `08_provenance.py` hardcodes `/private/tmp/claude-502/...` and `ssh pt10`. |
| **Verified Clean** | — | [build_export.py](../Runs/2026-11-27_image_probe_v1/scripts/build_export.py#L52-L179), [model_input_v2.py](../Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py#L148-L149), [crossmatch_surveys_g3_v1.py](../Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/crossmatch_surveys_g3_v1.py) | No test-set snooping (`0` of `3,450` test IDs in `image_probe_v1`, `max_glon = 46.9657°`), exact WCS/PA geometry in cutouts (`cutout_lib.py:176-213`), strict `clump_id` row alignment across all builders/loaders, safe `yaml.safe_load`, and strict archive host allowlists. |

---

### Part 2: ML Training, Validation & Testing Flaws

#### M1. [CRITICAL] Unsubtracted SPIRE + Local-Scatter `asinh` Normalization Creates `-1.39σ` Test Shift & Background Shortcut
- **Code:** [fit_normalization.py](../Runs/2026-11-27_image_cutouts_v2/scripts/fit_normalization.py#L89-L95), [model_input_v2.py](../Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py#L107-L113), [probe_lib.py](../Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py#L29)
- **Verified `z_bkg` means (Sample B, buffer 0, from `cutout_manifest.csv` + `normalization_constants.json`):**

| Band | Subtracted? | Validation (`10°–17°`) | Train (`17°–47°`) | Held-out Test (`47°–60°`) |
|---|:---:|---:|---:|---:|
| `70 µm` | Yes | `-0.2003` | `-0.2003` | `-0.2003` |
| `160 µm` | Yes | `-0.2486` | `-0.2486` | `-0.2486` |
| `250 µm` | **No** | **`+0.3104`** | **`-0.0603`** | **`-1.3905`** |
| `350 µm` | **No** | **`+0.2593`** | **`-0.0665`** | **`-1.3303`** |
| `500 µm` | **No** | **`+0.2231`** | **`-0.0617`** | **`-1.2310`** |

- **Impact:** In `image_probe_v1` ([README.md](../Runs/2026-11-27_image_probe_v1/README.md#L83-L84)), subtracting SPIRE background (`brightness-only variant`) worsens validation presence log loss from `0.4342` to `0.4639` (`+0.0297`), proving 40% of the gain over constant (`0.5095`) relies on unsubtracted SPIRE background. Because Test drops by `-1.39σ` in SPIRE background while `presence` base rate increases (`0.212` train $\to$ `0.254–0.263` test), models trained on unsubtracted SPIRE will systematically under-predict on Test.

#### M2. [CRITICAL] Selection-Metric vs Evaluation-Metric Inversion on `presence`
- **Code:** [sweep_cell_d.py](../Runs/2026-11-21_week9_maruccia/scripts/sweep_cell_d.py#L63-L77) vs [evaluate.py](../Runs/2026-11-21_cell_D_neural/evaluate.py#L60-L61), [tabpfn_v2/README.md](../Runs/2026-11-26_tabpfn_v2/README.md#L70-L79), [catalogue_rerun_shared_v1/README.md](../Runs/2026-11-27_catalogue_rerun_shared_v1/README.md#L45-L50)
- **Verified Validation Scores (`cell_D_presence_v1/*_42.csv`):**
  - `presence_lightgbm_original` (**selected** by `macro_f1@0.5 = 0.6103`): **`log_loss = 0.7438`**, **`AP = 0.4125`**, `acc = 0.7532` (test `log_loss = 0.8141`)
  - `presence_lightgbm_shallow` (**rejected**, `macro_f1@0.5 = 0.5900`): **`log_loss = 0.4871`**, **`AP = 0.4701`**, `acc = 0.7719`
  - `presence_random_forest_original` (**selected**, `macro_f1@0.5 = 0.5945`): **`log_loss = 0.5044`** (`0.5421` on Sample B), **`AP = 0.4294`**
  - `presence_random_forest_leaf15` (**rejected**, `macro_f1@0.5 = 0.5795`): **`log_loss = 0.4901`**, **`AP = 0.4590`**
- **Impact:** Selecting unweighted `presence` models on `macro_f1@0.5` chose the most overfitted LightGBM (`0.7438`), creating an artificial `~0.26` nat penalty whenever later runs compare `log_loss`.

#### M3. [HIGH] Image Probe Representation, Pooling, Grid Truncation & Unclipped Ridge
- **Code:** [probe_torch.py](../Runs/2026-11-27_image_probe_v1/scripts/probe_torch.py#L44-L86), [probe_lib.py](../Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py#L32-L136), [fit_probe.py](../Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py#L62-L66), [05_aggregate.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/05_aggregate.py#L105-L115)
- **Issues:**
  1. Band-by-band `[z_b, z_b, z_b]` passes remove pixel-level cross-band SED color; unclipped `[-3, +7.39]` z-scores violate ImageNet `[-2.12, +2.64]` statistics; `ConvNeXt-Tiny` features are taken prior to `classifier[0]` (`LayerNorm2d`).
  2. `ellipse_cell_weights` divides by `tot` (`area / tot`), stripping clump angular area from CNN `target` features while `brightness-only` keeps `log(sum)` and `log(peak)` on the exact `3"` pixel mask; `field`-only CNN probes (no ellipse) are compared against `brightness-only` (which uses the ellipse).
  3. `lambda >= 1e-4` ($C \le 0.923$ on `presence`) truncated `brightness-only` (`0.4342*`); in `outputs/native_reading/`, `brightness-only` at `C = 31.6` scores **`0.4316`** (`0.4309` on Sample A), beating both ResNet-18 (`0.4433`) and ConvNeXt-Tiny (`0.4356`). Conversely, `binary_class` / `mean_class` fit $p = 5,120\text{–}7,680$ features on $n_{\text{train}} = 2,300$ ($p \gg n$).
  4. Ridge `mean_class` predictions are unclipped (down to **`0.3789`** on Sample A, **`0.4850`** on Sample B), whereas all tabular regressors clip to `[1, 2]`. Clipping Ridge to `[1, 2]` lowers Sample B ResNet-18 RMSE from `0.41842` to `0.41624`.

#### M4. [HIGH] Mid-IR (`21–24 µm`) Target-Band Circularity in Tabular Features
- **Code:** [build_dataset.py](../Runs/2026-11-15_ml_dataset_v1/scripts/build_dataset.py#L19-L20), [build_assembly.py](../Runs/2026-11-15_model_ready_assembly_v1/scripts/build_assembly.py#L20-L24), [data.py](../Runs/2026-11-21_week9_maruccia/scripts/data.py#L19-L26)
- **Impact:** `X_*.csv` (`X_eligible`, 27 cols) directly contains `f22`/`f22_tot` (WISE 22 µm `W4`, an active KL14 YSO label band), `f24`/`f24_tot` (MIPS 24 µm), `f21`, and `evol_flag`. Even `BASE_FEATURES` / `SELECTED_FEATURES` retain `t_bol`, `l_bol`, `lratio`, and `l_bol_over_mass`, which integrate 21–24 µm fluxes in Elia (2021) SED fits (median `t_bol / temp` rises from `1.548` without mid-IR/70 µm to `2.621` with `f21/f22/f24`). The [yso_classification_policy_v3.md](../Policies/yso_classification_policy_v3.md#L95) band-overlap ablation has not yet been run.

#### M5. [HIGH] Cohort Selection Bias, Spatial Confounding, Shared Boundary Tiles & Anti-Conservative Bootstrap CIs
- **`complete_physical=True` shift ([data.py](../Runs/2026-11-21_week9_maruccia/scripts/data.py#L147-L150)):** Drops **5.2%** of `presence` train (`567/10,851`), **34.6%** of validation (`959/2,774`), and **25.0%** of test (`822/3,286`), shifting `presence` base rate `0.2138 -> 0.2408 -> 0.2634` and causing systematic test under-prediction across all tabular models.
- **Bright Class I censorship ([loss_by_brightness.json](../Runs/2026-11-25_image_cutout_option_b_v1/outputs/loss_by_brightness.json)):** Sample B excludes **27.5% (`39/142`)** of the top 1% brightest 250 µm clumps (Sample A: `36.6%`); **92.3% (`12/13`)** of YSO-hosting clumps excluded by Sample B are Class I-dominated vs `59.0%` retained.
- **Boundary tiles & within-split cutout overlap:** Zero cutouts overlap *across* splits (`0` overlaps), but `image_probe_v1` used `0'` buffer (`3.96'` min Train–Val spacing), **215 Val + 670 Train clumps** share `HiGAL_l17.600_*` across `l=17°` (`67` Test + `564` Train share `HiGAL_l46.200_*` across `l=47°` even at `5'` buffer), and **81.4% of Validation cutouts (`2,307 / 2,834`)** overlap on the sky within Validation—making i.i.d. clump bootstrap CIs ([probe_lib.py](../Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py#L259-L262), [05_aggregate.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/05_aggregate.py#L158)) anti-conservative. Validation (`10°–17°`) also has a `-4.7%` `binary_class` prior shift vs Train (`0.3726` vs `0.4196`).

#### M6. [MEDIUM] Specific Implementation Bugs & Protocol Asymmetries
- **RF `>= 0.5` vs `> 0.5` tie flip ([02_catalogue_fit.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py#L103), [probe_lib.py](../Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py#L165)):** Flips **19 exact `0.50` ties** in Sample B (`0.766888` reported vs `0.768549` true `model.predict`) and **14 ties** in Sample A.
- **Missingness erasure ([cell_D_neural/train.py](../Runs/2026-11-21_cell_D_neural/train.py#L114-L120), [handwritten_nn/scripts/common.py](../Runs/2026-11-21_handwritten_nn/scripts/common.py#L82-L88), [03_probe_refit.py](../Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/03_probe_refit.py#L140-L154)):** `f70_1kpc` and `color_70_250` are missing in `64.3%` train / `71.1%` test `presence` rows; median imputation without indicator columns hides this non-detection signal from neural and linear models.
- **CUDA LightGBM nondeterminism & sweep redundancy ([model.py](../Runs/2026-11-21_week9_maruccia/scripts/model.py#L98), [sweep_cell_d.py](../Runs/2026-11-21_week9_maruccia/scripts/sweep_cell_d.py#L24-L26)):** `deterministic=True` applies to CPU only; CUDA `presence_lightgbm` drifts up to `0.124` in probability across identical `seed=42` fits. `leaf5` and `leaf5_sqrt` are identical for classification/presence, and `TabPFN`/`gradient NN` report 3-seed means vs `seed=42` alone for trees.

---

### Part 3: Upstream Preprocessing, Crossmatching & Label-Construction Flaws

| ID | Severity | Location | Finding & Downstream ML Impact |
|---|---|---|---|
| **P1** | **CRITICAL** | [presence_label_v3_1/scripts/presence_label.py](../Runs/2026-11-21_presence_label_v3_1/scripts/presence_label.py#L214-L225) | Masks only `13` clumps with `N_glimpse + N_allwise == 0`. Because `72.1%` of GLIMPSE and `93.7%` of AllWISE fail quality gates (`unclassified`), **`1,007 / 13,268` (`7.6%`) `has_detected_yso = 0` clumps in Cell D** (`1,678` [`12.6%`] in Cell A) have **`N_classified == 0`** (`1,122` in Cell D have `N_eligible_non_excess == 0`), labeling completely unclassifiable clumps as "no YSO". |
| **P2** | **CRITICAL** | [yso_classification_v2/scripts/run_pipeline.py](../Runs/2026-10-25_yso_classification_v2/scripts/run_pipeline.py#L139-L143), [build_four_way_detection_ledgers.py](../Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/build_four_way_detection_ledgers.py#L78) | G09 Phase 2 relies on shallow 2MASS (`146,635` sources fail `deferred_2mass_irac_identity`), ignoring all `2,048,652` UKIDSS detections—yet `has_in_radius_candidate` sums `GU + GW + UW`, disqualifying **`547–622` native Class I/II YSOs (~10%)** solely because unused UKIDSS stars fall within `1.0"`. |
| **P3** | **HIGH** | [yso_classification_v2/scripts/run_pipeline.py](../Runs/2026-10-25_yso_classification_v2/scripts/run_pipeline.py#L103-L106), [evo_stats.py](../Runs/2026-11-02_evo_stats_v1/scripts/evo_stats.py#L166-L172) | `classification_conflict_class` (GLIMPSE=Class I, AllWISE=Class II; `72` accepted Cell D entities) is excluded from `N_YSO`, masked to `null`, and in `has_detected_yso_s3_no_conflict_exclusion` **flips all `266` conflict-only clumps in Cell D to `0` ("no YSO")**. `discordant_selection` (`118` Cell D entities) vetoes transition disks (`eligible_non_excess` at $\le 8\,\mu\text{m}$, excess at $12/22\,\mu\text{m}$) and $6''$-diluted WISE sources. |
| **P4** | **HIGH** | [build_four_way_detection_ledgers.py](../Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/build_four_way_detection_ledgers.py#L46-L58) | Cells C & D delete accepted `UW` edges if either endpoint is in `GU` or `GW`, zeroing `held_unresolved` (`0` vs `1,208` native YSOs in Cell A) and allowing non-triangle chains (`G1–U1–W1–G2`) to split into two separate `accepted_pair` entities. |
| **P5** | **MEDIUM-HIGH** | [prepare_blinded_image_review.py](../Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/prepare_blinded_image_review.py#L87-L88), [crossmatch_surveys_g3_v1.py](../Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/crossmatch_surveys_g3_v1.py#L372-L380), [yso_classifier.py](../Runs/2026-10-25_yso_classification_v2/scripts/yso_classifier.py#L146-L175), [build_parent_clump_table.py](../Maps%20&%20Catalog/Data%20Exploration%20and%20Visualization%20Scripts/Elia%202021%20Molinari%202016%20accepted%20parent%20clump%20table/build_parent_clump_table.py) | `prepare_blinded_image_review.py` rendered "G3 ellipses" in Equatorial RA/Dec (~$62^\circ$ error; production `filter_catalogs_g3.py` is correct); `offset_chi2_2d` multiplies already-projected `dra`/`sigra` by $\cos\delta$; G09 Phase 2 underestimates dereddened color uncertainties $\sigma_1, \sigma_2$; GLIMPSE source density drops `2.5x` from Validation to Test (`21.3 -> 8.5`/clump); `33` of `35` clumps with `N_ukidss == 0` sit in a UKIDSS hole right at `l ≈ 47°`; `58` parent ellipses cross GLIMPSE I's `|b| = 1.0°` boundary; and `533` overlapping-clump components share identical YSO labels across neighbor ellipses. |

---

## Recommended Priority Actions

1. **Fix SPIRE background normalization (`M1`) and run the pending field-recognition check (`S4`)** before training end-to-end CNNs or unlocking image `test` (`l >= 47°`).
2. **Align validation benchmarks (`M2`, `M3`, `M6`):** re-select tabular `presence` hyperparameters on `log_loss` (or compare `shallow` LightGBM `0.4871`), clip Ridge `mean_class` predictions to `[1, 2]`, widen `brightness-only`'s penalty grid, pass clump angular area to CNN probes, and fix the `> 0.5` vs `>= 0.5` Random Forest tie rule.
3. **Run the `Policy v3 §5` 21–24 µm band-overlap ablation (`M4`)** and sensitivity checks for `N_classified == 0` (`P1`) and `classification_conflict_class` (`P3`), and replace i.i.d. image bootstrap CIs with spatial/component cluster resampling (`M5`).
4. **Harden deserialization & provenance (`S1`–`S3`):** eliminate `allow_pickle=True` / scratch `pickle.load`, pin full 256-bit weight SHA-256s in `fetch_weights.py`, and add `FROZEN.json` / `README.md` to `2026-11-21_cell_D_neural`.
