# Security hygiene and provenance remediation, Phase 1 items S1 to S4 (2026-11-28)

```text
Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (stated by the subagent environment); reasoning effort requested as xhigh by the supervising assistant, effective setting not verified.
Date: 2026-11-28
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session, taken from the scratchpad path; the subagent's own session ID is unknown).
Contributors and roles: Claude Sonnet subagent wrote all patched copies, helper modules, tests, outputs and the cell_D_neural additions listed here, at the request of the supervising Claude Code primary assistant, which relayed Phase 1 items 1 to 4 of Reviews/2026-11-28_antigravity_claude_fix_prompt.md (derived from the independent audit Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md by Antigravity, whose findings S1 to S4 are the specification). Item 5 (M6) is handled by another agent and is not part of this run.
Independence: implementation and its tests by the same agent; not an independent check.
Attribution evidence: current subagent task message and tool/write records of this session; no saved session record was consulted.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28 (later), second Claude Sonnet subagent of the same parent session (fix pass; claude-sonnet-5-5 as stated in its environment, reasoning effort not stated to it: unknown): strict accuracy in the patched 04, single-read verification in `safe_npz` (TOCTOU), check #19 cache copied into the run and hashed, `tools/make_manifest.py`; details in the section "Revision history" at the end.
```

## What this run is

Every script under `Runs/2026-11-25_*`, `Runs/2026-11-26_tabpfn_v2` and `Runs/2026-11-27_*` is SHA-256 recorded by its run (`outputs/provenance.json` / `FROZEN.json`). None of them was edited: the nine originals in the table (all except the in-place `evaluate.py`) were re-hashed at the end of this run and each hash is present in its run's `outputs/provenance.json` or `FROZEN.json`. The fixes are **patched copies** under `patched/` (same sub-directory names as the origin), one **new wrapper** for TabPFN, and one **in-place edit** of the unfrozen `Runs/2026-11-21_cell_D_neural/evaluate.py` (task S3 allows it). No model was refit, no test partition was scored, nothing under `Model Backups/` or `Reviews/` was touched.

All numbers below were produced on the Mac (Python 3.9.18, numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0; no torch, no lightgbm, no tabpfn, no network, no ssh).

## Patched copies (original path, original SHA-256, patched path, what, why)

| # | original path | original SHA-256 | patched path | item | what changed | why |
|---|---|---|---|---|---|---|
| 1 | `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02b_presence_gpu_repeats.py` | `c8f725f0c056dd3099aa9bd79f74237b8da028605e4300265a88bbbf238648b2` | `patched/catalogue_rerun_shared_v1/02b_presence_gpu_repeats.py` | S1 | `clump_id` saved as `<U32` (asserted <= 32 characters) through `safe_npz.save_repeats_npz`, which refuses object arrays; `--work-dir`/`CATRERUN_WORK` option; module code wrapped in `main()` | `np.savez(..., clump_id=va.clump_id.to_numpy())` stored an object array, i.e. a pickle inside the .npz |
| 2 | `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/04_reproduction_check.py` | `5372a9c61b210be7783d3a94862770839bc9bd8cc9f8667e37e62aca0989587d` | `patched/catalogue_rerun_shared_v1/04_reproduction_check.py` | S1 | repeats `.npz` loaded with `allow_pickle=False` (numeric members only); legacy object-dtype `clump_id` only via `load_legacy_object_npz_verified` after the full SHA-256 equals a pinned value; reads the original run read-only and writes only `--out-json`; `main()`; fix pass: accuracy of the repeats with the strict `p > 0.5` rule (`accuracy` in the file) instead of `probe_lib.accuracy`'s `p >= 0.5` | `np.load(..., allow_pickle=True)` on files copied back from a remote host |
| 3 | `Runs/2026-11-25_image_cutout_option_b_v1/scripts/rule_b_all.py` | `636001e4fd5a819476182ba48e804de3bad1a2855ed5eeaf3976b635b21eea97` | `patched/image_cutout_option_b_v1/rule_b_all.py` | S1 | per-band checkpoints are `cand_b{band}.npz` (`safe_cache.py`, `allow_pickle=False`, tag compared before any data member is read); legacy `.pkl` never opened; `--out-dir` required and refused inside the original run | `pickle.load` of `--work-dir` `.pkl` caches before the `tag` was compared |
| 4 | `Runs/2026-11-27_image_probe_v1/scripts/fetch_weights.py` | `b6dedc13166744171ecedfb8c720b2bd35ee4f4bf6beb399866fc243dd3aa253` | `patched/image_probe_v1/fetch_weights.py` | S2 | full 64-hex SHA-256 pinned in `weight_pinning.PINNED_SHA256` and verified before `torch.load(weights_only=True)`; `Path.is_relative_to` containment (`check_torch_home`); torch imported lazily; pure `fetch_one` is testable with stubs | only the 8-hex filename prefix (32 bits) was checked; `str(TORCH_HOME).startswith(str(WORK))` accepts the sibling `<work>-evil` |
| 5 | `Runs/2026-11-26_tabpfn_v2/scripts/common.py` | `05b7e93542b988f52cc58478c68d744fef123c73a71a5e6b5c49b00eb968053d` | `patched/tabpfn_v2/tabpfn_v2_safe.py (NEW wrapper; common.py is not copied or edited)` | S2 | `make_model` calls `common.verify_checkpoint(task)` first; `verified_common()` replaces `make_model` inside the loaded frozen module so `fit_predict` is verified as well | `make_model` passed `model_path` to TabPFN without checking the file; only CLI callers verified |
| 6 | `Runs/2026-11-27_image_probe_v1/scripts/capture_environment.py` | `af2dd65a2a52e0b207f9f378890ff9f3cb3700e4062c70db6f9535d22c6b23a6` | `patched/image_probe_v1/capture_environment.py` | S4 | `sh(cmd)` takes a list and uses `shell=False` (strings rejected); `grep`/`free` pipelines done in Python; heavy imports inside `main()` | `shell=True` with `f"{sys.executable} -m pip ..."` breaks or injects when the interpreter path has spaces or `&` |
| 7 | `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/08_provenance.py` | `2ae93c0641de53b441f60d069b5c0fd0bd025ec0524df86059f95e1387493ea3` | `patched/catalogue_rerun_shared_v1/08_provenance.py` | S4 | no hard-coded `/private/tmp/claude-502/...` (`--probe-export-dir`/`PROBE_EXPORT_DIR`, else recorded `not_checked`); `ssh` only with `--check-pt10`, any ssh failure recorded as `not_checked`; writes only `--out-file`; hashes the ORIGINAL scripts | provenance writer crashed offline or after `/tmp` cleanup and always called `ssh pt10` |
| 8 | `Runs/2026-11-27_image_cutouts_v2/scripts/run_checks_v2.py` | `e6418652a9c87fa6e1dabf99ee17bda044a4a1a7c94831ff59284652652ef3f6` | `patched/image_cutouts_v2/run_checks_v2.py` | S4 | check #19 re-derives edge/interior from source validity + geometry (`check19_independent.py`) instead of `bh["NEDGE"]`; cards compared and reported; `--results-dir` required (outputs never written into the frozen run); `--sections` restriction | check #19 compared INCL_A/B/C with flags built from the builder's own `NEDGE`/`NINTER` cards |
| 9 | `Runs/2026-11-27_image_cutouts_v2/scripts/catalogue_assembly.py` | `d2d206822a626de8df547ff6f410d4edcdf6658ee233ca3c3520ee1755557431` | `patched/image_cutouts_v2/catalogue_assembly.py` | S4 | REQUIRED explicit `expected` dict (`EXPECTED["A"|"B"|"C"|"november_v2"]`: per-partition counts and, for train/validation, ids); `UnexpectedAffectedClumps` raised before `revise_partition`; `a2.EXPECTED_SPLIT_DELTAS` set to the fixed number; ROOT `parents[4]` | `a2.EXPECTED_SPLIT_DELTAS[section] = n_aff` made the v2 delta assertion a tautology |
| 10 | `Runs/2026-11-21_cell_D_neural/evaluate.py` (unfrozen; edited IN PLACE as the task allows) | `bbdddf27e097f77a75d11b2ec043bcced2459a9b78a9e9ddd9dca7eca0cccae3` | same path (edited SHA-256 `ce2d092d6cbdcbe7328cb17265ef7e1d4c65e570f694a2ebf4a8b8501bcb7af1`) | S3 | non-overwriting guard (`resolve_output_dir`, `existing_outputs`, `write_new_csv`, `--force-new-output-dir`); scoring logic unchanged | re-running silently overwrote `metrics.csv` and `{task}_{part}.csv` |

New helper modules (no frozen counterpart): `patched/catalogue_rerun_shared_v1/safe_npz.py`, `patched/image_cutout_option_b_v1/safe_cache.py`, `patched/image_probe_v1/weight_pinning.py`, `patched/tabpfn_v2/tabpfn_v2_safe.py`, `patched/image_cutouts_v2/check19_independent.py`, `patched/image_cutouts_v2/run_check19_trainval.py`, `patched/image_cutouts_v2/fault_injection_check19.py`.

### How the patched copies stay importable and runnable (sibling imports)

* Patched scripts that import frozen siblings put the ORIGINAL scripts directory on `sys.path` and import them **unmodified** (nothing is copied): `cr_common` (04, 08) from `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts`; `option_b_lib`, the pilot `cutout_lib` and `coverage_all` (rule_b_all) from `Runs/2026-11-25_image_cutout_option_b_v1/scripts` and the pilot scripts; `cutouts_v2_lib` and below (run_checks_v2) from `Runs/2026-11-27_image_cutouts_v2/scripts`. `probe_lib` is imported by 04 from the probe run exactly as the original does. `catalogue_assembly.py` still loads the v1/v2 assembly builders by path. `tabpfn_v2_safe.py` loads `Runs/2026-11-26_tabpfn_v2/scripts/common.py` by path (its SHA-256 equals the one in that run's `FROZEN.json`, asserted by a test).
* Patched scripts never write into the frozen runs: 04 writes `--out-json`, 08 writes `--out-file`, run_checks_v2 writes `--results-dir`, rule_b_all requires `--out-dir`; each refuses a path inside the original run.
* `02b_presence_gpu_repeats.py` still needs the frozen week-9 `model.py` under `<work>/frozen` on pt10 (unchanged), and `lightgbm`/CUDA.

## S1: unsafe deserialisation

* The repeats files written by the original 02b are the only `.npz` members with object dtype in the repository: a header-only scan of 168 `.npz` files (no array loaded or unpickled) found exactly 3 object members, `clump_id` of the three `outputs/cat_preds_repeats/*_presence__lightgbm_repeats.npz` files; no `.pkl`/`.pickle` file exists; 10 `.joblib` files exist (not opened). `outputs/unsafe_deserialization_scan.json`.
* Patched 04 reads those legacy files with `allow_pickle=False` (only `probability_class_1` and `y`) and reproduces the original `reproduction_check.json` exactly. reproduction_check.json of the patched 04 equals the original's `models` and spread entries exactly (also with the strict `p > 0.5` accuracy of the fix pass: none of the 20 repeats x 3 cohorts nor the frozen 21 November LightGBM vector has an exact 0.5, so `accuracy_min`, `accuracy_max` and `frozen_21_nov_accuracy` are identical under both rules; `tests/test_reproduction_check_accuracy.py` recomputes them from validation-only files and compares with the saved json; there is no parity switch) (extra keys: `clump_id_member_loaded_as`, `ids_equal_to_frozen_validation_file` = true). The `clump_id` member (needed only for the added id-alignment check) is loaded through the hash-verified path: file SHA-256 must equal the pinned value (copied from the original `provenance.json`, asserted equal by a test) before `allow_pickle=True` is enabled; a wrong or missing pin never reaches `np.load`. Fix pass (TOCTOU): `load_legacy_object_npz_verified` used to hash the file and then open the path again; it now reads the bytes once, hashes those bytes and unpickles from the same bytes (`np.load(io.BytesIO(data), allow_pickle=True)`), so replacing the file after the check cannot change what is deserialised (test: the file is swapped at the moment `np.load` is called; the old logic returns the swapped content, the new one the verified content).
* New files written by patched 02b cannot contain objects (`<U32`, asserted <= 32 characters) and load with `allow_pickle=False`. Patched 02b was NOT executed (needs the GPU build and the frozen model); its save helper is tested.
* Patched `rule_b_all.py` was imported and its checkpoint code tested but NOT run end to end (it evaluates all 17,596 parents over all tiles).

Other occurrences found by the scan (fixed only where listed above; the rest are notes):

| file | call | note |
|---|---|---|
| `Runs/2026-11-21_week9_maruccia/scripts/run.py` (113, 133), `score_frozen.py` (29), `sweep_cell_d.py` (76), `tests/test_regression.py` (37) | `joblib.load` / `joblib.dump` | frozen run; loads its own hash-snapshotted model files from repository paths; not changed (not an untrusted path) |
| `Runs/2026-11-27_image_probe_v1/scripts/make_provenance.py` (63) | `subprocess.check_output(..., shell=True)` | constant ssh command string, no interpolation; frozen; note only |
| `Runs/2026-11-27_image_probe_v1/scripts/extract_features.py` (48), `tests/test_saved_features.py` (47), `Runs/2026-11-28_image_probe_v2/scripts/extract_features_v2.py` (61, another agent's run) | `torch.load(..., weights_only=True)` | safe form; no action |
| `Reviews/2026-11-25_claude_image_cutout_option_b_evidence/b02_candidate_table.py`, `b06_extracted_cutouts.py`, `Reviews/2026-11-25_claude_image_cutout_pilot_evidence/s02_collect_pilot_interp.py`, `s03_checks_abcd.py`, `Reviews/2026-11-27_claude_image_cutouts_v2_evidence/v02_candidate_table.py` | `pickle.load` / `pickle.dump` of scratch checkpoints | `Reviews/` is out of scope and was not edited; local scratch files written by the same script; note only |

## S2: weights and checkpoints

* Pinned digests: resnet18 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`, convnext_tiny `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`. They equal the digests recorded in `Runs/2026-11-27_image_probe_v1/outputs/weights_hashes.json` (asserted by a test). That they are the official PyTorch digests could not be re-verified here (no network); it rests on the supplied values and the audit's statement.
* A file whose SHA-256 only starts with the 8-character prefix is rejected (test builds a pin that shares only the first 8 hex characters), and the state dict is not deserialised before the full digest matches (test with injected download/load stubs). The sibling-prefix bypass (`<work>-evil`) is rejected by `Path.is_relative_to`; `..` traversal and a symlink out of the work directory are rejected too.
* `tabpfn_v2_safe.make_model` refuses a bad or missing checkpoint before TabPFN is imported or constructed (tests use a stubbed `tabpfn`; the real library is not installed here). Limits: the check is a time-of-check/time-of-use check of the file bytes; `fit_predict` of the frozen module needs torch and was not executed, only shown to resolve `make_model` to the verified function.
* `fetch_weights.py` / `capture_environment.py` `main()` need torch (and, for the first, network); they were not executed. Their pure logic is tested.

## S3: `Runs/2026-11-21_cell_D_neural/`

Added `README.md` (authorship block), `FROZEN.json` (SHA-256 of all 15 pre-existing files taken BEFORE any change, the original and the edited `evaluate.py` separately, and the added files), the guard in `evaluate.py`, `extended_validation_metrics.py` and `metrics_extended_validation.csv`. `metrics.csv`, all prediction/trial/winner files and `train.py` are byte-identical to the pre-change record (a test checks this). Validation, macro F1 / class-1 recall at `p > 0.5`:

| task | rows | linear | neural_42 | neural_17 | neural_103 | random_forest | lightgbm |
|---|---|---|---|---|---|---|---|
| presence | 1815 | 0.5805 / 0.1899 | 0.6386 / 0.3204 | 0.6216 / 0.2723 | 0.6333 / 0.3112 | 0.5945 / 0.2426 | 0.6103 / 0.3066 |
| classification (binary_class) | 437 | 0.6615 / 0.4714 | 0.6595 / 0.4214 | 0.6653 / 0.4286 | 0.6458 / 0.4143 | 0.6498 / 0.3786 | 0.6849 / 0.4500 |

These equal, to 12 digits, the validation entries in `Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json` for LightGBM and random forest (only the `validation` entries were used). Accuracy, log loss, AP, RMSE, MAE and mixed_MAE in the new CSV equal `metrics.csv` (validation rows) within 1.2e-16. Test-partition extended metrics are deliberately not computed pending explicit user authorisation. The neural validation scores are selection-contaminated (early stopping and winner chosen on validation); see that README. `backup/manifest.json` (commit `bc5128d4`) still records the original `evaluate.py` hash, so `backup/verify_snapshot.py` will flag that one path (the manifest was not edited).

## S4

* **Check #19 (`inclusion_rederived`).** `check19_independent.py` recomputes the exterior of each source map (own 8-connected labelling of the invalid pixels, border contact) and the bilinear stencil edge/interior split from the source validity cache and an independent coordinate path (`SkyCoord` to the tile's own WCS). `run_check19_trainval.py` runs it on train and validation clumps only with section support and at least one invalid pixel: 131 clumps, 655 (clump, band) pairs with valid pixels, of which 147 pairs (count from `valid.npy`, train/validation rows only) have at least one invalid pixel, i.e. the only pairs where the edge test can matter (the other pairs agree trivially at 0/0). Agreement counts over all 655 pairs: independent vs header NEDGE 655/655, vs header NINTER 655/655, vs the independent readback's `v03_my_rule_table.csv` `n_edge` 655/655 and `n_interior` 655/655; mask-geometry necessary bounds violated in 0 pairs; independent validity weights disagree with the stored mask in 0 grid pixels; INCL_A/B/C and SAMPLE re-derived from the independent counts equal the header for 131/131 clumps (INCL_B true: 81 header, 81 independent). **No disagreement was found, so no cutout flag changes.** The original check was not wrong in these data; it was circular. `outputs/check19_trainval_agreement.json` (regenerated in the fix pass from the in-run copy of the cache, see "Source-validity cache of the check #19 evidence" below: every count is identical to the first run; the file now also lists the 81 cache files it opened with their SHA-256). Clumps without section support or without any invalid pixel were not part of this table (their inclusion cannot depend on the edge test); the full patched checker below covers all train/validation clumps.
* **Fault injection** (`outputs/check19_fault_injection.json`): for 3 real train/validation clumps that option B excludes only for map-edge pixels, a temporary copy of the cutout header was rewritten self-consistently and wrongly (NEDGE = 0, NINTER = NINVALID, INCL_B = True, SAMPLE = B). The ORIGINAL `check_one` still passes `inclusion_rederived` for all 3 (original_passes_all_lying_copies = True); the PATCHED one fails all (patched_fails_all_lying_copies = True). The real cutouts were only read.
* **Patched `run_checks_v2.py` on all train/validation clumps** (`outputs/run_checks_v2_trainval/`): 14146 train/validation clumps checked; overall_pass = True; every one of the 20 checks passed for all 14146 (inclusion_rederived: 14146/14146); independent-vs-header cards: {'n_clump_bands_independently_derived': 147, 'NEDGE_differs': 0, 'NINTER_differs': 0}. The flag block (which reads every pixel array, test rows included) is skipped in restricted runs; the default all-sections behaviour is unchanged but was not executed. The source-validity cache used came from the earlier session's scratch directory (read only); it is now copied into `outputs/check19_cache/` (below).
* **Limitation of the independence.** The edge definition itself (policy v1.1 A.2) is the same definition the builder implements; what is independent is the code, the coordinate path and the exterior labelling, not the specification. The tile validity cache is the builder's cache (`valid_<tile>.npz`, `(coverage > 0) & isfinite(image)`); it was not re-derived from the raw coverage files.
* **`catalogue_assembly.py`.** Expected affected-clump numbers are now constants: every sample A, B, C has train 2 / validation 5 / test 5 (all three buffers), taken from the saved `outputs/catalogue_inputs/{A,B,C}/assembly_summary.json` field `v3_1_affected_clumps_in_partition` (the test number from that count field, not from test rows), against the November partitions 2 / 6 / 5. The single validation clump missing from the image-dataset samples is 5044, which fails the section support in every sample (`cutout_manifest.csv`: `excluded_section_support`; `master_split_v2.csv`: `support_not_within_assigned_section`). For train/validation the exact ids are asserted too. Tests: a dropped clump, a swapped id and an extra clump all raise `UnexpectedAffectedClumps` before `revise_partition`; the original dynamic overwrite is shown to accept the same drop. The original `build_catalogue_inputs.py` calls `assemble_sets` without `expected`; it must pass `expected=EXPECTED[sample]` (or `"november_v2"` for the v2 reproduction) to use the patched module. Not re-run on the full assembly.
* **`08_provenance.py` patched, run offline** (`outputs/08_provenance/provenance_patched.json`): completes with `pt10` and the brightness export recorded as `not_checked`. All input and code hashes equal the original `provenance.json`; the only differing output entry is `README.md` of the catalogue re-run, whose bytes changed after the original provenance was written (AUTHORSHIP.md records a README revision on 28 November). The original run's `provenance.json` therefore no longer matches that README.
* **`capture_environment.py`:** tested with an interpreter path containing spaces and `&`; not executed on pt10.

### Source-validity cache of the check #19 evidence (fix pass, D2)

* **What it is.** One `valid_<tile>.npz` per source map (`np.packbits` of `(coverage > 0) & isfinite(image)`, plus shape, meta and signature), written by the builder's `cutout_lib.load_valid_mask`. `run_check19_trainval.py` opens 81 of them (the tiles that hold the 131 clumps with an invalid pixel); `run_checks_v2.py` (all 14,146 train/validation cutouts) and `fault_injection_check19.py` read through `TileStore`, i.e. whichever of the 130 files their tiles need (the exact subset was not logged).
* **Where it was.** The evidence was produced from the builder's cache of the 2026-11-27 session `06e09333-8e5a-477a-97e5-57579d667411`, directory `scratchpad/full/cache` under `/private/tmp/claude-502/-Users-vold-Documents-Learning-Learning-Center-Out-of-School-Academic-Research---Brainstormed-Topics-Astro-x-AI/` (130 `valid_*.npz` files, 116,029,637 bytes, all last modified 2026-11-27; plus 130 `ext8_*.npz` option-B exterior caches, 115,671,817 bytes, that no code of this run reads). Evidence for that path: the `--cache-dir` arguments in the command lines of the earlier subagent that wrote this run (parent-session subagent transcript; no file of this run recorded it) and a re-run of `run_check19_trainval.py` from that directory, whose output equals the saved agreement report in every field except `elapsed_seconds`. A later task description named `scratchpad/indep_v2/cache` under a different project directory name; that directory holds 390 `.npy` files of the independent readback (`<tile>_valid.npy`, `_ext4.npy`, `_ext8.npy`), a different format that `run_check19_trainval.py` cannot read, so it was not the evidence source and was not used.
* **What was done.** The 130 `valid_*.npz` files (< 200 MB) were copied byte for byte into `outputs/check19_cache/` (every copy re-hashed against its source) with `outputs/check19_cache/CACHE_MANIFEST.json` (SHA-256, size, and whether `run_check19_trainval` opens it, for every file; the `ext8_*` files are counted, not copied or hashed). `provenance.json` carries the same SHA-256 and size of every cache file (section `check19_source_validity_cache`) and `MANIFEST.sha256` lists every copy. `outputs/check19_cache/` is the default `--cache-dir` of `run_check19_trainval.py`, `fault_injection_check19.py` and `run_checks_v2.py` (it used to be required; `run_checks_v2.py` would still write a missing cache file there, as the original `TileStore` does). `run_check19_trainval.py` reads each cache file once, checks its SHA-256 and size against the manifest on those bytes and parses them from memory (`check19_cache.read_verified_bytes`); a changed, truncated, missing or unlisted file aborts before any output is written (`--no-verify-cache` exists for a directory without a manifest). The new helper is `patched/image_cutouts_v2/check19_cache.py` (`build`, `verify`).
* **Rerun after /tmp cleanup.** `python3 -B patched/image_cutouts_v2/run_check19_trainval.py --out-json <new file>` from the run directory (about 5 s) reproduces `outputs/check19_trainval_agreement.json`. `run_checks_v2.py` (12 minutes, 3 workers) needs `--results-dir` and `--sections train validation`. If the copy were ever lost, the cache can be regenerated by the builder (`cutout_lib.precompute_valid_masks`, which needs the raw tile maps).

## Tests

`outputs/tests.log`: **93 passed, no skips, no failures** (`pytest -v -rs`, Mac, about 10 s; 71 in the first version). Coverage of the requested cases: `allow_pickle=False` npz round trip with `<U32` ids and rejection of object arrays (`test_safe_npz.py`); full 256-bit check rejecting a prefix-only match and the sibling-prefix `is_relative_to` case (`test_weight_pinning.py`); `make_model` wrapper refusing a bad checkpoint (`test_tabpfn_wrapper.py`); cell_D_neural guard refusing every single existing output, a dangling symlink, an existing or identical new directory, and a hermetic CLI run (`test_cell_d_guard.py`); the explicit delta assertion failing on an unexpected drop (`test_catalogue_assembly_deltas.py`); check #19 geometry, policy flags and the lying-cards case (`test_check19.py`); no `shell=True`, no hard-coded scratch path, ssh fallback (`test_capture_and_provenance.py`); pickle-free rule_b checkpoints (`test_rule_b_cache.py`). Three tests read saved train/validation artefacts of the earlier runs (legacy repeats, validation CSVs, check #19 report) and will need those files to exist. Added in the fix pass of 2026-11-28 (22 tests): two time-of-check/time-of-use tests for the legacy loader (file swapped at the moment of the load; read once, `np.load` receives the in-memory bytes) and a static guard (`test_safe_npz.py`); the strict accuracy rule of the patched 04 and its exact reproduction of the saved json (`test_reproduction_check_accuracy.py`, 7); the check #19 cache (`test_check19_cache.py`, 13: manifest against the 130 files and < 200 MB, `provenance.json` and `MANIFEST.sha256` carry every digest, default `--cache-dir` of all three scripts, end-to-end `run_check19_trainval` from the default cache, refusal of a one-byte-changed cache file, `build` / `verify` / `read_verified_bytes` on synthetic caches, the manifest generator, the README appendix against the manifest).

## Test-set discipline

Test partition data were not opened or scored. Read: `{task}_validation.csv` of cell_D_neural (the three `*_test.csv` were hashed only, as part of the pre-change record); validation entries of the week-9 `metrics.json`; train/validation rows of `arrays/valid.npy` (fancy-indexed) and train/validation cutout FITS files; tile validity caches and tile headers; the rule table's train/validation lines (test lines skipped by `skiprows`; its `clump_id` column was read in full); `cutout_manifest.csv` and `arrays/index.csv` as metadata (section, flags, counts). The saved `assembly_summary.json` files were parsed as JSON in full (they contain the test partition's affected-id list) but only their counts and the train/validation entries were used; separately, a field `affected_parent_ids` (13 clump ids, partition membership only, no labels or features) of the v2 assembly summary was printed during the investigation. The test-partition ids are not written into any file of this run (the test fixture uses synthetic ids).

## Not done / unverified

* `outputs/04_reproduction_check/reproduction_check.json` was written by the first revision of the patched 04 (`>=` accuracy) and was NOT regenerated in the fix pass: the script reads the frozen run's `cell_D_frozen_test_v1/` folder (validation copies and the validation entries of `metrics.json`), which the fix pass was not allowed to open. The accuracy entries are identical under the strict rule (shown from validation-only files by `test_reproduction_check_accuracy.py`).

* Phase 1 item 5 (M6) is not part of this run.
* Not executed: patched 02b, patched `rule_b_all.py` end to end, `fetch_weights.py` and `capture_environment.py` `main()`, `fit_predict` of the TabPFN module, the full all-sections `run_checks_v2.py`, `ssh` to pt10 (`--check-pt10` path only unit-tested with a stub runner).
* The pinned weight digests were not compared with the official source (no network).
* Authorship of the original cell_D_neural run is unknown and was not inferred. `Reviews/AUTHORSHIP.md` was not edited (the supervisor will).

## Files

`provenance.json` lists the SHA-256 of every file created by this run (including the 130 copied cache files and the files created or changed under `Runs/2026-11-21_cell_D_neural/`), the original-script hashes above, a separate section with the SHA-256 and size of every cache file, and the environment; `MANIFEST.sha256` is the same list in `sha256sum` form. Neither lists itself. Both are written, and re-verified against the disk with `--verify`, by `tools/make_manifest.py`.

## Revision history

- **2026-11-28, initial version** (Claude Sonnet subagent): S1 to S4, 71 tests.
- **2026-11-28, fix pass** (a second Claude Sonnet subagent of the same parent session, spawned by the supervising assistant; it changed only files of this run):
  1. **Strict accuracy (D3).** `patched/catalogue_rerun_shared_v1/04_reproduction_check.py`: the repeats' accuracy (`accuracy_min`, `accuracy_max`, `frozen_21_nov_accuracy`) uses `p > 0.5` (new local `accuracy`) instead of `probe_lib.accuracy`'s `p >= 0.5`; reproduction of the original json is unaffected (no exact 0.5 in any scored LightGBM vector), so no parity switch; the saved output was not regenerated (see "Not done").
  2. **TOCTOU (D6).** `patched/catalogue_rerun_shared_v1/safe_npz.py`: `load_legacy_object_npz_verified` reads the bytes once, hashes them and unpickles from `io.BytesIO` of the same bytes. (The `startswith(str(...))` containment part of D6 is in the tabular run; here `weight_pinning` already used `Path.is_relative_to`.)
  3. **Cache (D2).** `outputs/check19_cache/` (130 files, 116,029,637 bytes) with `CACHE_MANIFEST.json`; default `--cache-dir` of the three scripts; verified read in `run_check19_trainval.py`; new `patched/image_cutouts_v2/check19_cache.py`; `outputs/check19_trainval_agreement.json` and `check19_trainval_run.log` regenerated from the in-run copy (first run's agreement JSON, SHA-256 `4bdc609e10899270561ab3eb9baae927cc33e2bac450d2d92421bfb760e45c16`; its numbers are unchanged, the new file adds the cache section); the path named in the fix-pass task (`indep_v2/cache`) was not the evidence source, see above.
  4. **Provenance.** `tools/make_manifest.py` (new) rewrote `provenance.json` and `MANIFEST.sha256` (170 run files + 5 outside files + 130 cache digests); every hash was re-verified against the disk (`--verify` and `shasum -c`).
  5. Tests: 71 -> 93, no skips (`outputs/tests.log` overwritten).

## Appendix: the 130 check #19 cache files (name, bytes, SHA-256, whether `run_check19_trainval.py` opens it)

Total 116,029,637 bytes; 81 opened by `run_check19_trainval.py`. Digest of the list: SHA-256 of the text made of one line `<name> <bytes> <sha256>` per file, sorted by name, each line ending in a newline, is `11bff6402dcc2ba95d5ebad361bcd8b8d3a3cf9ffb4dff003864a90ccc7c30e9` (`tests/test_check19_cache.py` recomputes it). The same data, machine-readable: `outputs/check19_cache/CACHE_MANIFEST.json` and the section `check19_source_validity_cache` of `provenance.json`.

```text
valid_HiGAL_l030_250um_image.npz  570049  de2dc98d9f5cb12d1fa3edafb9a4dd2251f736112d206a37e1c0f1080488eac8  opened
valid_HiGAL_l030_350um_image.npz  208782  3dac83a027703e29ef01ebc91abf40fc4dad4a7ea9d5704ff3b17fb15d9df4ee  opened
valid_HiGAL_l030_500um_image.npz  108613  1241917cbd35bd3f9f203e86df9551c6f5bdbaf10970dda132803cc6b0cb4694  opened
valid_HiGAL_l08.800_160um_image.npz  1925518  69faa19067cd4abffceb0afbd877dca4bf3fc23133ffca3c83b6da20ff2f1311  -
valid_HiGAL_l08.800_250um_image.npz  580018  aceef2d762e29fe86045e62228474cdafde2e46acabc0f846214d8eb96c4b03c  opened
valid_HiGAL_l08.800_350um_image.npz  212204  109d495732b31e457790cf91cdd14b9d33defb951777cf25b1f2f171e59b8879  -
valid_HiGAL_l08.800_500um_image.npz  110370  c7bea138d4bce053b0e9995bd2fe510dd1cb80d7b8d0ec691c627d7d98f60ee2  -
valid_HiGAL_l08.800_70um_image.npz  1926039  2613ade5b180858d971f7596048c6bc81d2701482c95210528c803c9e3eac90d  -
valid_HiGAL_l11.000_160um_image.npz  1923562  61919700fa44cccbcbccb03b034ceafa3ab0829b2929e40df949dca352f71ba6  opened
valid_HiGAL_l11.000_250um_image.npz  580018  f940e74274efd56898c2a6c80b6dbef38dc04ebadbbec3f7f449536f94c10c24  opened
valid_HiGAL_l11.000_350um_image.npz  212366  829efd4309bf1101fd3be2e1b5f882264ac51fabedf8f632c6ba490ba25a42ff  opened
valid_HiGAL_l11.000_500um_image.npz  110485  e6dcc5bca0ede3e430bf39d1a5a4e5b825f626ff25b30856812fef38feefad51  opened
valid_HiGAL_l11.000_70um_image.npz  1922611  d209c6a49ae8d9283927866eb95d953c95cee7167b64f6ac9d7a6badd56f7c8c  opened
valid_HiGAL_l13.200_160um_image.npz  1919642  1de20bbbc2ed2b8e408b4cd519d3b6694e5c431b1828e38a96182844a4f5ebae  opened
valid_HiGAL_l13.200_250um_image.npz  579216  ad977833937d34052547f8dd9eea83e7d95f3310c715ec54410ed07de8e6627e  opened
valid_HiGAL_l13.200_350um_image.npz  212206  cea60dcca2c2d381fd9f55de743174d695fb5b528bfcbc081eb4187be791590a  opened
valid_HiGAL_l13.200_500um_image.npz  110370  b47175fc93e3252f1c5da36e679fb20b43c801c0bb6658c659d76e8ca57fee1c  opened
valid_HiGAL_l13.200_70um_image.npz  1919183  93ebf77b51bd1ccadfd02a66872521c98c66986803bc26ceea21f5e4ba155285  opened
valid_HiGAL_l15.400_160um_image.npz  1917202  f1ac406f366efc2a3af1d671772b477145d0b80243c7e1cd9411c6f46083856a  opened
valid_HiGAL_l15.400_250um_image.npz  578915  fa3f1edf894c67d9e2fc147e170cca5a810f8e363e4bf3ca287ad2fa59e0e40b  opened
valid_HiGAL_l15.400_350um_image.npz  211710  b17565b6105f8995c56c0063264c675beb6bff81cf46d755f8aeac8da9df5133  opened
valid_HiGAL_l15.400_500um_image.npz  110134  585a586f7ad0eb64e89fc59f2c017f32fe0cec18f8d730cb0abbd02bf1dde894  opened
valid_HiGAL_l15.400_70um_image.npz  1917234  43b1055bd34ea7dda4960171299ee5614f023c7913729b2e800707cdfed46930  opened
valid_HiGAL_l17.600_160um_image.npz  1913779  ff5a41aeedb4d0e05c5c7b2a6653d9ea3f02cb8f03ff9ac5d177d65b5b01b2d5  opened
valid_HiGAL_l17.600_250um_image.npz  580805  8f06dab8e8a46efe8677155c531987be3a510d673fa0a8ededfaeef6acb87cfe  opened
valid_HiGAL_l17.600_350um_image.npz  212843  8f012bbc28c138ad6db2d53f2672543895993a184c5383bc27ec616eb2609db4  opened
valid_HiGAL_l17.600_500um_image.npz  110713  2da29ab68fb4bf31161cf70634dc02393d36fc8e10a08db0caca9c4cdbca08b0  opened
valid_HiGAL_l17.600_70um_image.npz  1914791  123c5f2710058209758a6fcb75888e9972d5fb59e629397741a908f755c6b98b  opened
valid_HiGAL_l19.800_160um_image.npz  1910827  95210594097283e3e650a4b53f863e47c5cfa763564a80dc7eece04bc83bf8d1  opened
valid_HiGAL_l19.800_250um_image.npz  577863  e82bb747a26c70a0539affbecc73a04d325d1354a9bdefa43bd593119c7d66ac  opened
valid_HiGAL_l19.800_350um_image.npz  211557  1ad00291414256e70ce55164573b8466cd45f3133483eb4dca4ca43797c114ed  opened
valid_HiGAL_l19.800_500um_image.npz  110022  4b3a991a23f8eb797c014083add5791b752d50c4d86c583dcd89cedc8cc65435  opened
valid_HiGAL_l19.800_70um_image.npz  1911836  27ac69fc1c5857bad7dca62bae5862dfe2d1196d3ab58776a2339b295e8918c7  opened
valid_HiGAL_l22.000_160um_image.npz  1909355  06806992e360f65a5bef79ee9ccbb23ebb1a434b503268ed2f957f48256138fa  opened
valid_HiGAL_l22.000_250um_image.npz  579982  0b70cf6aa8fa9a7c3d318cf81d598bf9ef7c839b35162677e1bf7464c228adfe  opened
valid_HiGAL_l22.000_350um_image.npz  212191  17a2b0efb05f474415369969a04fbba59eff6c4579849a592c6bd76ee77baa22  opened
valid_HiGAL_l22.000_500um_image.npz  110478  841769c792587f81f19977e8588ab5d979a4e29356001e923415f59242abef07  opened
valid_HiGAL_l22.000_70um_image.npz  1910369  35e3e0cd533ee82d153aae6f85cf97ddb95fffbbeec75ef5f984fe50c1fdc2ae  opened
valid_HiGAL_l24.200_160um_image.npz  1906405  e6fc9903fa0d1118cb00669c611e189c056e7061e7d0f3a277657b4b00ebe8ab  opened
valid_HiGAL_l24.200_250um_image.npz  578633  ef513872ab3a496d0f96bb3ddfc1a585b3cffab56c22d7333203d4237e224a94  opened
valid_HiGAL_l24.200_350um_image.npz  212025  926561fe14c6cde2ca13257a1c9f07b4ec1b68f458bc488e5155c23224d3a1ac  opened
valid_HiGAL_l24.200_500um_image.npz  110361  01c3e561c23dc5caf61a9e0486373ad9db31ee29baa80189a6a8a8d7689a0197  opened
valid_HiGAL_l24.200_70um_image.npz  1906444  59e885ce6783edefd925eda3d1d5a63d70266739370a8104a0828678127ff695  opened
valid_HiGAL_l26.400_160um_image.npz  1901519  12c123e42901fa3df2562e352f405a88a70fa72915d784e56d387b2ce890629e  opened
valid_HiGAL_l26.400_250um_image.npz  575974  55c3c10f7dcffd1ca85cd21202c00f5b9df40f4b1a14e45cd846cc046f148eba  opened
valid_HiGAL_l26.400_350um_image.npz  210904  efbc2ab9cd8e948a68b4356bccb56c6057151dae193abb4b3849b06920fa5950  opened
valid_HiGAL_l26.400_500um_image.npz  109788  90e00ab8c0fc9a35ba8a054c19dbcc0ecb7a845f827a2b041612596205bbd324  opened
valid_HiGAL_l26.400_70um_image.npz  1902525  a858f26855b10ae2290df4798f7f36d14be402324c01012445b1a1ae50c72c87  opened
valid_HiGAL_l28.600_160um_image.npz  1899558  85562a46bfedbcb9fd62bc3c61480baa5b9860c352eef882b693db62f091aa05  opened
valid_HiGAL_l28.600_250um_image.npz  575434  58df1ab710b0b68afadfce134d8d9a2b5c6c0a066237c3fb6ad65b7a5b5e4877  opened
valid_HiGAL_l28.600_350um_image.npz  210583  05aa07ff5e9bfc61dda032d7578154b229ecae303862434e674fcc3b76b764cc  opened
valid_HiGAL_l28.600_500um_image.npz  109674  fbeff7dda9780a274a9ce13915451d452734c2bf420bafd8c5e4a9d77f9e487f  opened
valid_HiGAL_l28.600_70um_image.npz  1900073  5de89cda4cff4136ecf3ecc7e544ed6cd108ad70eaf9586fe38cd2e8a9b5c30c  opened
valid_HiGAL_l30.000_160um_image.npz  1883468  c515676f258b35535eb2c7ddb07e872aa4b69e1b0e2c501154037d963a1d6dfb  opened
valid_HiGAL_l30.000_70um_image.npz  1883020  c79902a371e8b676a79f6275623f14dc3cde01e1b43aa869ac5fd918eff8a62c  opened
valid_HiGAL_l31.563_160um_image.npz  996966  6d949e9e04ebefcfc6700445d055fa52af40effec148dcaf8bfc0b9e1388d547  opened
valid_HiGAL_l31.563_250um_image.npz  311374  6e9631c7198acc8b8f2a1f0ace85fb6343f867c4006decb25374f3e16740add8  opened
valid_HiGAL_l31.563_350um_image.npz  115418  69c9ebc18df7b658d0efcbde564dbcafdf5c148d2cbd380a8bf9102851da9ff3  opened
valid_HiGAL_l31.563_500um_image.npz  61158  68dc57bc9c2c8eb7bf7d71229cc2a54a86831af17232f345a3add986b23f92de  opened
valid_HiGAL_l31.563_70um_image.npz  997272  ad0ee332f138d9ec0a063b6ad19b891d92903396ed2809ca6554b03b86c60970  opened
valid_HiGAL_l33.000_160um_image.npz  1894180  20530d51b9c44747dd2dcd751d553e815ca9d3a03dfa6bac383f2816a3bd9002  opened
valid_HiGAL_l33.000_250um_image.npz  575404  0096a06f197ff113067fc18326f0ea5b59d3826f4a69bf73a8c46eff1a91eea3  opened
valid_HiGAL_l33.000_350um_image.npz  210892  c9bc59f551a7b23eb4968daa07dbf331e7467ae232e0f18e26dbf8b2e8d48fd9  opened
valid_HiGAL_l33.000_500um_image.npz  109782  ac706bdf5713b45ad40294f689cca1270d33f160670de99a06544fe1139f1931  opened
valid_HiGAL_l33.000_70um_image.npz  1895185  11d97ab9d3cad1c97a8213b2bb17d14d08b13d98798b2e03638a22bca88851c4  opened
valid_HiGAL_l35.200_160um_image.npz  1849589  32ecf5f56f78c902ad4da0f241911ef7af6e6400ecf321dbd143246f5d719261  opened
valid_HiGAL_l35.200_250um_image.npz  563135  13cf324bd465ebb75fb5a506745379f06583bfc00bdcb56fb7386153ef9836f7  opened
valid_HiGAL_l35.200_350um_image.npz  206559  b77c7cf3cbd428a1d258b877c23236c10dc6e5482ef1dffe0a1ff52a22812e27  opened
valid_HiGAL_l35.200_500um_image.npz  107603  850848f34e50ff65ffd57365f66b1edde6dba0dc8997b33dec3b787811a49485  opened
valid_HiGAL_l35.200_70um_image.npz  1850593  fbb8671889b18bdd3b5ba1e9c385fb891a73eca6d7862a64033be0d1f407a199  opened
valid_HiGAL_l37.400_160um_image.npz  1870360  b7aa021cdab5f0c6af89d92fc57245e68c27f78ef50629862788366794e15a2a  opened
valid_HiGAL_l37.400_250um_image.npz  569520  1ca4e78fff36e4186865c2d67ce9dea709ce1730e97f69cd69085a97acd04c0f  opened
valid_HiGAL_l37.400_350um_image.npz  208797  55aad8b71eb57c871f4fb2b9478639d8a43d83e104a50f5d5eb9e859f23c6613  opened
valid_HiGAL_l37.400_500um_image.npz  108518  24834d6fd3b9c87bd8b8dfc4622fc2b5740ca5932df9c02994551925921af310  opened
valid_HiGAL_l37.400_70um_image.npz  1871857  1da9d6576b9876f3327e471c4a2e1095640a2d1abe7e0ba047f3568c0edffd13  opened
valid_HiGAL_l39.600_160um_image.npz  1866976  9bea3e5b3c5351bb31f29dd654ca3040c280ddf710548af4539db5ced957ed1e  opened
valid_HiGAL_l39.600_250um_image.npz  567111  fa8539689681df85e6f34b17172e3eb80e8513a1d912fccf31c56da873289eaa  opened
valid_HiGAL_l39.600_350um_image.npz  207990  c713e2813bb04ed74db449e1e30278c04da90f59777f462e88fc304997663c84  opened
valid_HiGAL_l39.600_500um_image.npz  108174  2b14ad4e35f999376057afe78006cd0d37700df7964ad279335241a5ae1249ae  opened
valid_HiGAL_l39.600_70um_image.npz  1867485  384f97a90826380813b6a7240eca140b9014e0faf367ac03da16d3f4a95d9989  opened
valid_HiGAL_l41.800_160um_image.npz  1864548  9d19c691c7baa0099f387ed9948c58e411568832b316be76895a006987ff6231  -
valid_HiGAL_l41.800_250um_image.npz  566311  46c0d9e898d4a47e261765a52d73c0093761db1058c615af1f32c4ad52feb8dd  -
valid_HiGAL_l41.800_350um_image.npz  207514  54c00d6cc75198569b884f3569c3a66ba1c072f609741bb22071560f373c839c  -
valid_HiGAL_l41.800_500um_image.npz  108058  0ee7393a3cb7aa01fa4fdd2682138ec88ac692f5d4a77dcac9d42d39abcb45e2  -
valid_HiGAL_l41.800_70um_image.npz  1865067  26a10704b344509da1a8e7854d43744a3d3ef546bacd2cf5ff6ebf7528ffbc24  -
valid_HiGAL_l44.000_160um_image.npz  1858743  91f46cc6fa0d6c02e4a8e8d12bc02488827146121daac7f08aa36ab8ac4a3c10  opened
valid_HiGAL_l44.000_250um_image.npz  565789  93738e8dd29cb73df51618ac3df997a4275451919e362e0f0e77e8dbb1d8be69  opened
valid_HiGAL_l44.000_350um_image.npz  207358  93a71d7a0594655a33ef6f721c801f775dbe47428ab358073843e5111f0383bd  opened
valid_HiGAL_l44.000_500um_image.npz  107946  fb611f777d5a08330cd815921ee19d3312cafc90c66fedccb6422ee7b79dd0a8  opened
valid_HiGAL_l44.000_70um_image.npz  1860713  65c867e1e43ad833a80865b21a855bcc34cd594b23050c38c723540ff74cf11c  opened
valid_HiGAL_l46.200_160um_image.npz  1857792  8f9dcdc69334c1caac834492875b673efb114477f1585e77f17111096b0bb151  -
valid_HiGAL_l46.200_250um_image.npz  564722  7882b8b126eb39da6b41a13e1cd7cbb5ab796f0ad31cca2b56eddbebb0bb5f4d  -
valid_HiGAL_l46.200_350um_image.npz  206877  58cc903d11d4ce6125e66d52edf03324c572f902483fa45585cca810a96ef2a8  -
valid_HiGAL_l46.200_500um_image.npz  107831  bfbec0d128ce7aee7b1fc1c18256c9099d1553b8a633be96a1408435c7a197ef  -
valid_HiGAL_l46.200_70um_image.npz  1857824  be221d1ab060be7f3260d6fdca85e1804a8434996d6bd293dfe0e2d6cca7e7e9  -
valid_HiGAL_l48.400_160um_image.npz  1769591  3dc19f9ccd1936f0469b0c5ca4639c856488bf31fc9879525851972dbfdd91ad  -
valid_HiGAL_l48.400_250um_image.npz  538776  0962a504661a06df9da8c330575d71db4144f91937a0541ab43ee25beaa3b279  -
valid_HiGAL_l48.400_350um_image.npz  197889  6d800fd39c77740a985759a8a698676d166616f471942a3553f71a850ab8ae57  -
valid_HiGAL_l48.400_500um_image.npz  103096  98cee26bf0824a7b4bb7fed6ddb26feb4d612182181842ca812bf88c2d3feb1d  -
valid_HiGAL_l48.400_70um_image.npz  1769638  a476c58afa697a838d9d225584e3bce14bb5b6aa0d703b458895e29e2e92921c  -
valid_HiGAL_l50.600_160um_image.npz  1777146  41aa71de0e9ed70a20acb358670a7556cb14db8800b7154cbe92f5be351e1953  -
valid_HiGAL_l50.600_250um_image.npz  540855  db99c3235db6b32bbab7e031b912aede6312f212441971c7da8a6186e3a6557b  -
valid_HiGAL_l50.600_350um_image.npz  198512  c3d80a267a7a5166a30ac6d73578bdd107ba137461deaf7667751ac4d31d265b  -
valid_HiGAL_l50.600_500um_image.npz  103545  46367c3d1b380d8e76a412fc9b8b83dd1b88d225c8262b2bbc9e2790bfa8e9ea  -
valid_HiGAL_l50.600_70um_image.npz  1777178  ecdfa169916b0c4abb3ab977f5ca86f300cbcf80ad779e6966ab7f6dfcfe23f8  -
valid_HiGAL_l52.800_160um_image.npz  1874725  eaef74baaf15d037ed0e435aa2359fc435d2c73e8434ac79629cbcd448a16891  -
valid_HiGAL_l52.800_250um_image.npz  570314  e2368b462c9c93ec57d2ea5519edbe358d3bb1d79464fabf7d9896ae5b27fde4  -
valid_HiGAL_l52.800_350um_image.npz  208959  b464edc86ae997c3f498069822128c5ad2711fdb0b1b659d74a2e4dd674ce7b5  -
valid_HiGAL_l52.800_500um_image.npz  108862  7a993fc63199aa93fcac8a4550ec67c3b31e86b3ee08188dd1cee362b88332f7  -
valid_HiGAL_l52.800_70um_image.npz  1875724  41e3bb1cdcaa600c9c29d016f3308635f5d60499cfdcb11ec2b808efb4ccc560  -
valid_HiGAL_l55.000_160um_image.npz  1777609  b946ceb28eafc283ae10a3a72dd83dced2c18550de46863166694523eb8b5125  -
valid_HiGAL_l55.000_250um_image.npz  541892  945ccd54d26799987056dc4ae4de4a33910b7a47ca12ab9940205c4d4682fde0  -
valid_HiGAL_l55.000_350um_image.npz  198982  e82ac6b4d7c8be7cc7ea2119d159510c0089e7bfed1159b7fc4deabd999a9904  -
valid_HiGAL_l55.000_500um_image.npz  103659  5081d1d2224e41d59dc601ddf51640ec820f8e20fc70c203447d61a21cb31f0b  -
valid_HiGAL_l55.000_70um_image.npz  1779062  c55bc03966d78a751b6b2254f79fae1cbbd5299ec844864db99fdb99e3b11f6a  -
valid_HiGAL_l57.200_160um_image.npz  1776190  bdd042da35496e2f6438efcd5723155354af2b7c0a646f6e325d39bcfa5576fc  -
valid_HiGAL_l57.200_250um_image.npz  541628  876ea5bd083787dd7da2d88c1c58920c45fef170dd0a8bf32143eb647a36c3f3  -
valid_HiGAL_l57.200_350um_image.npz  198671  bf48892ea6e55ed936631f18eba298319d2e3e40da83a6e2ca4dd716caecb4c5  -
valid_HiGAL_l57.200_500um_image.npz  103545  b7186a7a5960a60572a75793771374eb34f2e2170d6a07d655c96932f9de8763  -
valid_HiGAL_l57.200_70um_image.npz  1777163  0dba8fa954ab32f92318da0c55bb81f1afe9dd27442bee0b03711dfd61c3e56a  -
valid_HiGAL_l59.000_160um_image.npz  1880561  de9512505f7d0947e26ab2e7b6493ac7fe6739a3d1a32ac367ab0b0c088771d6  -
valid_HiGAL_l59.000_250um_image.npz  569003  c3ff2f42bd6a916ead37b3598d41266803125c7c5ecebe1a2ad96f0a8ef07a74  -
valid_HiGAL_l59.000_350um_image.npz  208486  d6e4cabe078896afd366a6580ac3ee08112f7a071fcdec9e132fa3fc8ec35d43  -
valid_HiGAL_l59.000_500um_image.npz  108634  53b9f15ce6c5c2d57a0a4b51df8cbf5c21e34f294cd7a2cb0f2a918f106216b5  -
valid_HiGAL_l59.000_70um_image.npz  1880593  02b930e9195639ea2ed13a39316af5afbce695a068d0183eac3ab6fdbf328db6  -
valid_HiGAL_l60.250_160um_image.npz  983227  1017fb7a2416f5e2bf6aa34760ac73ee7cf3b165ae47247a21979e216eae5a81  -
valid_HiGAL_l60.250_250um_image.npz  307838  a0118000e4f1d29cd2fac32eaed8e895057e0911918bccff7c0914fb866e3145  -
valid_HiGAL_l60.250_350um_image.npz  114404  2dce90c57fd9a40fefceefcb282cd5b4c414c103186dba7f670665cc39794529  -
valid_HiGAL_l60.250_500um_image.npz  60580  61f77d73baa66a1eddab226180302a5c8a5b4ff56576bdba8fd0b10b930628e1  -
valid_HiGAL_l60.250_70um_image.npz  983863  217f0a86b21bc4671424c087bac0fd5c5b067df00ab6c6cc39d6f6ec9ca1294d  -
```
