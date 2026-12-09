# Models: trained and frozen model weights, by round

Author: Claude Code primary assistant (claude-opus-5-5, effort not verified), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9; drafted by a Claude Sonnet subagent (requested at xhigh effort). Date 2026-11-29.
Revision: 2026-11-29 (later), Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: the round-2 models and the round-3 catalogue models were saved and registered; layout, registry counts, storage table, loading notes and known gaps updated.
Revision: 2026-11-30, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: refreshed after round 2 save-run, round 3 training and follow-ups (layout, registry counts of 939 rows, storage table, loading notes, test-eligibility statement, known gaps incl. issue 3).

Why there are three rounds, and what can and cannot be claimed about leakage and post hoc analysis, is in [`ROUNDS.md`](ROUNDS.md). Everything below is a statement of what is stored where and how to check it.

## Purpose

One place to find every trained model of the project, with a hash for each, so that a later run can say exactly which weights it used. The experiment record stays in `Runs/`: scripts there hard-code their paths and several are hash-tracked and frozen, so nothing in `Runs/` was moved or edited. `Models/` holds either the original frozen snapshot (moved here), byte-identical copies of weight files that live in `Runs/`, or the weights that a save-run or training run wrote here directly (rounds 2 and 3), and `registry.csv` lists everything, including models that exist only as an external file.

## Layout

```
Models/
  README.md                this file
  ROUNDS.md                why three rounds; leakage and post-hoc account; test protocol
  registry.csv             one row per model entry (939 rows); rebuilt by tools/build_registry.py
  tools/build_registry.py  regenerates registry.csv, SHA-256 and byte-identity checks (--check = verify only)
  round1_original_cellD_2026-11-21/
    frozen_snapshot/       the week-9 pre-test snapshot, MOVED here from "Model Backups/2026-11-21_week9_pretest_v1"
    catalogue_neural/      copies of Runs/2026-11-21_cell_D_neural/{presence,classification,regression}_winner.npz
    handwritten_nn/        copies of Runs/2026-11-21_handwritten_nn/weights/*.json
  round2_shared_clumps_2026-11-27/
    FROZEN.json            freeze record of the round-2 save-run (SHA-256 and size of every file below)
    catalogue/             18 refit models (.joblib, .lgbm.txt, .json) + README.md
    image_probe_v1/        90 refit probe models (.npz + .json): v1_selected/ (48), catrerun_refit_shared/ (18),
                           catrerun_combos/ (24) + README.md
  round3_post_antigravity/
    catalogue/             README.md; 2026-11-28_tabular_fair_comparison_v1__label_v3_2/ (188 models, 455 files with manifest.csv,
                           1015.7 MB, labels v3.2; frozen by Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json)
    image_probe_v2/        README.md; 2026-11-28_image_probe_v2__label_v3_2/ (540 saved probe heads, 1,082 files with
                           manifest.csv and saving.json, 347.3 MB; frozen by Runs/2026-11-28_image_probe_v2/FROZEN_round3.json)
    image_probe_v2_shared_train/   README.md; 2026-11-29_round3_shared_train_followup_v1__label_v3_2/ (60 heads of the
                           primary probes refitted on the shared-train cohort, 123 files, about 19 MB; run
                           Runs/2026-11-29_round3_shared_train_followup_v1)
```

`Model Backups/2026-11-21_week9_pretest_v1` is now a relative symlink to `Models/round1_original_cellD_2026-11-21/frozen_snapshot`, kept because several files still use the old path (see `Model Backups/README.md`). The snapshot's contents are byte-unchanged and its `SHA256.json` still verifies all 115 entries.

The four external checkpoints (TabPFN v2 classifier and regressor; ResNet-18 and ConvNeXt-Tiny ImageNet backbones) are not stored in this repository (storage `external`); the registry records their SHA-256 and where those hashes come from. The extracted CNN features and the export arrays the image heads were fitted on are not stored either: they live on pt10 (see the READMEs of the image-probe directories).

## Registry

`registry.csv` columns: `round`, `model_id`, `family`, `task`, `cohort`, `models_path` (blank if not stored here), `source_path`, `sha256`, `bytes`, `storage`, `status`, `notes`. Task names are normalised to `presence`, `binary_class`, `mean_class` (the week-9 files call the last two `classification` and `regression`).

Row counts (939): round 1, 23; round 2, 126 (18 catalogue models, 48 image-probe-v1 models, 18 shared-train refits, 24 exploratory combinations, and 18 alias rows that point at the same files as 18 of the v1 models); rounds 2 and 3 together (the two ImageNet backbones), 2; round 3, 788 (188 catalogue models, 540 image-probe-v2 heads, 60 shared-train heads). Round 3 has no placeholder row left: the "not yet trained" rows were replaced by the saved models.

| round | storage | rows |
|---|---|---:|
| 1 | git | 18 |
| 1 | release-2026-11-29 | 3 |
| 1 | external (TabPFN v2 classifier and regressor) | 2 |
| 2 | git | 123 |
| 2 | release-2026-11-29b (the three presence forests above 5 MiB) | 3 |
| 2,3 | external (ResNet-18 and ConvNeXt-Tiny ImageNet backbones) | 2 |
| 3 | git | 758 |
| 3 | release-2026-11-29b (the 30 frozen presence forests above 5 MiB) | 30 |
| | total | 939 |

Statuses: `test_eligible_frozen` (8), `test_scored_benchmark` (7), `historical_pilot` (8), `validation_only` (916: all of round 2, all of round 3, and the two backbones). No row has storage `not_saved` or `not_yet_trained` or a `pending` status at present. `test_scored_benchmark` is an addition to the planned status list: it marks models whose test partition was already scored by their own run (the cell D neural networks and the first and final hand-written networks), but which the Model Backups README does not designate for test.

## Which models are test-eligible

The Model Backups README (`frozen_snapshot/README.md`) states: "Only the six cell D models are designated for test evaluation." Those six are the LightGBM and random-forest models for presence, binary class and mean class in `frozen_snapshot/cell_D_presence_v1/` and `frozen_snapshot/cell_D_sweep_v1/`. The four cell A models in `frozen_snapshot/pilot_cell_A_buffer_0/` are historical backups. The registry marks the TabPFN v2 checkpoints `test_eligible_frozen` as well, because `Runs/2026-11-26_tabpfn_v2/FROZEN.json` froze that protocol before its one-shot test scoring; that is separate from the Model Backups designation.

**Rounds 2 and 3 are `validation_only`.** Every round-2 and round-3 model was fitted on train clumps, scored on validation clumps and saved and frozen before any held-out file was copied to a scoring machine: round 2 by `round2_shared_clumps_2026-11-27/FROZEN.json`, round 3 by `Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json` (catalogue) and `Runs/2026-11-28_image_probe_v2/FROZEN_round3.json` (image heads); the shared-train heads were written by the follow-up run, which read the frozen runs without changing them. No round-2 or round-3 script opened a test file. **Test scoring of rounds 2 and 3 has not been approved and has not happened**; `ROUNDS.md` section 5 is the protocol (a dated freeze and the user's explicit authorisation first). The user's 2026-11-30 sign-off (`Reviews/2026-11-29_claude_round2_round3_validation_diagnosis.md` section 9) names the primary comparison for that step (round-3 `allsub` CNN probes against the catalogue models on cell D with v3.2 labels) and the frozen, unpatched `allsub` ResNet-18 probes as the versions to be test-scored; the dated test list it asks for is not yet written. Until then the registry status of these rows stays `validation_only`.

Whether and when the test partition has been scored for each round is for `ROUNDS.md` and the evidence file; this README does not make that claim.

## Loading each kind

- **`.joblib` (LightGBM, random forests).** These are pickles. Loading executes code embedded in the file. Load only a file whose SHA-256 you have checked against `registry.csv` or `frozen_snapshot/SHA256.json`, in an environment matching `frozen_snapshot/requirements.txt` (Python 3.11.18, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, LightGBM 4.6.0, joblib 1.2.0). Never load a joblib file from any other source. The supported way to score round-1 files is `frozen_snapshot/scripts/score_frozen.py`, which verifies hashes first. This project's tools never load these files: `tools/build_registry.py` reads bytes only.
- **`.npz` (`catalogue_neural/`).** `np.load(path, allow_pickle=False)`. Keys: `columns` (14 feature names), `median`, `center`, `scale` (14 values each; the training-set preprocessing), `w` (3, hidden, 14), `b` (3, hidden), `v` (3, 1, hidden), `a` (3, 1). The leading 3 is the three seeds (42, 17, 103). Hidden width is 4 for classification and regression and 16 for presence. These files do contain weights.
- **`.json` (`handwritten_nn/`).** Plain JSON: `task`, `version`, `feature_order` (14), `unit_names` (4), `W1` (4 x 14), `b1` (4), `w2` (4), `b2`, `output`. They are hand-set, not trained. `Runs/2026-11-21_handwritten_nn/FROZEN.json` names the final versions (`presence_v2`, `regression_v3`).
- **TabPFN v2 and ImageNet backbones (external).** Not stored. Download the file named in `notes`, then check its SHA-256 against `registry.csv`.
- **Round 2 catalogue models (`.joblib`, `.lgbm.txt`).** Pickles, as above; the pickles refer to the frozen `model.py` as module `model` (see `round2_shared_clumps_2026-11-27/catalogue/README.md`). The `.lgbm.txt` files are LightGBM native text (no pickle).
- **Round 2 image probes (`.npz`).** `np.load(path, allow_pickle=False)`; coefficients, intercept, standardisation (see `round2_shared_clumps_2026-11-27/image_probe_v1/README.md`).
- **Round 3 catalogue models.** `.joblib` are pickles (load through the run's `scripts/tfc_modelio.py`, hash checked first; the pickles refer to `tfc_models.FittedTree` and the frozen `model.py`), `.lgbm.txt` native text, linear models `.npz` with `allow_pickle=False` (see `round3_post_antigravity/catalogue/README.md`). The 30 presence forests above 5 MiB (22.1 to 26.6 MB each) are not in Git, so a fresh clone does not have them until release set 2026-11-29b is extracted.
- **Round 3 image-probe heads (`image_probe_v2/`, `image_probe_v2_shared_train/`).** Per configuration an `.npz` with the coefficients of every penalty of the grid, intercepts, the training mean and standard deviation (`np.load(path, allow_pickle=False)`) and a `.json` sidecar (configuration, label version, feature layout, SHA-256 of the inputs). `Runs/2026-11-28_image_probe_v2/scripts/v2_heads.py` (`SavedHead`) is the supported reader. A head needs the CNN features of its configuration, which are not stored here (they stay on pt10 and can be regenerated bit for bit from the external backbones), so the heads alone cannot score a new clump without feature extraction.

## Storage

| storage value | meaning |
|---|---|
| `git` | tracked in this repository (every file at or below 5 MiB) |
| `release-2026-11-26` | in the private release's 2026-11-26 asset set (only the old `Model Backups/...` and `Runs/...` paths; the three large forests); no registry row uses it now |
| `release-2026-11-29` | git-ignored, above 5 MiB, in the private release's 2026-11-29 asset set at the new `Models/` path (uploaded and verified 2026-11-29) |
| `release-2026-11-29b` | git-ignored, above 5 MiB, in the private release's asset set 2026-11-29b (the three round-2 and 30 round-3 presence forests saved on 2026-11-29; one part, 143,799,371 bytes, 33 files; uploaded 2026-11-30, GitHub digest verified; recorded in `backup/upload-verification.json`) |
| `external` | not stored here; hash recorded |
| `not_saved` | the model existed in a run but its weights were never written out (no row at present) |
| `not_yet_trained` | placeholder for a planned run (no row at present) |

The three large round-1 forests (`presence_random_forest.joblib` 23.2 MB, and the two cell A pilot forests, 5.8 MB and 5.3 MB) are git-ignored at both the old and the new paths. They are in release set 2026-11-26 at the old paths and in set 2026-11-29 at the new paths. See the repository `README.md` for the restore order; extracting the 2026-11-26 set through the compatibility symlink needs `--exclude 'Model Backups/*'` with the macOS `tar`. Every other file under `Models/` is at most 5 MiB and goes into Git (about 707 MB in all for rounds 2 and 3, mostly the 600 image heads and the smaller round-3 catalogue models); `backup/manifest.json` lists them with SHA-256.

## Rebuild and verify the registry

```sh
python3 Models/tools/build_registry.py            # verify, then rewrite registry.csv
python3 Models/tools/build_registry.py --check    # verify only; exit 1 if anything differs
python3 backup/verify_snapshot.py                 # checks every path of backup/manifest.json (read-only)
```

The script holds a small declarative spec, computes SHA-256 for every stored file, checks that each copy is byte-identical to its source in `Runs/` (exit status 1 on any mismatch), checks `frozen_snapshot/SHA256.json` and the compatibility symlink, cross-checks the external hashes against the run files that record them, checks every saved round-2 file against `round2_shared_clumps_2026-11-27/FROZEN.json` and every saved round-3 file against `Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json` (exit status 1 if any file changed or is missing, or if the round-3 directory holds an unlisted file), and checks that every file in `Models/` above 5 MiB is git-ignored. The saved round-2 and round-3 models are registered automatically once their freeze files exist (`--round2-saved` / `--round3-saved` make a missing freeze file an error). Python standard library only. Rerun it after adding any file to `Models/` (edit the spec in the script). After release set 2026-11-29b is uploaded, the `release-2026-11-29b` rows are switched to `release-2026-11-29b` by changing the `RELEASE_PENDING` constant of the script and rebuilding the registry.

## Known gaps

- **Issue 3: numerical flaw in the ResNet-18 probes' standardisation; the frozen heads are not patched.** The probe code divides each feature by its training standard deviation and protects only an exactly zero deviation. Some mean-pooled post-ReLU ResNet-18 columns are non-zero in only one or two training clumps (sd about 1e-6 to 1e-7), so a validation clump that activates one gets a z-score of 1e4 to 1e5. It wrecked one configuration (`v1` background rule, `gray_imagenet` input, ResNet-18, field + target, sample B: binary-class validation log loss 0.666 against 0.558 with the repair) and is present in milder form in most ResNet-18 matrices, including the primary `allsub` ones (largest validation |z| 685 to 1,491); ConvNeXt-Tiny is not exposed. The same standardisation code produced the round-2 image probes (`round2_shared_clumps_2026-11-27/image_probe_v1/`), the round-3 heads (`image_probe_v2/`) and the shared-train heads (`image_probe_v2_shared_train/`): all of them are saved as fitted, unpatched. The patched refits (winsorising z at +-10) live only in `Runs/2026-11-29_issue3_gray_imagenet_fix_v1/` and no patched head is saved or registered. The patch was chosen after seeing validation results, so it is post hoc. **Decision (user, 2026-11-30): the frozen, unpatched `allsub` ResNet-18 probes are the version to be test-scored, and the patch is reported only as a disclosed sensitivity analysis.** See `Reviews/2026-11-29_claude_round2_round3_validation_diagnosis.md` sections 8 and 9 and `ROUNDS.md` section 5a.
- Round 2 presence LightGBM models (3) were trained on a CUDA build that is not bit-reproducible: the saved files are one more draw from round 2's spread, not round 2's first fits (up to 0.12 difference in a predicted probability). The other round-2 catalogue models agree with round 2 to 1e-9 (LightGBM, class tasks) or 1e-15 (forests); the 90 saved probes reproduce round 2 exactly on the stack of round 2.
- The 33 presence forests above 5 MiB (three of round 2, 30 of round 3) are in release asset set 2026-11-29b (uploaded 2026-11-30).
- The registry omits constant baselines (no weights).
- Round 3 has no catalogue run for mean class (the tabular harness has no mean-class task); the shared-train follow-up compares mean class against the round-2 re-run's saved regressors, which are labelled v3.1 (equal to v3.2 for the class tasks).
- The optional CUDA-variance fits of the round-3 plan (step 2c) were not run.
- Some saved image heads have penalties that did not converge (397 of the 10,380 penalty fits of `image_probe_v2`, almost all at penalty 1e-3 or smaller) and some selections sit at a grid edge; the READMEs of `image_probe_v2/` and `image_probe_v2_shared_train/` list them. No selected core CNN head is non-converged.
- All round-2 and round-3 numbers behind these models are validation-set scores with the penalty or setting selected on the same validation clumps, so they are optimistic.

## Week 11 Colab archive · December 2026

The [Week 11 manifest](week11_colab/manifest.csv) indexes the local run files by SHA-256, byte count, Drive file ID, and both Mac paths. Each timestamped folder under [week11_colab](week11_colab/) contains the same outputs as its corresponding folder under `Runs/`.

| Experiment | Run outputs | Model archive |
|---|---|---|
| Last-block round 1, original head-objective bug | [6 December](../Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/) | [Round 1 files](week11_colab/last_block/20261206T100444685357Z/) |
| Last-block round 2, corrected L4 run | [7 December](../Runs/2026-12-06_last_block_colab/outputs/20261207T084448262765Z/) | [Round 2 files](week11_colab/last_block/20261207T084448262765Z/) |
| Fusion with the frozen image embedding | [6 December](../Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/) | [Fusion files](week11_colab/fusion/20261206T122359350024Z/) |

The two last-block rounds are attempts within Week 11. Their validation scores and the reason for the rerun are recorded in the [Week 11 results](../Runs/2026-12-06_fusion_colab/debugging_handoff.md#week-11-last-block-results-by-run). The first run contains the frozen embedding used by fusion. Fusion's linear coefficients, neural weights, preprocessing, predictions, and paired comparisons are in its own run folder.
