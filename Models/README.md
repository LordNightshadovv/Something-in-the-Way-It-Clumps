# Models: trained and frozen model weights, by round

Author: Claude Code primary assistant (claude-opus-5-5, effort not verified), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9; drafted by a Claude Sonnet subagent (requested at xhigh effort). Date 2026-11-29.

Why there are three rounds, and what can and cannot be claimed about leakage and post hoc analysis, is in [`ROUNDS.md`](ROUNDS.md). Everything below is a statement of what is stored where and how to check it.

## Purpose

One place to find every trained model of the project, with a hash for each, so that a later run can say exactly which weights it used. The experiment record stays in `Runs/`: scripts there hard-code their paths and several are hash-tracked and frozen, so nothing in `Runs/` was moved or edited. `Models/` holds either the original frozen snapshot (moved here) or byte-identical copies of weight files that live in `Runs/`, and `registry.csv` lists everything, including models that exist only as an external file or that were never saved.

## Layout

```
Models/
  README.md                this file
  ROUNDS.md                why three rounds; leakage and post-hoc account; test protocol
  registry.csv             one row per model entry (160 rows); rebuilt by tools/build_registry.py
  tools/build_registry.py  regenerates registry.csv, SHA-256 and byte-identity checks (--check = verify only)
  round1_original_cellD_2026-11-21/
    frozen_snapshot/       the week-9 pre-test snapshot, MOVED here from "Model Backups/2026-11-21_week9_pretest_v1"
    catalogue_neural/      copies of Runs/2026-11-21_cell_D_neural/{presence,classification,regression}_winner.npz
    handwritten_nn/        copies of Runs/2026-11-21_handwritten_nn/weights/*.json
  round2_shared_clumps_2026-11-27/
    catalogue/README.md    models fitted but not saved (pending a save-run)
    image_probe_v1/README.md   probe weights were not saved (see below)
  round3_post_antigravity/
    catalogue/README.md    placeholder
    image_probe_v2/README.md   placeholder
```

`Model Backups/2026-11-21_week9_pretest_v1` is now a relative symlink to `Models/round1_original_cellD_2026-11-21/frozen_snapshot`, kept because several files still use the old path (see `Model Backups/README.md`). The snapshot's contents are byte-unchanged and its `SHA256.json` still verifies all 115 entries.

The four external checkpoints (TabPFN v2 classifier and regressor; ResNet-18 and ConvNeXt-Tiny ImageNet backbones) are not stored in this repository (storage `external`); the registry records their SHA-256 and where those hashes come from.

## Registry

`registry.csv` columns: `round`, `model_id`, `family`, `task`, `cohort`, `models_path` (blank if not stored here), `source_path`, `sha256`, `bytes`, `storage`, `status`, `notes`. Task names are normalised to `presence`, `binary_class`, `mean_class` (the week-9 files call the last two `classification` and `regression`).

Row counts (160): round 1, 23; round 2, 126; rounds 2 and 3 together (the backbones), 2; round 3, 9.

| round | storage | rows |
|---|---|---:|
| 1 | git | 18 |
| 1 | release-2026-11-29-pending | 3 |
| 1 | external (TabPFN v2 classifier and regressor) | 2 |
| 2 | not_saved | 126 |
| 2,3 | external (ResNet-18 and ConvNeXt-Tiny ImageNet backbones) | 2 |
| 3 | not_yet_trained | 9 |

Statuses: `test_eligible_frozen` (8), `test_scored_benchmark` (7), `historical_pilot` (8), `validation_only` (128), `pending` (9). `test_scored_benchmark` is an addition to the planned status list: it marks models whose test partition was already scored by their own run (the cell D neural networks and the first and final hand-written networks), but which the Model Backups README does not designate for test.

## Which models are test-eligible

The Model Backups README (`frozen_snapshot/README.md`) states: "Only the six cell D models are designated for test evaluation." Those six are the LightGBM and random-forest models for presence, binary class and mean class in `frozen_snapshot/cell_D_presence_v1/` and `frozen_snapshot/cell_D_sweep_v1/`. The four cell A models in `frozen_snapshot/pilot_cell_A_buffer_0/` are historical backups. The registry marks the TabPFN v2 checkpoints `test_eligible_frozen` as well, because `Runs/2026-11-26_tabpfn_v2/FROZEN.json` froze that protocol before its one-shot test scoring; that is separate from the Model Backups designation. Nothing in rounds 2 and 3 is test-eligible: those runs were train and validation only.

Whether and when the test partition has been scored for each round is for `ROUNDS.md` and the evidence file; this README does not make that claim.

## Loading each kind

- **`.joblib` (LightGBM, random forests).** These are pickles. Loading executes code embedded in the file. Load only a file whose SHA-256 you have checked against `registry.csv` or `frozen_snapshot/SHA256.json`, in an environment matching `frozen_snapshot/requirements.txt` (Python 3.11.18, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, LightGBM 4.6.0, joblib 1.2.0). Never load a joblib file from any other source. The supported way to score them is `frozen_snapshot/scripts/score_frozen.py`, which verifies hashes first. This project's tools never load these files: `tools/build_registry.py` reads bytes only.
- **`.npz` (`catalogue_neural/`).** `np.load(path, allow_pickle=False)`. Keys: `columns` (14 feature names), `median`, `center`, `scale` (14 values each; the training-set preprocessing), `w` (3, hidden, 14), `b` (3, hidden), `v` (3, 1, hidden), `a` (3, 1). The leading 3 is the three seeds (42, 17, 103). Hidden width is 4 for classification and regression and 16 for presence. These files do contain weights.
- **`.json` (`handwritten_nn/`).** Plain JSON: `task`, `version`, `feature_order` (14), `unit_names` (4), `W1` (4 x 14), `b1` (4), `w2` (4), `b2`, `output`. They are hand-set, not trained. `Runs/2026-11-21_handwritten_nn/FROZEN.json` names the final versions (`presence_v2`, `regression_v3`).
- **TabPFN v2 and ImageNet backbones (external).** Not stored. Download the file named in `notes`, then check its SHA-256 against `registry.csv`.
- **Round 2 image probes.** Not available as weights (see `round2_shared_clumps_2026-11-27/image_probe_v1/README.md`).

## Storage

| storage value | meaning |
|---|---|
| `git` | tracked in this repository (every file at or below 5 MiB) |
| `release-2026-11-26` | in the private release's 2026-11-26 asset set (only the old `Model Backups/...` and `Runs/...` paths; the three large forests) |
| `release-2026-11-29-pending` | git-ignored, above 5 MiB, packed in the locally prepared 2026-11-29 asset set at the new `Models/` path; upload pending |
| `external` | not stored here; hash recorded |
| `not_saved` | the model existed in a run but its weights were never written out |
| `not_yet_trained` | placeholder for a planned run |

The three large forests (`presence_random_forest.joblib` 23.2 MB, and the two cell A pilot forests, 5.8 MB and 5.3 MB) are git-ignored at both the old and the new paths. They are in release set 2026-11-26 at the old paths and in set 2026-11-29 at the new paths. See the repository `README.md` for the restore order; extracting the 2026-11-26 set through the compatibility symlink needs `--exclude 'Model Backups/*'` with the macOS `tar`.

## Rebuild and verify the registry

```sh
python3 Models/tools/build_registry.py            # verify, then rewrite registry.csv
python3 Models/tools/build_registry.py --check    # verify only; exit 1 if anything differs
```

The script holds a small declarative spec, computes SHA-256 for every stored file, checks that each copy is byte-identical to its source in `Runs/` (exit status 1 on any mismatch), checks `frozen_snapshot/SHA256.json` and the compatibility symlink, cross-checks the external hashes against the run files that record them, and checks that every file in `Models/` above 5 MiB is git-ignored. Python standard library only. Rerun it after adding any file to `Models/`, and after round 2 or 3 weights are saved (edit the spec in the script).

## Known gaps

- Round 2 catalogue models (18 cohort / task / family fits) were fitted but not saved.
- Round 2 image-probe fits (48) and the probe refits inside the catalogue re-run (60 listed) kept predictions only. The `.npz` files in `Runs/2026-11-27_image_probe_v1/outputs/fits/` hold the single key `val_pred`; there are no coefficients or intercepts anywhere in them.
- The registry omits constant baselines (no weights).
- Round 3 has not been run.
