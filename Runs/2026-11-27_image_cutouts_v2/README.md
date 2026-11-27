# Hi-GAL 150-arcsec image cutouts v2: full build of all 17,596 parents under the frozen specification

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-27.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output in this directory and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote the [v1 specification](../../Policies/image_cutout_policy_v1.md), [v1.1](../../Policies/image_cutout_policy_v1_1.md), the [v1.2 freeze record](../../Policies/image_cutout_policy_v1_2_freeze.md) and the task brief). The code this run imports or copies was written by earlier agents: the pilot and option-B libraries by Claude Sonnet subagents ([pilot](../2026-11-25_image_cutout_pilot_v1/README.md), [option B](../2026-11-25_image_cutout_option_b_v1/README.md)); the split builder by the [spatial run](../2026-11-15_spatial_datasets_v1/README.md); the assembly builders by Codex subagents ([v1](../2026-11-15_model_ready_assembly_v1/README.md), [v2](../2026-11-21_model_ready_assembly_v2/README.md)). Their attribution is unchanged.
Independence: implementation, builder-side checks and diagnostics by the same agent. NOT an independent check. The independent recomputation required by spec v1 s10 (at least 64 clumps, recomputed by code that does not import the builder) is not part of this run. The by-eye pass below is the author's, made without labels; the user has not looked at the sheets.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this run may write only inside this directory); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-27, Claude Sonnet subagent: initial version.

## What this is

The full image-cutout dataset under the frozen specification (policy v1 + v1.1, precedence freeze > v1.1 > v1). Nothing is trained and nothing outside this directory was changed (policies, earlier runs and all inputs are read-only).

| Step | Output | Where |
|---|---|---|
| 1 | 17,596 FITS cutouts (50 x 50 x 3", five bands, NaN kept), manifest, comparison with the pilot's 100 and option B's 151 FITS and with `rule_b_all.csv` | `outputs/cutouts`, `cutout_manifest.csv`, `prior_comparison.json` |
| 2 | Consolidated memmaps and an ordered index | `outputs/arrays` |
| 3 | Splits on the new footprint, samples A / B / C, buffers 0 / 1 / 5 arcmin | `outputs/splits` |
| 4 | Catalogue inputs (X, X_core, ids, cutouts, y, diagnostics) in the assembly v2 format | `outputs/catalogue_inputs/{A,B,C}` |
| 5 | Normalization constants (training clumps only) and `load_inputs` | `outputs/normalization_constants.json`, `scripts/model_input_v2.py` |
| 6 | Automatic checks (all 17,596), determinism check, 80 tests, provenance | `outputs/automatic_checks.json`, `determinism_check.json`, `tests.log`, `provenance.json` |
| 7 | Blinded contact sheets (train / validation only) | `outputs/sheets` |

**Specification hashes (verified at the start of the build, of every FITS check and of the provenance run; v1 and v1.1 equal the hashes in the freeze record and in the task brief).** v1 `33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e`; v1.1 `5745fb593d199971616d966d505ce480fd514e2ff3e04534188ee0df050efc8d`; v1.2 freeze record `e604fb63267fd7bc94709c18dc208c8269bb6ad1e598719c4318418db8719397` (not self-hashed; the observed hash is recorded in `policy_hashes.json` and in every FITS primary header, card `POLSHA12`). The code stops with `PolicyHashError` if v1 or v1.1 differ.

**Test-partition discipline.** Test clumps (l >= 47) are extracted, checked automatically and counted like the others. No test image is displayed (no sheet contains one), no test `y_` or `diagnostics_` file was opened for analysis (they are written by the assembly code path and neither printed, read back, nor summarised; row counts only), and no test pixel enters the normalization, the extreme-brightness threshold or any decision (both use training clumps only). `load_inputs(..., "test")` raises unless `allow_test=True`, which nothing in this run passes. Pixels of test clumps are read by the builder, the array consolidation and the automatic checks, which only compare and count.

**CPU cap (user request, relayed by the supervisor).** Total CPU (user + system) was kept at or below 85% of the machine from 00:49 on: the extraction pool was stopped cleanly and restarted with 6 and then 4 workers; every later step used at most 4 workers and nothing heavy ran in parallel. Measurements are in `outputs/progress/cpu_cap.log` and `resource_cap.json` (4 workers: 50-75%; 6 workers: 68-73% on a quiet machine, 93.6% once other system processes were busy). The worker count cannot change any output byte: each clump is built independently from fixed inputs, and `determinism_check.py` rebuilt 200 random clumps (including 44 test clumps) with 3 workers, in shuffled order and different chunking, from the production build (9, 6 and 4 workers across restarts, longitude order) and found every FITS and manifest row identical (below).

## How to rebuild

```bash
cd "<project root>"                       # the Astro x AI directory
export PYTHONDONTWRITEBYTECODE=1
export CACHE=<scratch>/full/cache SCRATCH=<scratch>/full/tmp WORKERS=4     # WORKERS <= 4 under the CPU cap
R=Runs/2026-11-27_image_cutouts_v2
bash $R/scripts/run_pipeline.sh extract compare arrays splits catalogue normalization checks determinism tests sheets provenance
```

Stages, one at a time (`run_pipeline.sh` calls these with the Python of the project environment, `/Users/vold/opt/anaconda3/bin/python`): `build_cutouts_v2.py` (about 18 min wall with three pool incarnations; throughput was 15-20 clumps/s with 9 workers and with 4, so the step is limited by reading the source tiles rather than by the worker count; the tile-validity cache, 130 tiles, is filled in about 30 s), `compare_prior.py` (6 s), `build_arrays.py` (70 s), `build_splits_v2.py` (15 s), `build_catalogue_inputs.py` (19 s including the 54-file reproduction of assembly v2), `fit_normalization.py` (20 s), `run_checks_v2.py` (9.5 min), `determinism_check.py` (23 s), pytest (22 s), `make_sheets_v2.py` (20 s), `make_provenance_v2.py` (about 1.5 min).

**Restartable and idempotent.** `build_cutouts_v2.py` writes each FITS to `*.tmp` and renames it; a finished clump is skipped only if its file verifies (opens, extension names, `CLUMPID`, `BUILD` code fingerprint, the three policy hashes, CHECKSUM and DATASUM of every HDU) AND its manifest row is in the append-only `outputs/progress/manifest_rows.jsonl` (a torn last line is ignored); stale `*.tmp` files are deleted at start; progress is logged with fsync to `outputs/progress/build_cutouts.log`; the manifest is written only when all 17,596 rows exist. This was exercised for real: the pool was killed twice (SIGTERM) and restarted twice, skipping 5,560 and then 9,280 finished clumps and rebuilding the rest. `build_arrays.py`, `build_catalogue_inputs.py` and the other stages write to temporary names and rename, and skip finished work when their inputs are unchanged (`--force` rebuilds). The tile-validity cache lives outside the run; the signatures of all 130 cache files are checked against the source maps before reuse (`precompute_valid_masks`), and a missing or stale tile is recomputed. The scratch cache from the earlier runs no longer existed (the scratch directory was empty after the shutdowns), so it was rebuilt from the maps (27.5 s with 9 workers; all 130 signatures equal the source files, recorded in `provenance.json`).

## Loading normalized inputs

```python
import sys; sys.path.insert(0, "Runs/2026-11-27_image_cutouts_v2/scripts")
from model_input_v2 import load_inputs
li = load_inputs("B", 0, "train", task="presence")                    # li.X (n, 7, 50, 50) float32, li.y, li.ids, li.channels
va = load_inputs("A", 5, "validation", task="binary_class", drop_ellipse=True)   # sample A has 6 layers (5 without the ellipse)
nv = load_inputs("B", 0, "validation", task="presence", drop_validity=True)      # B without the validity layer
```

`load_inputs(..., "test")` raises `TestPartitionLocked` unless `allow_test=True`. The rows of `X` / `y` / `ids` follow the sample's `ids_<partition>_buffer_<b>arcmin.csv` after dropping null labels, so they align with the catalogue inputs of the same sample (`X_core_*.csv` rows after the same mask).

## Files

| Path | Content |
|---|---|
| `scripts/cutouts_v2_lib.py` | shared code: policy hash guard, code fingerprint, A / B / C inclusion and reasons, FITS writer (option-B layout plus new primary cards), `build_one`, `verify_existing`, manifest row |
| `scripts/build_cutouts_v2.py`, `run_pipeline.sh` | step 1 builder (restartable pool) and the stage runner |
| `scripts/compare_prior.py` | bit-for-bit comparison with the pilot and option B, header-difference list, manifest vs `rule_b_all.csv` |
| `scripts/build_arrays.py` | step 2: memmaps, index, verification against the FITS |
| `scripts/build_splits_v2.py` | step 3: `build_splits.py` functions (imported) on the new footprint |
| `scripts/catalogue_assembly.py`, `build_catalogue_inputs.py` | step 4: assembly v1 / v2 functions (imported; the per-partition writer is copied) on the new ID lists; reproduction of v2 |
| `scripts/fit_normalization.py`, `model_input_v2.py` | step 5: constants and `load_inputs` (extends option B's `model_input.py`, imported by path) |
| `scripts/run_checks_v2.py`, `determinism_check.py`, `make_sheets_v2.py`, `make_provenance_v2.py` | step 6 / 7 |
| `tests/` | 80 pytest tests (synthetic definitions and the real outputs) |
| `outputs/cutouts/clump_XXXXX.fits` (2.2 GB) | PRIMARY (metadata, A/B/C flags and reasons), `B70..B500` float32 MJy/sr unsubtracted with NaN where invalid, `M70..M500` uint8, `ELLIPSE`, `BKGMASK`; CHECKSUM/DATASUM in every HDU; background and map cards in every band header |
| `outputs/cutout_manifest.csv`, `build_summary.json`, `policy_hashes.json` | one row per parent (196 columns), counts, hashes |
| `outputs/prior_comparison.json`, `prior_header_differences.csv` | comparison with the pilot, option B and `rule_b_all.csv` |
| `outputs/arrays/` (1.1 GB) | `index.csv`, `raw_bands.npy` (N,5,50,50) float32, `valid.npy` uint8, `ellipse.npy` (N,50,50) uint8, `background.npy` (N,5) float32, `background_scatter.npy` (N,5) float32, `arrays_manifest.json` |
| `outputs/splits/` | `master_split_v2.csv`, `{A,B,C}/{train,validation,test}_buffer_{0,1,5}arcmin.csv` (IDs and metadata, no labels), `split_counts.json`, `split_differences.json`, `split_membership_changes.csv`, `component_check.json`, `verification.json` |
| `outputs/catalogue_inputs/{A,B,C}/` | 54 CSVs each in the assembly v2 format and column order, `assembly_summary.json` (test label counts withheld); `reproduction_of_v2.json` |
| `outputs/normalization_constants.json` | exact definitions and the constants for A, B and C at buffers 0 / 1 / 5 |
| `outputs/automatic_checks.json`, `flag_clumps.csv`, `determinism_check.json`, `tests.log`, `provenance.json`, `cutouts_sha256.csv` | verification and provenance |
| `outputs/sheets/` | 12 representative and 16 flagged pages (PNG), `KEY_unblinded.csv`, `KEY_README.txt`, `sheets_summary.json` |
| `outputs/progress/` | logs, the append-only `manifest_rows.jsonl` (96 MB, the restart record), `cpu_cap.log`, `resource_cap.json` |

## Definitions and the literal readings taken

- **Extraction (step 1).** `option_b_lib.build_clump_product_b` (option B's builder, imported) with the pilot library underneath: one shared Galactic TAN grid, 50 x 50 pixels of 3.0", centre = the catalogue 350 um position, north up and west right; bilinear sampling of the source map in MJy/sr (PACS converted from Jy/pixel first); valid pixel = interpolation weight >= 1 - 1e-6 and finite; invalid = NaN, never zero; ELLIPSE by pixel centre (boundary inclusive); BKGMASK and the background (3-sigma-clipped median, 1.4826 MAD, 1.5x ellipses of the target and of every other parent, at least 500 pixels) are measured in all five bands and stored in the header (`BKGVAL`, `BKGSIG`, `BKGNPIX`, `BKGNKEEP`, `BKGOK`); stored pixels are unsubtracted and unfilled. One map per band: the nearest-longitude complete map (v1 s4), and when no map is complete the v1.1 B order (fewest invalid pixels inside the ellipse; most valid pixels; nearest field longitude; lowest field longitude), per band.
- **Samples (freeze record).** A: every band complete in a single map (v1 s5) and the section support passes. B: v1.1 A.1 (no invalid pixel centre inside the target ellipse in any band) and A.2 (no invalid pixel connected to the unobserved map exterior: `map_edge`), plus section support. C: every clump passing section support; because a band without any valid pixel cannot be filled, "fillable" is also required (it never bites: every band of every clump has valid pixels). A is a subset of B, B of C (checked on all 17,596). Each FITS carries `INCL_A/B/C`, `SAMPLE` (the smallest sample containing the clump) and the reasons `REASNA/B/C`; the manifest has the same columns. `STATUS` = `included_A`, `included_B_not_A`, `included_C_only` or `excluded_section_support`; `REASONS` = the B reason, as in option B's files.
- **Section support** is unchanged from the pilot: the 150" square plus the 29.7" guard (four corners at sqrt(2) x (75" + 29.7") on position angles 45/135/225/315) must lie inside the centre's section including the outer 10 and 60 degree edges.
- **Background sufficiency.** The 500-pixel rule (v1 s6) is recorded (`bkg_ok_*`, `background_ok_70_160`) but is not part of A, B or C (the freeze counts do not contain it). No clump fails it in any band (0 of 17,596), so the question does not arise.
- **Splits (step 3).** The functions of `build_splits.py` are imported and called with the same inputs: `assign_section`, `support_within_section` (on the new support bounds), `build_components` over the four cell A-D entity-to-clump link tables and the G3 association table, `crossing_component_ids`, `distance_to_train_boundary_arcmin` (exact cross-track distance from the conservative support box to the l = 17 / 47 meridians) and `included_for_buffer` (buffers remove training rows only). The only changes are the footprint and the coverage criterion, which is the sample's rule. The rebuilt components equal the November `component_members.csv` for all 17,596 parents (533 multi-clump components, none crossing sections). Exclusion reasons use `image_coverage_rule_{A,B,C}_not_met` in place of the November coverage token. The exports are slim (identifiers, section, flags, distance, component, support bounds, cutout pointer, reasons): they carry no labels, in particular no test label is copied into any split file; the November exports carried all cell A-D label variants. The assembly step reads its labels from the original label sources.
- **Catalogue inputs (step 4).** Rows are built by the assembly v1 functions (`check_recorded_hashes`, `read_inputs`, `check_labels`, the per-partition writer, copied unchanged) and the v2 functions (`read_label_revision`, `revise_partition`), loaded by path and run on the new ID lists. `EXPECTED_SPLIT_DELTAS` (2 / 6 / 5 affected clumps per partition on the November IDs) is set to the number of v3.1-affected clumps that each new partition contains; the affected set is the one verified by v2 (2 train / 5 validation / 5 test in every sample: clump 5044, one of the six affected validation clumps, now fails section support). `cutouts_*.csv` points into this run (`outputs/cutouts/clump_XXXXX.fits`); `all_five_band_coverage` is the strict (sample A) coverage and `coverage_reason` the A reason, so rows of B or C clumps with filled bands show `False` and the reason (they are the only rows that differ from v2's `cutouts_` files: 47 train, 32 validation, 4 test for B).
- **Normalization (step 5)** is defined in `fit_normalization.py` and in the JSON: `s_band` = median over the training clumps of the header `BKGSIG` (robust scatter of the clipped background pixels; SPIRE included because it is measured, not subtracted); x = stored pixel minus `BKGVAL` at 70 and 160 um only; `mu`, `sigma` = mean and population standard deviation of `asinh(x / s_band)` over the valid real pixels of the training clumps (filled pixels never enter). Sample C constants are an addition; the loader uses the constants of the requested sample and buffer.
- **`load_inputs(sample, buffer, partition, task, cell, drop_ellipse, drop_validity, ...)`** returns `X` (n, C, 50, 50) float32, `y`, `ids`, the channel names and fill counts. Order of operations: nearest-valid fill (v1.1 A.4, ties to the lowest row then column), background subtraction at 70 and 160 um, `arcsinh(x / s)`, `(y - mu) / sigma`. Layers: five normalised bands, ELLIPSE (0/1), and for B and C VALIDITY (0 where any band was filled); sample A has 6 layers, B and C 7. Tasks: `presence`, `binary_class`, `mean_class` of cell D; a labelled task keeps only the non-null labels (null is never treated as negative); `task=None` returns every clump of the partition. `drop_validity` on sample A is a no-op (A has no validity layer). A clump with a withheld 70 or 160 um background raises an error (none exists).
- **Flags.** Negative pixel after subtraction (70/160), brightest valid pixel more than 15" from the centre (350 um; any band), other parent centres in the field, more than 5% of a band filled. The spec gives no extreme-brightness threshold: this run uses a placeholder, peak above median + 4 x 1.4826 MAD of log10(peak) per band over the TRAINING clumps of sample B (thresholds in `automatic_checks.json`; 586,604 / 179,610 / 21,459 / 7,727 / 2,362 MJy/sr at 70 / 160 / 250 / 350 / 500 um).
- **Sheets.** 100 representative clumps (seed 20261127) from sample B, zero-buffer train and validation, stratified as in the pilot: 4 training longitude bins (17-24.5, -32, -39.5, -47) and 2 validation bins (10-13.5, -17) x 3 cell-D label groups (presence 0; binary class 0; binary class 1) = 18 cells, 5 per cell plus 10 further clumps in 10 cells drawn at random (seed) to reach 100. Flagged pages hold every train / validation clump with an information-bearing flag (extreme brightness, more than 5% of a band filled, background insufficient, or a failed check): 141 clumps not already on a representative page, 16 pages. Literal reading: the three flags that are true for a large part of the sample (negative pixel after subtraction: 100%; brightest pixel > 15" from the centre: 48% at 350 um; another parent in the field: 32%) are counted but not enumerated, because enumerating them would put about 14,000 train / validation clumps on the sheets. Layout is the pilot's, imported.

## Results

### Extraction and the three samples (all 17,596 parents)

| Partition (centre rule) | Parents | Section support passes | Sample A | Sample B | Sample C |
|---|---:|---:|---:|---:|---:|
| Validation | 2,891 | 2,858 | 2,802 | 2,834 | 2,858 |
| Training | 11,255 | 11,227 | 11,152 | 11,201 | 11,227 |
| Test (counted only) | 3,450 | 3,432 | 3,425 | 3,429 | 3,432 |
| Total | 17,596 | 17,517 | 17,379 | 17,464 | 17,517 |

Status counts: `included_A` 17,379; `included_B_not_A` 85 (49 train, 32 validation, 4 test); `included_C_only` 53 (26, 24, 3: 55 band-level holes inside the ellipse and 4 map-edge cases); `excluded_section_support` 79 (28 train, 33 validation, 18 test). Four clumps get a different map from the v1 rule under the v1.1 B order (as in option B). These numbers equal option B's all-parent counts exactly.

**Against the earlier tested products.** The new FITS of the pilot's 100 clumps (1,200 data HDUs) and option B's 151 clumps (1,812 HDUs; 14 clumps are in both) are byte-identical in every data array and mask (`tobytes`, NaN included): 0 differences. Header differences (`prior_header_differences.csv`): band, mask, ELLIPSE and BKGMASK headers are identical to option B's; against the pilot the band headers gain `MAPRULE, NINVALID, NINVELL, NEDGE, NINTER, FILLFRAC`. PRIMARY headers: `POLICY` text changed (adds "+ v1.1 (option B) + v1.2 freeze"); `STATUS` (pilot: `ok`; option B: `excluded_B`, ...) and `REASONS` take the new definitions (`included_A`, ..., B reason); added cards `POLSHA12, SAMPLE, INCL_C, REASNA, REASNB, REASNC, BUILD, FREEZE` (and `POLSHA11, INCL_A, INCL_B, NOFILL` relative to the pilot). The manifest reproduces `rule_b_all.csv` in all 93 compared per-band and per-clump columns for all 17,596 clumps: 1,636,428 cells, 0 mismatches (section, exact support bounds, chosen maps and fields, invalid / ellipse / edge / interior counts, filled fractions, verdicts, A/B/C flags, reason strings, map-rule differences). The background values, scatter, 2.0x and no-neighbour variants, peak offsets and peak values of the pilot's and option B's manifests are also identical.

### Consolidated arrays

`outputs/arrays` holds all 17,596 clumps in ascending `clump_id` order (row i of every array = row i of `index.csv`, which carries `clump_id, row, section, A/B/C flags, section support, fill counts, background flag, geometry, reasons`). All five arrays were verified against a second, independent read of the 17,596 FITS (bytes of the float arrays, masks, ellipses, background and scatter): 0 mismatches; `valid == isfinite(raw)` in all 219,950,000 cells; invalid pixels are NaN, never zero.

### Splits (new 150" footprint; counts per sample / buffer / partition)

| Sample | Buffer | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|
| A | 0' | 11,152 | 2,802 | 3,425 | 17,379 |
| A | 1' | 11,136 | 2,802 | 3,425 | 17,363 |
| A | 5' | 11,082 | 2,802 | 3,425 | 17,309 |
| **B** | 0' | 11,201 | 2,834 | 3,429 | 17,464 |
| **B** | 1' | 11,185 | 2,834 | 3,429 | 17,448 |
| **B** | 5' | 11,131 | 2,834 | 3,429 | 17,394 |
| C | 0' | 11,227 | 2,858 | 3,432 | 17,517 |
| C | 1' | 11,211 | 2,858 | 3,432 | 17,501 |
| C | 5' | 11,157 | 2,858 | 3,432 | 17,447 |

Verification (`splits/verification.json`): partitions disjoint; validation and test IDs identical across buffers; training nested (5' within 1' within 0'); A within B within C in every cell; exports equal the master flags; no component crossing sections is exported; every exported clump satisfies the sample rule and support; the buffer rule holds (distance to the nearest of l = 17 / 47 greater than the buffer); the shared-identity components equal the November ones. The ID lists are `splits/{A,B,C}/{train,validation,test}_buffer_{0,1,5}arcmin.csv`.

**Differences from the freeze record's provisional counts** (zero buffer, counted inside the November zero-buffer set): A none; B training +2 (11,199 to 11,201: clumps 18975 and 20682, outside the November set, which return under B and pass support and the identity screen), validation and test none; C training +26, validation +18, test +3 (11,201 / 2,840 / 3,429 to 11,227 / 2,858 / 3,432: the 47 November-incomplete clumps, which are inside C). Against option B's all-parent counts: none, for any sample.

**Differences from the November exports** (`split_differences.json`; the clump lists are in `split_membership_changes.csv`):

| | Nov. train | Nov. val | Nov. test | A train / val / test | B train / val / test | C train / val / test |
|---|---:|---:|---:|---|---|---|
| Buffer 0' | 11,217 | 2,855 | 3,433 | -65 / -53 / -8 | -16 / -21 / -4 (18 dropped, 2 added in train) | +10 / +3 / -1 (16, 15, 4 dropped; 26, 18, 3 added) |
| Buffer 1' | 11,199 | 2,855 | 3,433 | -63 / -53 / -8 | -14 / -21 / -4 | +12 / +3 / -1 |
| Buffer 5' | 11,144 | 2,855 | 3,433 | -62 / -53 / -8 | -13 / -21 / -4 | +13 / +3 / -1 |

Why: the strict rule (A) loses every clump with a hole at 150" (65 / 53 / 8 of the November clumps); B loses the 18 / 21 / 4 whose hole lies inside the ellipse or at a map edge, and regains 2; C loses only clumps whose larger support no longer fits the section (section-support failures at 150" + guard: 28 train, 33 validation, 18 test = 79, against 12 / 18 / 14 = 44 for the tighter November footprint) and adds the 47 incomplete clumps. The buffers are measured from the larger support box, which reaches about 0.85 arcmin closer to the meridians (median change of the distance, range 0 to 1.06): among the clumps in both the November and the new zero-buffer set, the 1' buffer removes 16 (November: 2) and the 5' buffer 70 (November: 57); in total the buffers remove 16 and 70 training clumps from every new sample at 1' and 5' (November: 18 and 73, which included clumps now removed for coverage). The training loss from 0' to 1' and 5' is identical for A, B and C.

### Catalogue inputs

The code path was validated first: assembly v2 was rebuilt from its own ID and pointer files through `catalogue_assembly.py` into scratch, and all 54 CSVs have exactly the sha256 recorded in v2's `assembly_summary.json` (`catalogue_inputs/reproduction_of_v2.json`; test `y` and `diagnostics` were compared by hash only, never read). For the new ID sets, rows present in v2 are identical to v2's in every value: `ids`, `X`, `X_core`, `y` and `diagnostics` for training and validation (all buffers), and `ids`, `X`, `X_core` for the test partition (`tests/test_catalogue_inputs.py`; test `y` / `diagnostics` rows are not compared with v2 row by row, by the discipline above: they come from the same function that reproduced v2's test files byte for byte). Row overlap with v2 (zero buffer, train / validation / test): A 11,152 / 2,802 / 3,425 of v2's 11,217 / 2,855 / 3,433 (nothing new); B 11,199 / 2,834 / 3,429 shared plus 2 new training rows (18975, 20682); C 11,201 / 2,840 / 3,429 shared plus 26 / 18 / 3 new rows. The new rows use the same code path (same functions), with v3.1 labels. Cell D, zero buffer, v3.1: B training presence-eligible 10,835 (1: 2,300; 0: 8,535), binary-class eligible 2,300; B validation presence-eligible 2,754 (1: 569; 0: 2,185), binary-class eligible 569; sample A training 10,787 presence-eligible and 2,286 binary-class eligible, validation 2,723 and 561; sample C training 10,861 and 2,306, validation 2,776 and 576 (all in the `assembly_summary.json` files; test counts are withheld).

### Normalization constants (training clumps only; samples A and B; sample C in the JSON)

All 11,152 / 11,201 training clumps (and those of the other buffers) have usable backgrounds, so none is dropped from the fit. In sample B the training pixel counts show the exclusion of filled pixels: at 250 um 28,001,606 of 28,002,500 pixels (894 filled pixels of 49 clumps excluded at buffer 0'), at 160 um 27 pixels, none at 70, 350 and 500 um.

| Sample, buffer | train clumps | band | s_band (MJy/sr) | mu_band | sigma_band | pixels |
|---|---:|---|---:|---:|---:|---:|
| A, 0' | 11,152 | 70 um | 32.2089 | 0.293189 | 1.46573 | 27,880,000 |
| | | 160 um | 108.217 | 0.294916 | 1.18649 | 27,880,000 |
| | | 250 um | 66.431 | 3.41194 | 0.578654 | 27,880,000 |
| | | 350 um | 31.052 | 3.42885 | 0.535425 | 27,880,000 |
| | | 500 um | 11.3091 | 3.44367 | 0.521305 | 27,880,000 |
| A, 1' | 11,136 | 70 um | 32.2089 | 0.293058 | 1.46536 | 27,840,000 |
| | | 160 um | 108.201 | 0.294776 | 1.18632 | 27,840,000 |
| | | 250 um | 66.4277 | 3.41213 | 0.578584 | 27,840,000 |
| | | 350 um | 31.0306 | 3.42964 | 0.535389 | 27,840,000 |
| | | 500 um | 11.2988 | 3.44467 | 0.521299 | 27,840,000 |
| A, 5' | 11,082 | 70 um | 32.2219 | 0.293095 | 1.46434 | 27,705,000 |
| | | 160 um | 108.068 | 0.294607 | 1.18678 | 27,705,000 |
| | | 250 um | 66.4006 | 3.41242 | 0.578956 | 27,705,000 |
| | | 350 um | 31.0096 | 3.43022 | 0.535777 | 27,705,000 |
| | | 500 um | 11.2879 | 3.44552 | 0.521743 | 27,705,000 |
| B, 0' | 11,201 | 70 um | 32.2486 | 0.296418 | 1.47955 | 28,002,500 |
| | | 160 um | 108.49 | 0.297426 | 1.19642 | 28,002,473 |
| | | 250 um | 66.5952 | 3.41241 | 0.583307 | 28,001,606 |
| | | 350 um | 31.1284 | 3.42923 | 0.540192 | 28,002,500 |
| | | 500 um | 11.3392 | 3.4438 | 0.525991 | 28,002,500 |
| B, 1' | 11,185 | 70 um | 32.2486 | 0.296293 | 1.4792 | 27,962,500 |
| | | 160 um | 108.393 | 0.297396 | 1.1967 | 27,962,473 |
| | | 250 um | 66.5928 | 3.41259 | 0.583243 | 27,961,606 |
| | | 350 um | 31.099 | 3.43029 | 0.540164 | 27,962,500 |
| | | 500 um | 11.3236 | 3.44526 | 0.525992 | 27,962,500 |
| B, 5' | 11,131 | 70 um | 32.2494 | 0.296383 | 1.47849 | 27,827,500 |
| | | 160 um | 108.271 | 0.297228 | 1.19716 | 27,827,473 |
| | | 250 um | 66.502 | 3.41384 | 0.583639 | 27,826,606 |
| | | 350 um | 31.0904 | 3.43048 | 0.540568 | 27,827,500 |
| | | 500 um | 11.3168 | 3.44577 | 0.526452 | 27,827,500 |

The values in the JSON carry full precision. As an integration check (`tests/test_normalization_and_loader.py`), the normalised bands of sample A's training images loaded with `load_inputs` have mean 0 and standard deviation 1 per band over their valid pixels to 5e-5. `load_inputs` was tested on training and validation only: shapes (6 layers for A, 7 for B and C), finite values, label masks and alignment with the catalogue-input files, task selection, `drop_ellipse` / `drop_validity`, fill counts and the test lock.

### Checks (all 17,596 clumps, builder side)

`automatic_checks.json`: all 20 checks pass for all 17,596 clumps (0 failures): file opens; 13 HDUs, 50 x 50, dtypes; identical WCS in every HDU (keywords and pixel-to-sky arrays); centre within 0.01"; orientation; 3.0" pixels and 150" edges; units MJy/sr; mask equals `isfinite` and invalid pixels are NaN; one source map per band equal to the manifest; re-sampling only that map reproduces every pixel and mask; the independent manual-formula bilinear spot check (25 valid pixels per band on every clump: 2,199,500 pixels, a different coordinate path from the builder's; maximum error 1.2e-7 against the size of the interpolated inputs, v1.1 C); no duplicate clump or band arrays; checksums; ELLIPSE and BKGMASK re-derived from the parent table; header, manifest and parent table agree; policy hashes; no empty band; A / B / C flags re-derived from the stored masks and edge counts, with nesting; section and support re-derived (exact support bounds). The test-section clumps are included in all of this and counted (3,450 clumps extracted and checked: 3,425 / 3,429 / 3,432 in A / B / C; 18 fail section support).

Flags (reported, nobody excluded; counts for train / validation / test over all parents; the A / B / C breakdowns are in the JSON): negative pixel after subtraction at 70 or 160 um 11,255 / 2,891 / 3,450 (every clump; carries no information); brightest pixel more than 15" from the centre at 350 um 5,439 / 1,460 / 1,540, in any band 9,473 / 2,512 / 2,861; another parent centre in the field 3,692 / 1,003 / 990; extreme brightness (placeholder threshold) 89 / 53 / 17 (sample B: 68 / 35 / 15); more than 5% of a band filled 3 / 6 / 2 (all in C only; sample B: 2 validation clumps, the 7831 and 7848 of option B, 9.2% and 7.8% at 250 um); background insufficient 0. Maximum filled fraction in B: 2.4% training, 9.2% validation, 0.6% test; in C: 17.0%, 23.8%, 43.4%. Clumps with any filled band: B 49 / 32 / 4, C 75 / 56 / 7, A none.

**Determinism** (`determinism_check.json`): 200 random clumps (seed 20261127; 128 train, 28 validation, 44 test) rebuilt in shuffled order with 3 workers: 200 of 200 FITS identical (every data array byte for byte, every header card keyword and value including DATASUM) and 200 of 200 manifest rows identical to the rows written during the build. The CHECKSUM card values are excluded from the comparison, because astropy's HDU checksum covers the card text including its comment, which holds the write time; each rebuilt file's own checksums are verified instead. A first run of this check failed for that reason alone (data and manifest identical; every header differed in the CHECKSUM value) and the comparison was corrected before the final run.

**Tests** (`tests.log`, verbatim): 80 passed, 0 failed, 0 skipped. They cover the inclusion rules and nesting, the policy-hash guard, rebuild bit-identity for each sample class, restart logic (truncated, stale and corrupted files are rejected; torn JSONL line), the manifest against `rule_b_all.csv` and the prior runs, arrays against the FITS, splits against the `build_splits.py` functions, the byte-identical reproduction of v2, row identity with v2, the normalization definitions against a brute-force loop (including the exclusion of filled pixels and of non-training rows), the loader, the sheet selection, and the test-partition discipline (static scan of the scripts; the loader lock; no test clump on any sheet).

### Test summary (counts only)

3,450 test-section clumps extracted and checked (all 20 checks pass); 3,425 / 3,429 / 3,432 in A / B / C; 3,429 test IDs at every buffer for B. 4 test clumps in B have filled pixels (maximum 0.6% of a band); 2 test clumps are in C with more than 5% of a band filled; 17 test clumps carry the extreme-brightness flag. No test image was displayed, no test label was read for analysis, and no test pixel entered a constant or a threshold.

### By-eye pass by the author (all 28 sheet pages opened; no labels; not the user's review)

Representative pages (100 clumps): ellipses follow the compact emission in the SPIRE bands; none of the 100 images is empty, flipped or visibly off-centre; neighbouring parents are marked on neighbouring sources; I saw no NaN patch and no step or seam on the 12 pages; many 70 um panels are noise-dominated after subtraction (the asinh stretch exaggerates it), and several targets are very large or elongated and extend beyond the 150" field (for example 7512, 16811). Flagged pages (141 clumps): the extremely bright compact sources are saturated at the display stretch but centred; NaN patches (cyan) lie on the brightest compact emission, on or beside the target ellipse in the C-only clumps (for example 5302, 7433, 10746, 12603, 18244) and near neighbouring sources in the B clumps; the largest cover hundreds of pixels (7841, 6547, 22947, 22962, 7831); the layout of all pages was legible without change. This is a first impression, not the formal pass / question / fail scoring of v1 s10; `KEY_unblinded.csv` is the only place with labels and was not opened before the pass.

## Timing, resources and disk

Wall times: tile-validity cache fill 27.5 s (9 workers); extraction 00:44:48 to 01:02:54 (18 min 6 s, three pool incarnations; 8,316 clumps in the last one); arrays 70 s; splits 15 s; catalogue inputs 19 s; normalization 20 s; automatic checks 9.5 min (4 workers); determinism 23 s; tests 22 s; sheets 20 s; provenance 1.5 min; the whole job from reading the specification to this README took about 1 h 10 min. Each extraction worker keeps at most 8 source tiles in memory (memory use was not measured). Disk used by the run directory: 3.6 GB (cutouts 2.2 GB, arrays 1.1 GB, catalogue inputs 116 MB, `progress/manifest_rows.jsonl` 96 MB, manifest 31 MB, splits 32 MB, sheets 12 MB); the tile-validity cache (111 MB) is outside, in the session scratch directory. Worker counts and CPU measurements: `outputs/progress/cpu_cap.log`, `resource_cap.json`, `provenance.json`.

## Deviations, literal readings and things not done

1. **Independent check not done.** The v1 s10 independent recomputation (at least 64 clumps, by code that does not import the builder) and the formal by-eye scoring are for a different agent and the user. The spot check here uses the pilot's independent bilinear formula but shares the library's source-validity definition.
2. **Test-label discipline.** Test `y_` and `diagnostics_` rows are not compared with v2 row by row; the equivalence rests on the byte-identical reproduction of all 54 v2 files by hash and on row identity for the other partitions and files. `y_test` and `diagnostics_test` of the new samples were written by the same code and never opened by this run, not even for their headers.
3. **Slim split exports** (no Elia columns, no labels), different reason token for the coverage exclusion, and `EXPECTED_SPLIT_DELTAS` set to the actual number of affected clumps per partition (the affected set is verified by v2's own code).
4. **`cutouts_*.csv` semantics** for B and C rows with filled bands (coverage flag False, A reason), described above.
5. **Extreme-brightness threshold** is a placeholder (the spec gives none), fitted on training clumps of sample B.
6. **Sheets enumerate only the information-bearing flags** (the three near-universal flags are counted, not shown). The representative draw adds 10 random cells to 5 per cell to make 100.
7. **Normalization:** `s_band` uses the header `BKGSIG` of all five bands (SPIRE background scatter is measured although SPIRE is not subtracted); constants for sample C are an addition; clumps with a withheld background would be excluded from the fit (there are none).
8. **Exact float parsing.** A first run of the section-support re-derivation failed 12,667 of 17,596 clumps only because pandas' default float parser does not round-trip the support bounds written to CSV (the bounds themselves were identical to the last bit in the JSONL record and are independent of chunking). Every consumer of the manifest now reads it with `float_precision="round_trip"`; the arrays, splits, catalogue inputs, constants and checks were rebuilt and rerun afterwards. The catalogue inputs and the ID sets were unchanged; the split exports changed only in the last digits of the support bounds. The final numbers above are from the rerun.
9. **Pool restarts:** the extraction ran with 9, then 6, then 4 workers (CPU cap); determinism confirms the outputs do not depend on it. The three pool incarnations all wrote with the same code fingerprint (`BUILD` card `6fbcbfb5beae63a1`).
10. **PACS conversion** uses the nominal pixel area, as in v1, the pilot and option B (no TAN area correction); beam sizes are nominal; no beam matching. The cause of the NaN holes at 250 um remains unexplained (spec freeze, point 5); the bright-clump loss under B is a stated limitation of every B result: it is unchanged here because the samples equal option B's.
11. **Provenance** was written before this README and therefore does not list it (nor itself).
12. **Not done:** the independent check; the formal scoring; the field-recognition and brightness controls of spec v1 s9 (they need models or are analyses of train / validation inputs and were not requested here); re-running the catalogue models; any model training; `Reviews/AUTHORSHIP.md` (outside the write scope); git (read-only queries only). The 126 of 130 source maps used for extraction were hashed in full for `provenance.json` and match the download manifests.
