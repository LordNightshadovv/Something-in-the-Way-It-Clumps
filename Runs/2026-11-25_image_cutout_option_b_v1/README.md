# Hi-GAL image cutouts, option B (missing-pixel rule): whole-sample measurement and affected-clump extraction

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-25.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output in this directory and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote [policy v1.1](../../Policies/image_cutout_policy_v1_1.md), the [v1 base specification](../../Policies/image_cutout_policy_v1.md) and the task brief). The pilot code that this run imports was written by an earlier Claude Sonnet subagent ([pilot run](../2026-11-25_image_cutout_pilot_v1/README.md)). The user has not yet looked at the sheets.
Independence: implementation, builder-side checks and measurements by the same agent. NOT an independent check. `scripts/run_checks.py` contains a second implementation of the edge rule (explicit weights and breadth-first search) but it was written by the same agent. The independent recomputation required by spec v1 s.10 (at least 64 clumps, by code that does not import the builder) is still to be done by a different agent.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this run may write only inside this directory); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-25, Claude Sonnet subagent: initial version.

## What this is

Policy v1.1 replaces the strict main-sample rule (every band fully valid) by "option B": a clump is kept if no pixel whose centre lies inside the FWHM ellipse is invalid in any band, and no missing pixel is connected to the unobserved exterior of the source map. This run (1) evaluates strict (A), option B and option C for **all 17,596 parents** from source-map validity alone (no pixel values, no labels, no images), (2) measures how bright the lost clumps are, (3) extracts the 151 train/validation clumps that matter (131 incomplete at 150 arcsec, 20 bright complete ones) in the pilot FITS format with NaN kept, with the code that makes the seven-channel model input, and (4) makes blinded contact sheets and a test suite. **Normalization is not fitted anywhere in this run.**

Nothing outside this directory was changed. The pilot library (`Runs/2026-11-25_image_cutout_pilot_v1/scripts/cutout_lib.py`, `coverage_all.py`, `build_pilot.py`) is imported read-only. The tile-validity cache (about 110 MB; 130 maps) lives outside the run in the session scratch directory; it was copied from the pilot's cache, every one of its 130 signatures was checked against the source files and five tiles were recomputed from the source maps and found bit-identical (`outputs/checks.json`).

**Test section (l >= 47).** Only validity of source maps at test-clump positions was used (`rule_b_all.py` never reads or interpolates a pixel value: it loads the boolean validity masks only). No test y_ file was opened; the Elia flux table was reduced to l < 47 parent ids immediately after reading; the v1 master catalogue was read in two passes so that rows with l >= 47 are skipped by the CSV parser; no test cutout was extracted, no test image viewed; `affected_manifest.csv`, the sheets, `loss_*` tables and `cutouts/` contain only l < 47. `run_checks.py` verifies this.

## How to rebuild

```bash
cd "<project root>"                       # the Astro x AI directory
export PYTHONDONTWRITEBYTECODE=1
PY=/Users/vold/opt/anaconda3/bin/python
R=Runs/2026-11-25_image_cutout_option_b_v1
CACHE=<scratch>/ob_cache                  # copy of the pilot's tile-validity cache (valid_*.npz); signatures are re-checked;
                                          # a missing or stale tile is recomputed (about 13 s per PACS tile, 8 workers)
WORK=<scratch>/ob_work                    # per-band checkpoints (restartable)
$PY $R/scripts/rule_b_all.py        --cache-dir $CACHE --work-dir $WORK   # ~70 s; outputs/rule_b_all.csv, rule_b_candidates.csv.gz, rule_b_summary.json, nov_incomplete_47.csv
$PY $R/scripts/loss_by_brightness.py                                      # l < 47 only; loss_by_brightness.json, loss_top_tail_table.csv, loss_flux_quantiles.csv, affected_clumps_*.csv
$PY $R/scripts/build_affected.py    --cache-dir $CACHE                    # ~15 s; outputs/cutouts, affected_manifest.csv, affected_selection.csv
$PY $R/scripts/make_sheets.py                                             # outputs/sheets (17 PNG pages, KEY_unblinded.csv)
$PY $R/scripts/run_checks.py        --cache-dir $CACHE --scratch <scratch> # 17 checks incl. pytest; outputs/checks.json, tests.log
$PY $R/scripts/make_provenance.py   --cache-dir $CACHE                    # outputs/provenance.json
OPTION_B_CACHE_DIR=$CACHE $PY -m pytest -p no:cacheprovider --basetemp=<scratch>/pt $R/tests
```

Every output is written atomically (temporary file, then rename). `rule_b_all.py` checkpoints each band's candidate table in `--work-dir` (tagged with the hashes of the inputs and scripts); after an interruption the same command resumes. All other steps take under a minute and are simply repeated. A rerun of `rule_b_all.py` into a scratch directory gave byte-identical `rule_b_all.csv`, `rule_b_candidates.csv.gz` and `nov_incomplete_47.csv` and an identical summary (apart from the elapsed time); a rerun of `build_affected.py` gave identical data arrays (1,812) and headers in all 151 FITS files, apart from the CHECKSUM and DATASUM cards (the checksum comment holds a timestamp).

## Files

| Path | Content |
|---|---|
| `scripts/option_b_lib.py` | shared library: source-pixel exterior labelling, edge/interior classification of invalid grid pixels, validity-only candidate evaluation (vectorised), section-B map choice, builder-side assembly, the FITS writer (pilot layout plus option-B cards) |
| `scripts/rule_b_all.py` | strict / B / C for all 17,596 parents; summary; reconciliation with the pilot; the 47 November-incomplete clumps |
| `scripts/loss_by_brightness.py` | brightness of the lost clumps (l < 47), exact intervals, cell-D composition |
| `scripts/model_input.py` | seven-channel model input (nearest-valid fill, background subtraction at 70/160, ellipse, validity), filled-pixel masks, statistics that ignore filled pixels |
| `scripts/build_affected.py` | extraction of the 131 + 20 clumps; manifest |
| `scripts/make_sheets.py`, `scripts/run_checks.py`, `scripts/make_provenance.py` | sheets; verification; hashes |
| `tests/` | 30 pytest tests (`synth.py` is adapted from the pilot's synthetic sky) |
| `outputs/rule_b_all.csv` | one row per parent: per band chosen map, field, rule used, v1-rule map, invalid counts (field, ellipse, edge, interior, 4-connectivity edge), fill fraction, verdicts, reasons, section support, identity component, partitions |
| `outputs/rule_b_candidates.csv.gz` | one row per (parent, band, candidate map): n_valid, n_invalid_ellipse, n_edge, n_interior (166,226 rows) |
| `outputs/rule_b_summary.json`, `nov_incomplete_47.csv` | all counts below; the 47 clumps |
| `outputs/loss_by_brightness.json`, `loss_top_tail_table.csv`, `loss_flux_quantiles.csv`, `affected_clumps_l_lt_47_with_flux_and_labels.csv` | brightness and composition |
| `outputs/cutouts/clump_XXXXX.fits` | 151 FITS in the pilot layout (`B70..B500` float32 MJy/sr unsubtracted with NaN where invalid, `M70..M500`, `ELLIPSE`, `BKGMASK`, CHECKSUM/DATASUM), extra cards `MAPRULE NINVALID NINVELL NEDGE NINTER FILLFRAC`, `INCL_A INCL_B NOFILL` |
| `outputs/affected_manifest.csv`, `affected_selection.csv`, `affected_build_summary.json` | what was extracted and why; no labels |
| `outputs/sheets/` | 17 blinded pages (9 recovered, 6 excluded, 2 bright) and `KEY_unblinded.csv` (labels) |
| `outputs/checks.json`, `tests.log`, `provenance.json`, `*.log` | 17 checks; verbatim pytest log; hashes; run logs |

## Definitions and the literal readings taken

- **Strict (A)**: every band has one source map that covers all 2,500 grid pixels (the pilot's `single_complete`), and the section support (150" + 29.7" guard) lies inside the centre's section. Reproduced exactly (see reconciliation).
- **Option B (A.1, A.2)**: for the chosen map of **every** band: no invalid grid pixel with its centre inside the target FWHM ellipse (boundary inclusive, `ellipse_inside` with 1e-12 tolerance, as for the ellipse channel), and no invalid grid pixel connected to the unobserved exterior; plus the section support. Rule 1 (the ellipse) is evaluated on the 50 x 50 grid, not on the source map.
- **Exterior and edge (A.2), at source-pixel level.** Source validity is `(coverage > 0) & isfinite(image)` (pilot/v1). The invalid source pixels form connected components under 8-connectivity; a component that contains a pixel of the outermost ring of the array is *exterior* (together with everything outside the array); any other invalid component is an *interior hole*. A grid pixel is invalid when its bilinear validity weight is below 1 - 1e-6; it is **edge** when any of the four source pixels of its bilinear stencil with weight above 2.5e-7 (= (1 - threshold)/4, so that at least one corner of every invalid pixel qualifies) lies outside the array or in the exterior, otherwise it is an **interior hole pixel**. A clump fails rule 2 (`map_edge`) if any band's chosen map has an edge grid pixel anywhere in the field. This differs from the pilot's cutout-level class (a grid-level component touching the outer ring of the 50 x 50 field), which is why clump 5134 (pilot: `edge_and_hole`) is an interior hole here. 4-connectivity was run as a sensitivity: no clump decision changes (`connectivity_sensitivity_4_vs_8`).
- **Map choice (v1 s.4 and v1.1 B).** Candidate maps for a parent and band: nominal field longitude within 4 deg and at least one grid-pixel centre inside the array (the pilot's window and rule). If any candidate is complete, the complete one with the nearest nominal longitude (ties: lower) is used, as in v1; section B applies only when **no** map is complete in that band (per band, not per clump): fewest invalid pixels inside the ellipse, then most valid pixels in the field, then nearest field longitude, then lowest field longitude. A map with no valid pixel is never chosen. The v1/pilot rule's map (nearest complete, else most valid pixels, then nearest, then lowest longitude) is recorded in `v1_map_*` and `map_differs_v1_*`. Section B does not look at the edge rule: a map with fewer in-ellipse holes is chosen even if it has an edge region; `n_cand_B_pass_*` and `B_rescued_by_other_map` record whether a different candidate would have passed (never the case).
- **Option C** is counted as every clump that passes section support (what the brief says). Because a band without any valid pixel cannot be filled, `option_C_fillable` additionally requires at least one valid pixel in every band; the two numbers are equal (no such band exists).
- **Section partitions**: validation 10 <= l < 17, training 17 <= l < 47, test 47 <= l <= 60 over all 17,596 parents (centre rule), and, separately, the 17,505 zero-buffer clumps of `ids_*_buffer_0arcmin.csv` by their own partition. The shared-identity rule uses `component_members.csv` of the spatial run.
- **Fill** (`model_input.py`): each invalid pixel takes the value of the nearest valid pixel of the same band in the 50 x 50 field, Euclidean distance in pixel units, ties to the lowest row and then the lowest column (the first minimum over the valid pixels in row-major order). A band with no valid pixel raises an error. The fill is applied before background subtraction (the background comes from the FITS header `BKGVAL`, measured by the builder from valid pixels only); the subtraction is a constant, so the order does not change the values. Output is float32, **before asinh, no normalization constants**.
- **Filled fraction** is counted in grid pixels (n_invalid / 2,500), which includes the grid pixels whose bilinear stencil touches a source hole. "Greater than 5 %" is strict.
- **Loss definitions** (`loss_by_brightness.py`): *overall* = not included under the rule (coverage or section support), as in the pilot; *coverage only* = fails the rule's coverage test, whatever the section support. Brightness quantities: Elia f250, f350, f70 (Jy), mass (positive values only; negative masses are unphysical fits), and the v1 cutout maxima at 70 and 250 um from the pilot (l < 47 only). The top 1 % / 5 % are taken within the l < 47 parents that have a finite value (f70 and mass have missing values: n = 5,145 and 12,580 of 14,146), threshold = the (1 - fraction) quantile, `>=`. Intervals are exact (Clopper-Pearson) 95 %.
- **Labels**: primary source `Runs/2026-11-21_model_ready_assembly_v2/outputs/y_{train,validation}_buffer_0arcmin.csv` (v3.1 presence labels, zero-buffer clumps only; the test file is never opened); for clumps outside the zero-buffer set (including 44 of the 47 November-incomplete clumps) the v1 master catalogue `Runs/2026-11-15_spatial_datasets_v1/outputs/master_spatial_catalogue.csv`, whose cell-D columns hold the **v3** presence labels. "Combined" below = v3.1 y_ where the clump is in the zero-buffer set, else the master (v3). Presence-eligible = non-null presence; binary-eligible = non-null binary class (binary class exists only for presence-1 clumps). v3 and v3.1 differ for 8 clumps with l < 47 (presence 0 to null: 5044, 5095, 7882, 7930, 7934, 8468, 21187, 23031) and nowhere else on these 14,072 clumps (binary class and all other presence values agree).
- **Bright complete clumps** (`bright70`, `bright250`): zero-buffer, strict-complete, section support passes, l < 47, not pilot clumps, ranked by the v1 cutout maximum (pilot statistics); a clump taken at 70 um is skipped at 250 um. "Incomplete in any band at 150 arcsec" = no single complete map in at least one band (131 clumps with l < 47, 14 of them pilot clumps), including clumps outside the zero-buffer set.

## Results

**Whole sample, counts from validity only.** Rows: partition by centre longitude over all 17,596 parents; then the zero-buffer set (17,505). A = strict, B = option B, C = option C; "+B" = B minus A (clumps that return).

| Partition (all parents) | n | section support | A | B | C | +B | B-excluded for coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 2,891 | 2,858 | 2,802 | 2,834 | 2,858 | +32 | 24 (21 hole in ellipse, 3 map edge) |
| training | 11,255 | 11,227 | 11,152 | 11,201 | 11,227 | +49 | 26 (hole in ellipse) |
| test (counts only) | 3,450 | 3,432 | 3,425 | 3,429 | 3,432 | +4 | 3 (hole in ellipse) |
| total | 17,596 | 17,517 | 17,379 | 17,464 | 17,517 | +85 | 53 |

| Partition (zero-buffer set) | n | A | B | C | +B |
|---|---:|---:|---:|---:|---:|
| validation | 2,855 | 2,802 | 2,834 | 2,840 | +32 |
| training | 11,217 | 11,152 | 11,199 | 11,201 | +47 |
| test (counts only) | 3,433 | 3,425 | 3,429 | 3,429 | +4 |
| total | 17,505 | 17,379 | 17,462 | 17,470 | +83 |

Section support alone removes 33 / 28 / 18 parents (79; 35 in the zero-buffer set, as in the pilot). Option B excludes 53 clumps for coverage over all sections: 50 for a hole inside the ellipse (55 band-level failures: 250 um 49, 350 um 4, 160 um 2), 3 only for a missing region connected to the map edge (all validation, at 70 and 160 um). The difference between B and C is therefore these 53 clumps; C would need heavy fills for them (largest filled fraction: 23.8 % validation, 17.0 % training, 43.4 % test).

**Reconciliation with the pilot.** The strict result equals the pilot exactly: zero-buffer main sample 17,379 = 11,152 training / 2,802 validation / 3,425 test; all 17,596 parents: 17,379 as well (the 91 non-zero-buffer clumps all fail strict or section support). Agreement per parent and band (0 mismatches over 17,596 x 5): single-map completeness, field of the chosen complete map, number of pixels missing in every map, section support and section. No difference needs explaining.

**The 47 November-incomplete clumps** (18 validation, 26 training, 3 test): **2 return under B**, both training (18975 and 20682; neither is in the zero-buffer set; hole of 16 and 15 grid pixels at 250 um, outside the ellipse); both pass the section support. Validation 0 of 18 return, test 0 of 3 (counts only). The others fail because of a hole inside the ellipse (45 of 47 clumps; no map-edge failure among them). No returning clump is in a shared-identity component that spans sections; in fact none of the 17,596 parents is (`shared_identity_crosses_sections` is False for all). Strict returns none of the 47, as expected.

**Losses by band** (all parents; strict-incomplete / hole in ellipse / map edge; a clump can appear in several bands):

| Band | strict incomplete | hole in ellipse | map edge | has holes but passes B | map differs from v1 rule |
|---|---:|---:|---:|---:|---:|
| 70 um | 6 | 0 | 1 | 5 | 0 |
| 160 um | 16 | 2 | 3 | 11 | 0 |
| 250 um | 127 | 49 | 0 | 78 | 4 |
| 350 um | 7 | 4 | 0 | 3 | 2 |
| 500 um | 6 | 0 | 0 | 6 | 0 |

Per partition: 250 um accounts for 53 / 68 / 6 strict failures in validation / training / test. Details in `rule_b_summary.json` (`per_band_losses_all_parents_by_section`).

**Map-choice changes (section B vs the v1 rule).** The B ordering is applied (no complete map in the band) in 162 parent-bands; it **picks a different map from the v1 rule in 6 of them, in 4 clumps** (250 um in 4 clumps, 350 um in 2; 2 validation, 2 test). None of them changes an inclusion: all four fail B under either map (`clumps_where_inclusion_under_B_changes_because_of_map_choice` = 0). The two validation clumps are 5125 (3 ellipse pixels at 250 um with the B map, 118 invalid) and 6021 (6 ellipse pixels, 177 invalid). In no case would another candidate map have rescued a B-excluded clump.

**Filled-fraction flags (> 5 % of a band filled).** Option B keeps: validation 2 of 2,834 (clumps 7831 and 7848, both at 250 um: 231 and 195 grid pixels, 9.2 % and 7.8 %), training 0 of 11,201 (largest 2.4 %), test 0 of 3,429 (largest 0.6 %). Clumps with any filled pixel under B: 32 / 49 / 4 (of which 23 / 40 / 4 are below 1 %). Option C: 6 / 3 / 2 clumps flagged (validation / training / test), max filled 23.8 % / 17.0 % / 43.4 %.

**Brightness of the lost clumps (l < 47).** Population: all 14,146 parents with l < 47 (the 14,072 of them in the zero-buffer set are in the JSON as a second population). "Lost, overall" includes the section-support failures (identical for A, B, C: 61 clumps); "coverage only" removes them. Fraction of the brightest 1 % / 5 % lost (k / n, exact 95 % interval):

| Quantity | tail (n) | A overall | B overall | C overall | A coverage only | B coverage only |
|---|---|---|---|---|---|---|
| f250 | top 1 % (142) | 52 = 36.6 % [28.7, 45.1] | 39 = 27.5 % [20.3, 35.6] | 0 = 0.0 % [0.0, 2.6] | 36.6 % | 27.5 % |
| f250 | top 5 % (708) | 82 = 11.6 % [9.3, 14.2] | 45 = 6.4 % [4.7, 8.4] | 3 = 0.4 % [0.1, 1.2] | 79 = 11.2 % [8.9, 13.7] | 42 = 5.9 % [4.3, 7.9] |
| f350 | top 1 % (142) | 51 = 35.9 % [28.0, 44.4] | 36 = 25.4 % [18.4, 33.3] | 0 = 0.0 % [0.0, 2.6] | 35.9 % | 25.4 % |
| f350 | top 5 % (708) | 80 = 11.3 % [9.1, 13.9] | 46 = 6.5 % [4.8, 8.6] | 5 = 0.7 % [0.2, 1.6] | 75 = 10.6 % [8.4, 13.1] | 41 = 5.8 % [4.2, 7.8] |
| f70 | top 1 % (52) | 23 = 44.2 % [30.5, 58.7] | 22 = 42.3 % [28.7, 56.8] | 0 = 0.0 % [0.0, 6.8] | 44.2 % | 42.3 % |
| f70 | top 5 % (258) | 42 = 16.3 % [12.0, 21.4] | 31 = 12.0 % [8.3, 16.6] | 0 = 0.0 % [0.0, 1.4] | 16.3 % | 12.0 % |
| mass (> 0) | top 1 % (126) | 11 = 8.7 % [4.4, 15.1] | 8 = 6.3 % [2.8, 12.1] | 2 = 1.6 % [0.2, 5.6] | 9 = 7.1 % [3.3, 13.1] | 6 = 4.8 % [1.8, 10.1] |
| mass (> 0) | top 5 % (629) | 22 = 3.5 % [2.2, 5.2] | 17 = 2.7 % [1.6, 4.3] | 4 = 0.6 % [0.2, 1.6] | 18 = 2.9 % [1.7, 4.5] | 13 = 2.1 % [1.1, 3.5] |

Overall loss rate (all l < 47): A 192 (1.36 %, [1.17, 1.56]), B 111 (0.78 %), C 61 (0.43 %); coverage only: A 131 (0.93 %), B 50 (0.35 %), C 0. Within the zero-buffer set (14,072; it already lacks the 44 November-excluded clumps) the same quantity looks much smaller: top 1 % of f250 lost under A 18 / 141 (12.8 %, [7.7, 19.4]), under B 4 / 141 (2.8 %, [0.8, 7.1]); this is **not** the loss of the brightest clumps relative to the catalogue, because the clumps removed in November are not in its denominator. Excluded versus retained (coverage only, f250 in Jy, l < 47): strict-excluded n = 131, median 139 [quartiles 20, 561; 95th pct 1,065] versus retained n = 14,015, median 9.5 [5.4, 18.1; 66.5]; B-excluded n = 50, median 607 [414, 923; 1,308] versus retained n = 14,096, median 9.6; f70: strict-excluded n = 85 median 130 versus retained n = 5,060 median 4.1; B-excluded n = 42 median 579 versus 4.1 (`loss_flux_quantiles.csv`). Option B therefore removes fewer bright clumps than strict (about a quarter fewer of the brightest 1 %), but still loses about a quarter of the brightest 1 % in f250 and f350 and about 42 % of the brightest 1 % at 70 um. The bright clumps that remain lost are those with a hole on the target itself, so the exclusion stays a selection effect that must be reported with every image result. The 81 clumps recovered by B are brighter than typical but fainter than the ones that stay lost: median f250 59 Jy (quartiles 11 and 171; median percentile rank 0.94 among the l < 47 parents; 37 of them are in the top 5 % and 13 in the top 1 %, which is exactly the 52 - 39 the top-1 % row gains) against 607 Jy (quartiles 414 and 923; median rank 0.997) for the 50 that B excludes.

**Cell D composition (l < 47; combined source; sample sizes shown; exact 95 % intervals).** Base rates over all 14,146 parents: presence-1 21.1 % [20.4, 21.8] of 13,697 presence-eligible; binary class 1 is 41.0 % [39.2, 42.8] of 2,892 binary-eligible.

| Set | clumps | presence-eligible | presence 1 | binary-eligible | binary class 1 |
|---|---:|---:|---|---:|---|
| retained under A | 13,954 | 13,510 | 21.1 % [20.4, 21.8] | 2,847 | 41.2 % [39.4, 43.0] |
| excluded by A (coverage) | 131 | 127 | 27.6 % [20.0, 36.2] (35) | 35 | 17.1 % [6.6, 33.6] (6) |
| excluded by B (coverage) | 50 | 48 | 27.1 % [15.3, 41.8] (13) | 13 | 7.7 % [0.2, 36.0] (1) |
| recovered by B (B and not A) | 81 | 79 | 27.8 % [18.3, 39.1] (22) | 22 | 22.7 % [7.8, 45.4] (5) |
| November-incomplete, l < 47 | 44 | 42 | 35.7 % [21.6, 52.0] (15) | 15 | 13.3 % [1.7, 40.5] (2) |
| of these, returning under B | 2 | 2 | 2 of 2 | 2 | 1 of 2 |

The coverage-excluded and recovered clumps have a presence-1 share a few points above the base rate, and every interval except the November one (lower bound 21.6 %, just above 21.1 %) includes it. The binary-class-1 share is lower (17 % for A-excluded, 8 % for B-excluded, 13 % for the November clumps, 23 % for the recovered, against 41.0 %); the samples are small (35, 13, 15, 22), the intervals wide, and the exact intervals of the first three (upper bounds 33.6 %, 36.0 %, 40.5 %) lie just below the base-rate point estimate while the recovered one includes it. These are descriptive intervals, not tests, and the base rate has its own uncertainty. Labels from the v3.1 y_ files alone (zero-buffer clumps): A-excluded 87 (presence 1: 20 of 85; class 1: 4 of 20), B-excluded 8 (0 of 8), recovered 79 (20 of 77; 4 of 20); the 44 November-excluded clumps are not in those files and use v3 labels from the master (15 of 42 presence 1; 2 of 15 class 1). The 8 clumps whose presence differs between v3 and v3.1 are in the zero-buffer set; the combined composition uses v3.1 for them.

**Affected-clump extraction (`build_affected.py`).** 151 clumps: 131 incomplete at 150 arcsec (81 included under B and recovered over strict, 50 excluded under B), 10 brightest complete at 70 um, 10 at 250 um (all strict-complete). All 151 files verify (checksums, mask = isfinite, NaN not zero, `NOFILL`); the builder agrees with the validity-only table on every band (chosen map, invalid counts, ellipse, edge). The 101 kept clumps produce finite seven-channel inputs whose validity channel is 0 exactly where a band was filled; reading and filling never changes a file. Each clump's section is training or validation; 79 of the 81 recovered clumps are in the zero-buffer set. Rebuilding all 100 pilot clumps with this builder gives bit-identical pixels (500 of 500 band arrays and masks, plus ellipse and background-geometry masks); every pilot band uses the pilot's map under the B ordering.

**Checks and tests.** `outputs/checks.json`: 17 of 17 checks pass (cache, integrity and invariants, pilot reconciliation, independent recomputation of 340 clump-bands for 68 clumps with explicit weights and a breadth-first search, builder-versus-table for 150 random clumps, pilot rebuild, FITS and model input, test-section guard, pytest). `outputs/tests.log`: 30 passed, 0 failed, 0 skipped (fill ties and determinism, valid pixels untouched, no NaN as a fill, statistics ignoring filled pixels, the ellipse rule on inside / outside / boundary pixels, edge versus interior on synthetic maps, map-choice order, validity channel, strict regression on the pilot's 100 clumps, bit-identical rebuild of complete pilot bands).

## By-eye pass by the author (not the user's review)

All 17 sheet pages were opened and looked at, without the key. Seen: the cyan NaN patches in the recovered clumps are small (a handful to about 80 pixels, two of about 200) and sit at or near neighbouring sources, in the field corners or next to the field edge, outside the target ellipse; the nearest-valid fill produces smooth plateaus without obvious artefacts at the displayed stretch (a fill cannot recover structure, only copies neighbours). In the excluded clumps most 250 um patches lie on the compact emission of the target itself (the brightest pixels), a few are large irregular regions (hundreds of pixels at 250 and 350 um, and at 70 to 500 um in one case) next to the ellipse, and three clumps are excluded because of small invalid regions at the corner of the 70 and 160 um panels. The 20 bright complete clumps are compact, centred sources with no invalid pixel. Many 70 um panels remain noise-dominated after subtraction. This is a first impression without labels, not a pass/question/fail scoring; `KEY_unblinded.csv` is the only place with labels.

## Limits and things not done

- No independent check (spec v1 s.10) and no user review; "pilot passes" and any freeze of v1.1 cannot be declared by this run. The policy remains unfrozen.
- Not done here: the section-D re-runs (split exports, catalogue inputs and models on the same IDs, buffers, field-recognition and brightness controls); only the section-support rule and the identity components were evaluated, and no catalogue model was touched.
- Pixel values were read only for clumps with l < 47 (151 clumps for the product, 150 random clumps in a check, the 100 pilot clumps). Test-section clumps appear only in validity-based counts. By design there is no brightness statistic for any test clump, so the loss of bright test clumps is not measured.
- The cause of the NaN pixels at 250 um (zero coverage inside covered area) remains unestablished; the bright-clump loss is reported as a selection effect, not explained.
- The 4-degree candidate window, the stencil-weight threshold (2.5e-7) and 8-connectivity for the exterior are implementation choices (the first from the pilot); 4-connectivity changes no decision.
- The source-map validity cache is outside the run (scratch). It was verified against the source maps (see above) but a reader without it must rebuild it (about 50 s with 8 workers if the gzipped coverage reads are as fast as here).
- PACS conversion uses the nominal pixel area as in v1 and the pilot (no TAN area correction). Beam sizes are nominal; there is no beam matching.
- `Reviews/AUTHORSHIP.md` was not updated.
