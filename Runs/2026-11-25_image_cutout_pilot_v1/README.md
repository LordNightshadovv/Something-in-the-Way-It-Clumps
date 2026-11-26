# Hi-GAL 150-arcsec image-cutout pilot v1 (100 clumps)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-25.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session; the session was interrupted once and resumed by the supervisor the same day).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output in this directory and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote [the policy](../../Policies/image_cutout_policy_v1.md) and the task brief). The user has not yet looked at the sheets.
Independence: implementation, builder-side checks and diagnostics by the same agent. NOT an independent check: the independent recomputation required by spec s.10 (at least 64 clumps, by code that does not import the builder) is to be done by a different agent and is not part of this run.
Attribution evidence: current session and spawn brief; write records of this session.
Revision history: 2026-11-25, Claude Sonnet subagent: initial version (provenance written 15:17). 2026-11-25, same agent, after a shutdown and a supervisor request: added the rebuild comparison, the test log, the bright-clump analysis (`brightness_loss.py`, per-clump hole table) and the "Build record" section; corrected one wrong statement (clump 17084's best bilinear weight is 0.944, not 0.99915); updated the file table and timings; regenerated `provenance.json` (now with a build record). Results and cutouts were not changed.

## What this is

A pilot of the cutout pipeline specified in `Policies/image_cutout_policy_v1.md` (sha256 `33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e`, unchanged; no edits made to it or to anything outside this directory). It checks the pipeline on 100 clumps and measures single-map coverage on all 17,596 parents. **The pilot sample is stress-enriched and must not be used to estimate rates for the whole dataset**; whole-sample counts come only from `coverage_summary.json`.

Per clump, each of the five bands is sampled bilinearly (MJy/sr; PACS converted from Jy/pixel first) from exactly one source map onto one shared 50 x 50 x 3.0" Galactic TAN grid centred on the catalogue 350 um position (north up, west right). Pixels are stored unsubtracted; no normalised pixels are stored. Nothing was stitched; nothing is zero-filled (invalid = NaN plus a mask).

## How to rebuild

```bash
cd "<project root>"                       # the Astro x AI directory
export PYTHONDONTWRITEBYTECODE=1
PY=/Users/vold/opt/anaconda3/bin/python
R=Runs/2026-11-25_image_cutout_pilot_v1
CACHE=<any directory outside the run>     # per-tile validity masks, ~110 MB; first fill takes ~50 s with 9 workers (gzipped coverage is slow)
$PY $R/scripts/select_pilot.py                        # outputs/pilot_selection.csv   (seed 20261125)
$PY $R/scripts/build_pilot.py     --cache-dir $CACHE  # outputs/cutouts, pilot_manifest.csv, partial_band_diagnostics.csv (~15 s with a filled cache)
$PY $R/scripts/coverage_all.py    --cache-dir $CACHE  # single_map_coverage_all.csv, coverage_summary.json (~90 s)
$PY $R/scripts/run_checks.py      --cache-dir $CACHE  # automatic_checks.json
$PY $R/scripts/analyze_pilot.py                       # background_stability.json, stress_partial_*.{csv,json}
$PY $R/scripts/brightness_loss.py                      # v1_cutout_stats_250um.csv, brightness_vs_loss.json (l < 47 only)
$PY $R/scripts/make_sheets.py     --cache-dir $CACHE  # sheets/*.png, KEY_unblinded.csv, stitched160_comparison.*
$PY -m pytest -p no:cacheprovider --basetemp=<tmp> $R/tests
$PY $R/scripts/make_provenance.py --cache-dir $CACHE  # provenance.json
# verification of a rebuild (build into a scratch --out-dir first):
$PY $R/scripts/compare_rebuild.py --rebuild <scratch out-dir> --out $R/outputs/rebuild_comparison.json
```

`select_pilot.py` reads only the *train and validation* label files and the id lists; the test `y_` files are never opened, and no clump or v1 cutout with `pmw_glon >= 47` is read or extracted (`outputs/v1_cutout_stats.csv` holds the 14,146 clumps with l < 47 only). Rerunning selection from scratch gives a byte-identical `pilot_selection.csv`; rerunning `coverage_all.py` gives a byte-identical CSV.

## Files

| Path | Content |
|---|---|
| `scripts/cutout_lib.py` | shared library (grid, ellipse, background, single-map assembly, FITS writer); adapts v1 `build_cutouts.py`/`build_splits.py` |
| `scripts/select_pilot.py` | spec s.11 selection |
| `scripts/build_pilot.py` | builder; per-band diagnostics of incomplete bands |
| `scripts/coverage_all.py` | whole-sample single-map / union / section-support coverage |
| `scripts/run_checks.py` | automatic checks (builder side) |
| `scripts/analyze_pilot.py` | background stability; what is missing in incomplete bands |
| `scripts/make_sheets.py`, `scripts/make_provenance.py` | sheets; provenance |
| `scripts/brightness_loss.py`, `scripts/compare_rebuild.py` | are the lost clumps the bright ones (l < 47); bit-for-bit comparison of a rebuild with `outputs` |
| `tests/` | 45 pytest tests (synthetic skies; selection) |
| `outputs/pilot_selection.csv`, `pilot_selection_summary.json` | the 100 clumps, group, partition, longitude bin, cell D label group, reason |
| `outputs/cutouts/clump_XXXXX.fits` | PRIMARY (metadata), `B70..B500` float32 MJy/sr unsubtracted, `M70..M500` uint8, `ELLIPSE`, `BKGMASK`; CHECKSUM/DATASUM in every HDU |
| `outputs/pilot_manifest.csv` | one row per clump (status, reasons, per-band source map, valid fraction, invalid-in-ellipse, hole/edge class, background at 1.5x / 2.0x / 1.5x without other-parent mask, scatter, pixel counts, peak offset, negative fractions before/after subtraction, other parents in field, support bounds, section pass, flags) |
| `outputs/partial_band_diagnostics.csv`, `stress_partial_blobs.csv`, `stress_partial_summary.json` | what is missing in every non-complete band, at cutout and source level |
| `outputs/background_stability.json` | 1.5x vs 2.0x vs no-other-parent mask |
| `outputs/single_map_coverage_all.csv`, `coverage_summary.json` | all 17,596 parents; losses by partition |
| `outputs/automatic_checks.json` | 20 checks x 100 clumps, flags |
| `outputs/sheets/` | blinded contact sheets, `KEY_unblinded.csv`, `stitched160_comparison.png` (+ `../stitched160_comparison.json`) |
| `outputs/provenance.json`, `build_summary.json`, `v1_cutout_stats.csv` | hashes; build counts; v1 70 um maxima (l < 47) |
| `outputs/v1_cutout_stats_250um.csv`, `brightness_vs_loss.json` | v1 250 um maxima (l < 47 only); lost clumps by brightness rank |
| `outputs/rebuild_comparison.json`, `outputs/tests.log` | rebuild-vs-original comparison; verbatim pytest log (45 passed) |

## Decisions where the spec leaves room (most literal reading taken)

- **Order of groups.** "Counts once, in the first group that takes it" is applied in the order of the s.11 table (representative first). No clump was displaced.
- **Representative cells** are drawn from the zero-buffer train/validation ids, label groups: presence 0 = `has_detected_yso == 0` and eligible; binary class 0 / 1 = `binary_class` 0 / 1 and eligible. They are disjoint.
- **Stress groups** use only clumps with `pmw_glon < 47` (so the test section is never touched; stress may lie outside the zero-buffer set). v1 stitched at 160 um: 121 clumps in v1, 102 with l < 47; 6 drawn at random. "Largest" = largest v1 square side `2h` from the catalogue ellipse (median 48", 5th-95th pct 31-72", max 116", matching the spec evidence). "Brightest" = highest v1 `B70` maximum. "Most crowded" = most other parent centres inside the 150" square (counting rule reproduces the spec's 20 / 32 / 45% at 120 / 150 / 180").
- **Valid pixel** = bilinear validity weight >= 1 - 1e-6 where source validity is `(coverage > 0) & isfinite(image)` (exactly v1). **Candidate maps** = nominal field within 4 deg whose array overlaps the grid.
- **Single map**: nearest nominal longitude among maps complete on all 2,500 pixels (tie: smaller longitude). If none: the single map with most valid pixels, NaN elsewhere; band status `no_single_map` when the union of candidate maps would be complete, `partial` when pixels are missing in every map. Clump status priority: `partial` > `no_single_map` > `background_insufficient` > `ok`.
- **Background**: 3-sigma clipping with sigma = 1.4826 MAD of the currently kept sample, kept set only shrinks, at most 5 iterations. Recorded: median of the kept pixels, robust scatter of the kept pixels, number of eligible pixels (`bkg_n_*`, used for the 500 threshold) and number kept. Measured in all five bands; `background_insufficient` is decided on the two subtracted bands (70, 160). The 2.0x variant scales **both** the target and the other-parent ellipses; "other parents" = every other row of the full 17,596-row table whose scaled ellipse contains a pixel centre.
- **Peak offset after subtraction** equals the offset before (a constant does not move the argmax); stored once per band, flag threshold 15" at 350 um and at any band.
- **Negative fractions after subtraction** are given for all five bands using each band's own 1.5x background; only 70 and 160 are subtracted in the product, so the SPIRE "after" columns are hypothetical.
- **Extreme brightness** (no threshold in the spec): placeholder rule in `run_checks.py` (peak above median + 4 x 1.4826 MAD of log10 peak over the 72 representative clumps, per band). Flag only.
- **Hole vs edge**: connected components (8-connectivity) of invalid cutout pixels; a component touching the outer ring of the 50 x 50 grid is `edge`, otherwise `interior_hole`. For incomplete bands the source map is also examined (does the invalid region reach the source-array border?).

## Results

**Pilot (100 clumps).** status: ok 86, partial 14, no_single_map 0, background_insufficient 0; in main sample (ok and section support) 86; section-support failures 0. Band status ok/partial: 70 um 99/1, 160 um 98/2, 250 um 86/14, 350 um 98/2, 500 um 99/1. By group: train_rep 48 ok; val_rep 24 ok; stitched-160 6 ok; largest 5 ok; incomplete-v1 8 partial; brightest-70 4 partial; crowded 3 ok, 2 partial. `automatic_checks.json`: all 20 checks pass for all 100 clumps (maximum relative error of the 25-pixel-per-band independent-formula spot checks 6.5e-7). Flags (reported, none excluded): negative pixel after subtraction at 70/160 in 100/100 (about 21-61% of pixels are negative after median subtraction, so this flag carries no information at the "any pixel" level); brightest pixel more than 15" from the centre at 350 um in 45, in any band in 78; extreme brightness 10; other parent centre in the field 31. 12 clumps are entirely negative at 70 um before subtraction (7 at 160 um).

**Whole sample, single map at 150" (counting only; zero-buffer set N0 = 17,505).**

| Partition | N0 | union complete, 5 bands | single map complete, 5 bands | extra loss (union ok, no single map) | extra loss % of N0 | section-support fail (150" + 29.7" guard) | final |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 2,855 | 2,825 | 2,817 | 8 | 0.28% | 15 | 2,802 |
| train | 11,217 | 11,179 | 11,168 | 11 | 0.10% | 16 | 11,152 |
| test | 3,433 | 3,430 | 3,429 | 1 | 0.03% | 4 | 3,425 |
| total | 17,505 | 17,434 | 17,414 | 20 | 0.11% | 35 | 17,379 |

The spec s.4 criterion (extra single-map loss > 1% of any partition) is not triggered (largest 0.28%, validation). Total loss relative to N0: validation 53 (1.9%), train 65 (0.6%), test 8 (0.2%). Support failures by edge: l=10: 4, l=17 from the validation side: 11 and from the train side: 11, l=47: 3 (test side) + 5 (train side), l=60: 1 (30 at l = 17/47, matching the spec). Per band, all 17,596 parents (single / union): 70 um 17,590 / 17,591; 160 um 17,580 / 17,586; 250 um 17,469 / 17,483; 350 um 17,589 / 17,589; 500 um 17,590 / 17,590. The spec reports 17,435 union-complete of 17,505; this run finds 17,434 (one clump, 17084, has one pixel at 250 um whose best bilinear weight over all maps is 0.944 < 1 - 1e-6, because a neighbouring source pixel is NaN); the cause of the 1-clump difference in the earlier measurement is not known (a looser weight threshold in that measurement would explain it).

**Stress, 250 um (8 v1-incomplete clumps).** Every missing patch is 1-5 SPIRE source pixels (6" each; 15-44 cutout pixels after the bilinear footprint) at which the source image is NaN **and** coverage is exactly 0, inside an otherwise covered area (the source pixels nearest to the invalid cutout pixels have median coverage 1-9; across all 130 source maps no pixel has positive coverage and a NaN image); none touches the source-array border or lies outside it, so all are interior holes of the source map (at cutout level `interior_hole` for 8/8). All 8 have invalid pixels inside the target FWHM ellipse (4-43 pixels; blob centroid 3.6-17.7" from the catalogue centre, inside the ellipse for 6/8). Surrounding valid pixels are bright: ring median 2,189-12,064 MJy/sr (1.2-4.9 x the median of the footprint), ring maximum 5,783-34,369 MJy/sr. The 44 v1-incomplete clumps with l < 47 include the 10 brightest of 14,146 at 70 um (median v1 70 um maximum 135,583 vs 337 MJy/sr for complete ones), so the exclusion is not random. This is consistent with saturation or masking of the brightest pixels; the cause is not established here.

**Bright clumps: which of the 14 partial clumps, where, and what is lost.** All 14 are `partial` (pixels missing in every nearby map, so stitching would not help); none is `no_single_map`. The missing pixels are source pixels with NaN image **and** zero coverage inside covered area; none touches a source-map edge (`outputs/stress_partial_blobs.csv`, offsets in arcsec, west/north positive):

| Clump (pilot group) | Bands partial (invalid px of 2,500; inside FWHM ellipse) | Hole position (nearest hole centroid) |
|---|---|---|
| 6499, 6611, 6770, 7433, 10746, 12603 (v1-incomplete) | 250 um only (16 / 16; 44 / 43; 15 / 11; 43 / 38; 16 / 16; 27 / 27) | 3.6-13.9" from the centre, inside the ellipse |
| 7731, 13178 (v1-incomplete) | 250 um (16 / 4; 16 / 5) | 17.7" N / 17.1" SSE, just outside the ellipse (r = 1.2 x) |
| 18244, 22955 (brightest at 70 um) | 250 um (56 / 48; 41 / 40) | 2.2" and 4.7" from the centre, inside |
| 5132 (crowded) | 250 um (80 / 32) | 6.3" from the centre, inside; four more holes at neighbouring sources |
| 5134 (crowded) | 250 um (62 / 0) | 45" W of the centre at the nearest, outside; holes sit at neighbouring parents, `edge_and_hole` at cutout level |
| 5302 (brightest at 70 um) | 160 (5 / 0), 250 (67 / 16), 350 (68 / 9) | one hole 26-28" away (W 21", S 16-19"), outside the ellipse but its footprint overlaps it at 250/350 |
| 22962 (brightest at 70 um) | 70 (10 / 0), 160 (48 / 0), 250 (424 / 89), 350 (237 / 56), 500 (87 / 0) | one large hole 25-40" from the centre (W 20-40", S 0-15"), 77 source pixels at 250 um, 83% valid at 250 um |

Brightness around the holes: ring median 2,189-22,646 MJy/sr at 250 um (1.2-4.9 x the footprint median; 12.5-38.3 x at 70/160 um for 5302 and 22962), ring maximum up to 48,363 at 250 um and 1,410,516 at 70 um. Of the whole zero-buffer train+validation set (14,072 clumps with l < 47; the 3,433 test-section clumps are not examined because no v1 cutout with l >= 47 is opened), 118 (0.84%) are lost at 150" (68 missing in every map, 19 union-complete but no single map, 31 section support only). Ranked by v1 70 um maximum, the lost fraction is 1 of the top 10, 3 of 20, 7 of 50 (14%), 11 of 100, 19 of 200, 33 of 500; ranked by v1 250 um maximum, 0 of 10, 3 of 20, 13 of 50 (26%), 19 of 100, 26 of 200, 39 of 500. Median v1 maxima of lost vs kept: 1,988 vs 335 MJy/sr (70 um), 2,497 vs 1,325 (250 um). Including the 44 clumps that v1 already excluded (all 14,146 parents with l < 47; 192 lost, 1.36%): all 10 brightest at 70 um are lost, 25 of the top 50 and 37 of the top 100; at 250 um 7 of the top 10, 33 of the top 50 (66%) and 51 of the top 100. The exclusion is therefore strongly brightness-dependent (a selection effect), and the cause of the NaN pixels remains unestablished (`brightness_vs_loss.json`).

**Background stability (all 100 clumps; shift in units of the 1.5x robust scatter).** No clump has fewer than 500 background pixels in any variant (minimum 1,222 at 1.5x, 691 at 2.0x, 1,412 without other-parent mask). 2.0x vs 1.5x: median shift -0.05 (70 um), -0.10 (160), -0.11 (250), -0.12 (350), -0.13 (500); extremes -0.55 to +1.46; 4 clump-bands exceed 0.5. No other-parent mask vs 1.5x: median 0.00-0.01 in every band; extremes -0.27 to +4.14 (clump 12008, 70 um); 23 clump-bands exceed 0.5, 4 exceed 1 (62 clumps have another parent's 1.5x ellipse reaching the field; among them median |shift| 0.05-0.08). Details and clump ids in `background_stability.json`.

**Six v1 stitched-at-160 clumps.** In v1 each mixed two maps (4-458 pixels came from the map the new product does not use); in the new product each uses one map (the nearest-longitude complete map). Where v1 used the other map, v1 minus the single map is +66, +315, -184, -90, +297, -468 MJy/sr (0.8-9.7 x the local robust scatter); where v1 used the same map the difference is exactly 0. By eye the new 160 um panels show no seam (`stitched160_comparison.png`).

## Build record and verification

- The 100 cutouts and the manifest were written at 14:53:57 on 2026-11-25. `scripts/cutout_lib.py` was modified afterwards (14:58:34). That edit added one line to `load_valid_mask`: `Path(cache_dir).mkdir(parents=True, exist_ok=True)` before an on-demand tile-mask computation (found when a unit test used a fresh cache directory); the cached-mask path used for the build is unchanged. Earlier edits (shortened FITS comment text, `NOSTITCH` keyword) preceded the build.
- With the current scripts all 100 clumps were rebuilt into a scratch directory and compared with `outputs`: 1,300 HDUs byte-identical (NaN-aware equal as well), 40,500 header cards identical (CHECKSUM and DATE cards excluded), all 14,400 cells of `pilot_manifest.csv` identical (the `cutout_file` column compared by file name), `partial_band_diagnostics.csv` identical (`outputs/rebuild_comparison.json`). `select_pilot.py` rerun into scratch: `pilot_selection.csv`, `v1_cutout_stats.csv` and the summary are byte-identical. `run_checks.py` rerun into scratch: `automatic_checks.json` identical except the elapsed time. The originals were not replaced.
- `outputs/tests.log`: 45 passed, 0 failed, 0 skipped.

## By-eye pass by the author (not the user's review)

All 12 sheets (8 representative, 3 stress, 1 stitched comparison) were opened and looked at. Seen: ellipses follow the elongated emission in the SPIRE bands; no empty, flipped or visibly off-centre image; neighbour ellipses sit on neighbouring sources; at 250 um the NaN patches sit on the brightest compact emission, and clump 22962 has a large NaN patch (424 pixels at 250 um, smaller in 70/160/350/500) beside the ellipse; many 70 um panels are noise-dominated after subtraction (asinh stretch exaggerates pixel noise) and 12 clumps' 70 um images are entirely negative before subtraction. This is a first impression without labels; the formal pass/question/fail scoring and the user's look are still to be done. `KEY_unblinded.csv` is the only place with labels.

## Limits and things not done

- No independent check (spec s.10); no scoring of images by eye; no user review. "Pilot passes" (spec s.11) therefore cannot be declared by this run.
- PACS conversion uses the nominal pixel area as in v1 (no TAN area correction; v1 measured up to 0.28%). Beam sizes are nominal and not in the FITS headers; no beam matching (spec).
- The tile-validity cache is outside the run (built from the gzipped coverage extension; the DS9-ready science images equal the gz `image` extensions in all 130 tiles, see `provenance.json`).
- Labels appear only in `pilot_selection.csv` and `KEY_unblinded.csv`; the manifest has the pilot group but no label.
- The 4-degree candidate window and the extreme-brightness threshold are implementation choices, not spec values.
- Section 9 leakage rules (buffers, identity components, field-recognition and brightness controls) are not part of this pilot; only the section-support rule was evaluated.
