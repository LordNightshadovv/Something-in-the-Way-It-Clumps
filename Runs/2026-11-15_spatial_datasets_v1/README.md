# Five-band parent-clump cutouts

This run derives one compact five-band FITS file for every row in the accepted parent-clump table. It reads the existing numerical PACS and SPIRE map files and coverage extensions; it does not modify the map originals.

## Outputs

- `outputs/cutouts/clump_<clump_id>.fits`: a metadata-only primary HDU (no image array), five image HDUs (`B70`…`B500`), and five validity masks (`M70`…`M500`). Read the named band HDUs to access the data. Each image extension carries its own WCS and pixel scale. Data are in `MJy/sr`; invalid or uncovered samples are `NaN`, and mask value `1` means interpolated coverage weight is at least `1 - 1e-6` and the science value is finite.
- `outputs/footprint_coverage_manifest.csv`: one row per clump with exact image-footprint sky bounds, conservative interpolation-support bounds, output pointer, per-band full-coverage flags, reasons, source image/coverage file paths, and PACS unit-conversion factors.
- `outputs/image_build_summary.json`: final counts, partial-coverage reasons, multi-tile counts, file size, and output-shape distributions.
- `outputs/run_state.json`: SHA-256 identifiers for the code and parent/source manifests and a signature inventory for the DS9-ready source maps. If these fingerprints differ, the builder stops. Rerun with `--force` to clear and rebuild stale cutouts and coverage rows.
- `scripts/build_cutouts.py`: reproducible extractor; `tests/test_build_cutouts.py`: geometry, WCS orientation, resampling-mask, and unit-contract checks.
- `Maps & Catalog/Map(DS9_Ready)/Clump_cutouts_spatial_v1`: symlink to `Runs/2026-11-15_spatial_datasets_v1/outputs/cutouts` for access alongside the source maps.

The completed image collection contains 17,596 cutouts (1,065,525,120 bytes): 17,549 have complete five-band coverage and 47 retain partial coverage. The manifest records the affected band(s) and reason for each partial cutout.

## Geometry and sampling

The cutout square is centered at the accepted SPIRE 350-µm position and tightly encloses the catalog ellipse. The catalog reports full FWHM dimensions A and B; the ellipse semiaxes are A/2 and B/2 and A/B remain in their original order. The adopted PA convention is the locally resolved G3 interpretation: the A axis is at PA counter-clockwise from Galactic west toward Galactic north. For `P = PA mod 180`, the square half-width is

```text
h = max(sqrt((A/2 cos P)^2 + (B/2 sin P)^2),
        sqrt((A/2 sin P)^2 + (B/2 cos P)^2))
```

Each band is sampled on a Galactic TAN grid with Galactic north up and west to the right (`CDELT1 < 0`, `CDELT2 > 0`). The per-band output pixel scale is `2h / ceil(2h / native_pixel_scale)`, so every band's pixel-edge footprint has the same `2h × 2h` angular bounds while sampling remains close to the native 3.2, 3.2, 6, 10, and 14 arcsec pixels (70 through 500 µm). The grid uses bilinear interpolation. No feature normalization, beam matching, PSF convolution, or ellipse drawing is applied.

With `CDELT2 > 0`, FITS row 0 is the southern/bottom edge. Plot with the WCS transform and `origin='lower'`, or flip consistently when displaying pixels without WCS.

For PACS, source values in Jy/pixel are converted to MJy/sr using the native WCS pixel-matrix determinant as the tangent-plane solid angle, before interpolation. This nominal-area approximation does not include the spatial TAN pixel-area correction; scanning all PACS70 tile corners gives a maximum correction of 0.28%. The conversion factor and solid angle are recorded in each PACS extension; original units are also retained in `ORIGUNIT`. SPIRE already uses MJy/sr.

The output mask requires interpolated coverage weight `>= 1 - 1e-6` and a finite science value. When a cutout meets more than one source tile, the builder fills each output pixel from the first longitude-nearest tile with full valid support, then tries overlapping tiles for any remaining pixels. It never fills an uncovered sample with zero. `all5valid=true` means every output pixel in every band has full finite support; `status=partial_coverage` retains the incomplete cutout and identifies the affected bands in `coverage_reason`.

The footprint columns describe the shared output pixel-edge support. The additional `support_*` bounds expand that footprint by 29.70 arcsec (1.5√2 times the largest 14-arcsec native input pixel), a conservative allowance for source pixels contributing to bilinear interpolation. Spatial split buffers should use these expanded bounds.

## Source and interpretation limits

The input is the local 26-field ESA Herschel PACS JScanam and SPIRE Level 2.5 set indexed under `Maps & Catalog/Map(DS9_Ready)` and the PACS/SPIRE download manifests. It is not claimed to reproduce the original Hi-GAL DR1 ROMAGAL products. PACS absolute background zero levels are not set. Different bands keep their native resolutions and are not PSF matched, so band-to-band pixel values should not be interpreted as a common-resolution SED measurement without additional processing. Cutouts with partial coverage remain visible in the manifest and should be excluded from analyses requiring all five complete images.

## Rebuild

Use the project scientific environment:

```bash
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-15_spatial_datasets_v1/scripts/build_cutouts.py
```

Use `--limit N` for a leading pilot and `--start N --limit M` for a selected row slice. When code or source fingerprints differ from `outputs/run_state.json`, the builder stops; rerun with `--force` to clear stale cutouts and manifest rows before rebuilding. With matching fingerprints, existing cutouts can be reused and missing rows rebuilt.

## Spatial split construction

`scripts/build_splits.py` consumes the footprint manifest and builds split/catalogue exports. It does not choose a target, select model features, or fit models. It retains every label variant from presence-label v3 as nullable, cell-namespaced columns. Presence-label v3 is provisional: `has_detected_yso = 0` means no YSO selected by that scheme, not starless or prestellar.

The accepted 17,596-row parent table supplies the PMW Galactic center coordinates. Center bins are validation `10 <= l < 17`, train `17 <= l < 47`, and test `47 <= l <= 60`. The full conservative `support_*` bounds must remain within the center's section, including the outer 10 and 60 degree limits. No latitude edge was added to the sample definition.

Before export, the run removes every clump whose final v2 entity or G3 survey-native source belongs to a connected component represented in more than one center section. Components are built transitively from all four final cell A-D entity-to-clump link tables and the current G3 source-to-clump association table. Source identities follow the v2 pipeline: GLIMPSE/AllWISE `designation`; UKIDSS `sourceID` converted through `int64` to string; each key is survey-namespaced. This is a conservative observed-identity leakage screen and does not infer source identity across surveys.

Training buffers of 0, 1, and 5 arcminutes use the exact great-circle cross-track distance from conservative support to the nearest `l=17` or `l=47` meridian. Buffers remove training rows only. Validation and test exports remain fixed across buffer settings. The master includes per-buffer include flags and exclusion reasons.

Rows without valid full five-band image coverage or an existing cutout file are excluded and retained in the master with their reason. Elia physical properties use the accepted parent `elia_id` to exact-match the local Elia 2021 `id`, are prefixed `elia__`, and must match all 17,596 parents. Molinari/PMW parent geometry remains in its original columns.

Split outputs are `outputs/master_spatial_catalogue.csv`, `outputs/{train,validation,test}_buffer_{0,1,5}arcmin.csv`, `outputs/component_members.csv`, `outputs/summary_counts.json`, `outputs/provenance.json`, and `outputs/column_roles.json`. Summary counts include per-cell/per-variant label distributions by buffer and section; null is counted separately, with no target selection. The role manifest distinguishes provisional labels and diagnostics, identifiers/split metadata, and candidate physical/geometry columns from an approved feature matrix.

Rebuild split exports after images and the footprint manifest are complete:

```bash
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-15_spatial_datasets_v1/scripts/build_splits.py \
  --footprint-manifest Runs/2026-11-15_spatial_datasets_v1/outputs/footprint_coverage_manifest.csv
```

The combined image and split unit suite has 17 tests, covering cutout geometry, WCS orientation, sampling masks, PACS unit conversion, source-map indexing, exact center boundaries, support containment, boundary-buffer behavior, shared-source/entity components, and nullable label preservation:

```bash
/Users/vold/opt/anaconda3/bin/python -m pytest -q \
  Runs/2026-11-15_spatial_datasets_v1/tests
```

After building the exports, `scripts/verify_exports.py` checks the master and all nine partitions against accepted parent IDs, exact Elia IDs and physical fields, all four upstream label tables, fixed validation/test sets, nested training IDs, and cross-section component exclusion. It writes `outputs/verification.json`.

The completed image QA checked all 17,596 FITS masks and checksums and independently sampled 320 source pixels. See [the construction review](../../Reviews/2026-11-15_codex_spatial_dataset_construction_review.md) for its evidence and results.
