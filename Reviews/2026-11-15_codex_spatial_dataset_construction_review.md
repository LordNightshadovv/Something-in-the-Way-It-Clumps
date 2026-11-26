# Spatial dataset construction: implementation review

Authoring agent/tool: Codex primary assistant, API tools and local scientific Python.
Model / reasoning effort: unknown / unknown for the primary reviewer.
Date: 2026-11-15 (Asia/Singapore).
Source chat/session: unknown.
Contributors and roles: Codex subagents `/root/split_implementation` and `/root/image_implementation`, both explicitly configured as `gpt-6-luna` with `high` reasoning, authored and executed the catalogue and cutout implementations respectively. Primary Codex specified the design, reviewed code, requested corrections, and performed separate source/output checks.
Independence: supervising implementation review; separate from the subagent code authors, but not independent of the design or an external scientific validation.
Attribution evidence: current chat, explicit agent-spawn configurations, tool execution results and this write record.
Revision history: 2026-11-15, Codex primary, initial review record while corrected full extraction is in progress. Final acceptance is recorded below.
Revision entry: 2026-11-15, Codex primary, finalized acceptance after complete source/output readback and final 17-test run; original author and roles retained.

## Scope and agreed design

The construction is independent of feature selection. All saved cell A–D label variants remain available; none is silently selected as the prediction target. Null labels are not negative labels. Presence-label zero means no YSO selected by its scheme, not a confirmed starless clump.

- Accepted parent universe: 17,596 Elia–Molinari matches, with exact existing Elia ID joins and unchanged physical properties.
- Centre-based geographic assignments: validation `10 <= l < 17`, training `17 <= l < 47`, test `47 <= l <= 60`, using the Molinari Galactic centre coordinates.
- Five-band input: the smallest Galactic-north-up, west-right square containing the fitted 350 µm ellipse. A and B remain in catalogue order and are full FWHM widths. The project's supported G3 convention interprets stored PA counter-clockwise from Galactic west for axis A.
- All five bands share the same tangent-plane square boundaries. Each band retains sampling close to its native pixel size; integer array dimensions are accommodated by adjusting pixel scale, without anisotropic stretching. No ellipse annotation, brightness normalization, model training or feature selection is applied to science pixels.
- PACS is converted from Jy/pixel to MJy/sr using nominal source tangent-plane pixel solid angle. SPIRE remains MJy/sr. The source maps and unit metadata remain intact.
- Full conservative image/interpolation support must fit inside the assigned longitude section, including the outer 10°/60° edges. No additional latitude-edge exclusion is introduced.
- Additional 0′, 1′ and 5′ buffers are on the training side of the 17° and 47° meridians only. The gap is measured from conservative support bounds; validation/test eligibility is fixed across buffer variants.
- Shared-identity connected components use current G3 source associations plus final cell A–D entity links. This deliberately conservative observed-source screen includes more than selected YSOs. Any component spanning geographic sections is excluded in full.
- Catalogue/CNN comparisons use identical retained IDs. Incomplete five-band cutouts remain in the shared image collection with masks and explicit reasons, but are excluded from paired split exports.

## Corrections required during review

1. Replaced an initial individual-cutout distance buffer with the agreed section-meridian strips. The rule does not depend on whether a held-out clump happens to occupy a nearby patch.
2. Corrected the spherical meridian-distance calculation and added exact-boundary, missing-support and fixed-heldout tests.
3. Required the project-specific G3 geometry, full-axis-to-semiaxis conversion and common sky bounds across five independently sampled bands.
4. Added explicit unit conversion, coverage masks, interpolation-support bounds and source provenance.
5. Fixed cache capacity and removed repeated full compressed-map preflight decoding; coverage alignment is checked when a tile is used.
6. Detected an input-index defect during full-run monitoring: PACS l=30 files are named `l30.000`, whereas SPIRE uses `l030`. The draft silently omitted two PACS maps. That run was stopped and discarded. The corrected builder uses explicit PACS manifest paths and fails unless all 130 source maps (26/band) are present. A regression test covers these files.
7. Changed restart handling to reject incompatible state unless explicitly forced; preserved nullable labels and exact label/physical-property ID joins; separated label-derived fields from unapproved feature candidates.

## Checks already completed

- Inspected headers for all 130 DS9-ready source maps: expected units and native pixel scales in every band.
- Independently hashed all source maps: 7,390,823,040 bytes total. See `2026-11-15_codex_spatial_dataset_evidence/source_inventory.json`.
- Independently checked the source tile sky perimeters: maximum longitude offset from a nominal field label is 2.54888012°, supporting the builder's conservative ±4° candidate prefilter for this inventory.
- Independent pilot readback of two clumps across all five bands: Galactic orientation and common sky boundaries passed; manually calculated bilinear source-pixel values, including PACS conversion, agreed to maximum relative error 1.05e-7.
- The combined implementation test suite passed 17 tests after the l=30 index correction. Final source/output checks were completed separately and are recorded below.
- Exact Elia ID matching was checked for all 17,596 parents.

## Acceptance status

Accepted for the agreed spatial dataset construction. The corrected extractor exited successfully and primary source/output checks passed. This acceptance does not choose the target/feature set or validate the downstream scientific model.

| Additional training buffer | Training | Validation | Test |
|---|---:|---:|---:|
| 0 arcmin | 11,217 | 2,855 | 3,433 |
| 1 arcmin | 11,199 | 2,855 | 3,433 |
| 5 arcmin | 11,144 | 2,855 | 3,433 |

Of 17,596 parents, 47 have incomplete five-band coverage and 44 have conservative support outside the assigned longitude section; these exclusions are disjoint. No shared-identity connected component crosses the sections. The 0-buffer paired set contains 17,505 parents. The 1 and 5 arcmin settings exclude an additional 18 and 73 training examples respectively. Validation and test IDs and exported CSV bytes are unchanged across settings.

The shared collection contains 17,596 FITS files, including explicitly masked partial cutouts, totalling 1,065,525,120 bytes. Each file has five science extensions B70/B160/B250/B350/B500 and corresponding M* validity masks; its primary HDU contains metadata, not an image. The DS9-ready alias resolves to this collection without duplicating it.

Final primary checks independently confirmed:

- All 17,596 FITS files passed every-HDU checksum/data-sum verification, science/mask shape checks, finite-pixel-to-mask equality, unit checks and manifest coverage-flag consistency.
- Exact master/export rows, disjoint split membership, nested training IDs, fixed held-out IDs and spherical support-to-meridian distances passed for all exports.
- All saved label columns and nulls, and all Elia physical fields joined by established IDs, matched their source tables. The implementation verifier separately reported 60 label columns and 71 Elia columns.
- In 64 reproducibly sampled clumps (including four near l=30), dense ellipse-boundary sampling confirmed the crop size; all five bands had the same sky-edge footprint and correct orientation. All 320 manually calculated bilinear source-pixel comparisons passed, with maximum relative error 9.74e-8 (denominator bounded below by 1).
- Final combined implementation suite: 17 tests passed. Recorded code hashes still match the reviewed implementations.

Evidence: [primary checks](2026-11-15_codex_spatial_dataset_evidence/primary_checks.json), [independent check script](2026-11-15_codex_spatial_dataset_evidence/verify_outputs.py), [test log](2026-11-15_codex_spatial_dataset_evidence/pytest_final.txt), [source inventory](2026-11-15_codex_spatial_dataset_evidence/source_inventory.json).

Dataset entry point: [run README](../Runs/2026-11-15_spatial_datasets_v1/README.md). Counts and eligibility are descriptive, not a claim of equal environmental or label composition.

## Scientific and practical limits

These are geographic-transfer datasets, not a molecular-complex holdout or a proof of environmental independence. Buffer sizes are prespecified sensitivity choices, not measured decorrelation ranges. Approximately 29.7″ of conservative interpolation-source support is added outside each nominal crop when assessing boundary safety; this is not extra image context and is separate from the requested additional buffers.

Bilinear resampling does not improve telescope angular resolution. Small 500 µm arrays may contain little resolved morphology. Validity uses finite, covered bilinear support with a numerical tolerance documented in the builder. PACS conversion uses nominal tangent-plane pixel area; an independent all-tile-corner calculation bounded the 70 µm projection-area variation by approximately 0.28%. This run does not claim precision aperture photometry or harmonized point-spread functions.

The joined catalogues deliberately include identifiers, labels, label-derived diagnostics and physical properties for later selection. They are not automatic feature matrices. The dataset builder does not settle the scientific target/feature audit or train the proposed five-branch model.
