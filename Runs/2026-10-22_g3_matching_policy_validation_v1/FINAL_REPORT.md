# G3 matching-policy validation rerun

**Run:** `Runs/2026-10-22_g3_matching_policy_validation_v1`  
**Review set:** `Reviews/2026-10-23_g3_matching_policy_validation_review/`  
**Decision status:** the GLIMPSE-centred grouping and anchored flux proxy remain experimental. This run does not justify changing the policy master or review copy.

## Execution and baseline reconciliation

The October 20 G3 run was left unchanged. A saved-output reproduction recovered exactly **451** accepted three-survey triplets. The 17,479 held groups comprise 17,449 without an accepted UKIDSS–WISE edge and 30 with that edge but another missing edge. UKIDSS–WISE failure reasons overlap: WISE count-blend veto 16,190; separation above 1.2 arcsec 1,259; multiplicity within 1.2 arcsec 643; nonreciprocal nearest 113. These are applicable reasons, not exclusive bins.

Repeated source IDs were compared across intrinsic catalogue fields, including photometry and flags, excluding query/clump metadata. No conflicting intrinsic values were found (GLIMPSE 1,476, WISE 277, UKIDSS 10,991 repeated IDs). Source–clump links were retained. This checks the retained input tables, not the upstream services’ completeness.

## Archive retrieval and correspondence

The scoped IRSA `glimpse_s07_ar` query covered all **283,213 unique reliable GLIMPSE Catalog anchors** within 5 arcsec. The retrieval used 567 batches and returned 564,909 neighbor links to 362,758 unique Archive sources. Every queried anchor had at least one returned row; the largest batch had 1,265 rows. Every anchor has exactly one Archive source within 0.5 arcsec (zero unmatched or ambiguous anchors at that radius). This is Catalog–Archive correspondence evidence only: Archive rows remain auxiliary photometry/neighborhood evidence, not added matching detections, and query return does not prove catalogue completeness.

A separate WISE-centered inventory queried 45,801 positions and recorded 82,455 links to 81,664 Archive sources; 1,460 positions had no rows. The proxy uses the nominated Archive anchor and same-product neighborhood flux sums. Invalid, saturated, missing, or unavailable flux is unassessed, never zero. A strict SQF=0 conditional sensitivity is reported separately and is not treated as the primary share.

## Four controlled cells

| Cell | Rule | Triplets |
|---|---|---:|
| A | Three accepted pair edges plus existing WISE count veto | 451 |
| B | Three accepted pair edges plus nominated-pair Archive flux proxy | 19,127 |
| C | Same-anchor GLIMPSE–UKIDSS and GLIMPSE–WISE hub plus existing WISE count veto; UKIDSS–WISE diagnostic only | 17,900 |
| D | Same-anchor hub plus nominated-pair Archive flux proxy; UKIDSS–WISE diagnostic only | 21,013 |

A reproduces the saved 451 memberships exactly. Proxy cells use the prespecified experimental rule: both relevant bands must have assessed anchor flux share ≥0.80; intermediate (0.50–0.80), failing (<0.50 in either band), and unassessed pairs are not accepted. The proxy replaces WISE count vetoes in B/D. It is a catalogue flux-share proxy, not measured WISE flux attribution or deblending.

Threshold sensitivity is material: B yields 23,241 / 21,281 / 19,127 / 15,902 triplets at 0.50 / 0.70 / 0.80 / 0.90; D yields 27,183 / 23,636 / 21,013 / 17,416. Among 40,360 unique primary G–WISE pairs within 2 arcsec, the Archive proxy assessed both bands for 34,873; 24,283 were ≥0.80 in both, 7,397 intermediate, 3,193 failed, and 5,487 were unassessed. Strict-SQF0 conditional analysis assessed only 9,615 pairs in both bands, illustrating the sensitivity to quality filtering.

For matched Catalog/Archive anchors, available anchor fluxes agreed exactly in this comparison (39,162 at 3.6 µm and 39,045 at 4.5 µm; ratios all 1.0). That agreement does not validate neighborhood completeness, proxy calibration, or physical source attribution. In WISE–IRAC diagnostics, residuals vary with proxy bin and color; they are catalogue/epoch/color residuals, not flux-closure measurements. Independent share-error estimates omit covariance and systematic errors.

## Shifted-position controls

Six full-group shifts were run through each cell’s grouping and acceptance logic. For C, shifted accepted hubs averaged 148.2 against 17,900 real hubs per shift (mean control/real 0.8277%; across-shift SD 0.4059 percentage points; range 0.2570–1.1341%). A produced an average 1.17 shifted groups against 451 real groups (0.2587% mean ratio). B and D produced zero accepted shifted proxy groups, but this is **not evidence of zero false-association probability**: all B shifted proxy candidates (mean 172.5/shift) and all D shifted proxy candidates (mean 303/shift) were unassessed because the nominated source was not uniquely available in the WISE-centered inventory. Their proxy-control estimates are therefore coverage-limited and not interpretable as validated zero rates.

Per-shift and stratified control counts/rates by brightness, crowding, background, available bands, and proxy-assessment status are in `four_way/A_D_triplet_shift_control_runs.csv` and `...summary.csv`. These are population-level shifted-control diagnostics, not per-source membership probabilities. Accepted-triplet composition by brightness, crowding, background, available bands, and proxy status is in `four_way/accepted_triplet_stratification.csv`.

## Accounting, parent audit, and image review

Each A–D detection ledger assigns exactly one terminal status to all **2,377,666** unique detections and retains group/candidate references. A matches the saved baseline ledger row by row. Cell totals and statuses are in `four_way/cell_A_detection_accounting_summary.csv` through `cell_D_detection_accounting_summary.csv`.

The parent/sample audit compared unscaled Elia f350 (Jy) with PMW integrated flux (Jy), using exact IDs as a reference; agreement is a consistency check and does not prove ellipse correctness. Exact-ID median ratio was 1.138 (502/677 within factor 1.5); selected positional median ratio was 1.065 (12,580/16,919 within factor 1.5). Retained and excluded parent populations had similar available temperature, mass, distance, surface-density, luminosity, and L/M distributions; no reweighting or parent geometry/sample change was justified.

A bounded blinded image-review set contains **96 pairs**, 24 from each hidden proxy category, with 288 resampled HiPS cutouts across IRAC 3.6 µm, IRAC 4.5 µm, and AllWISE W1. Images show the G3 ellipse and G/W/U positions. The review page records case IDs and exact source/catalogue row references, and allows notes to be saved. The bin key is stored separately. No human judgments have been entered; manual image review remains pending. At n=24/category, a simple independent-binomial 95% margin is about ±20 percentage points at p=0.5; spatial clustering can widen the effective uncertainty.

No downstream classification product was found in the scoped workspace, so classification sensitivity remains pending.

## Recommendation and limits

Keep the October 20 G3 positional product as the baseline and keep GLIMPSE-centred grouping and the anchored proxy experimental. The reruns establish reproducible cell outputs, a scoped Archive correspondence inventory, and useful diagnostics. They do not establish a calibrated proxy threshold, complete Archive neighborhoods, measured WISE flux contribution, image-level deblending, physical membership, or downstream classification stability. The B/D shifted controls are especially limited by unassessed Archive coverage. Next validation is the blinded human image review plus stronger independent flux/deblending evidence and, if classification products are created, downstream sensitivity analysis.

No policy file, October 20 run, or prior walkthrough was overwritten. The new image review is a separate run-specific page. Official unit references: [IRSA Elia Hi-GAL F350 column definitions](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/gator_docs/higal360clump_colDescriptions.html) and [IRSA PMW integrated-flux column definitions](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/gator_docs/higal_colDescriptions.html). Cutout source/rendering service: [CDS HiPS2FITS](https://alasky.cds.unistra.fr/hips-image-services/hips2fits).
