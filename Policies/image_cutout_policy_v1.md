# Hi-GAL image-cutout policy v1

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-25.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user approved a 150″ field, one shared pixel grid, cell D and a 100-clump pilot, and asked for this document. Claude (Opus) chose the remaining values below and wrote the document. A Claude Sonnet subagent (requested at xhigh effort) made the measurements in "Evidence".
Independence: decision record by the assistant that will also supervise the pilot. Not an independent scientific validation.
Attribution evidence: current chat and this write record.
Revision history: 2026-11-25, Claude: initial version, written before the pilot was extracted.

## Status

**Pilot specification.** The user approved the items marked **[user]**. Items marked **[proposed]** are defaults chosen here, to be confirmed or changed after the user has looked at the pilot. Nothing is frozen until this document says so in a dated revision. The full dataset must not be built before then.

The [November 15 cutouts](../Runs/2026-11-15_spatial_datasets_v1/README.md) ("v1 cutouts") stay unchanged as a historical product. New images are extracted from the source maps, never from the v1 cutouts, so pixels are interpolated only once.

## 1. Purpose and sample

Produce one aligned five-band image per clump, on the same clump IDs and geographic partitions as the catalogue models, so that catalogue-only, image-only and combined models can be compared fairly.

- **Parents:** the 17,596 accepted clumps. Images do not depend on labels.
- **Labels [user]:** cell D, from `Runs/2026-11-21_model_ready_assembly_v2`. Null labels are never treated as negative. A presence label of zero is not proof that a clump is starless.
- **Partitions:** validation 10 ≤ l < 17, training 17 ≤ l < 47, test 47 ≤ l ≤ 60, unchanged.
- **Same IDs for every model.** Any clump dropped by an image rule is also dropped from the catalogue models in the matched comparison. Those models must be re-run on the final IDs.

Every choice here must be made from training and validation data. The test partition has already been scored by catalogue models (21 November), and the pixel statistics under "Evidence" included test-region pixels without labels. No further test-region images or labels are to be used in setting these rules.

## 2. Field of view

- **150″ × 150″ for every clump [user]**, centred on the accepted 350 µm (PMW) position, Galactic north up and Galactic west to the right.
- The target ellipse keeps the project's G3 convention: full FWHM axes A and B in catalogue order; PA counter-clockwise from Galactic west toward north. The figure and labels use the same ellipse.
- The size is fixed in angle, not in parsecs. 150″ is about 2.2 pc at 3 kpc and 7.3 pc at 10 kpc, so apparent size and resolution still depend on distance. Distance-related shortcuts must be tested in the ablations.

Named sensitivity: 120″. The v1 tight crop is the historical comparison.

## 3. Pixel grid and resolution

- **One shared Galactic TAN grid for all five bands [user]: 50 × 50 pixels of 3.0″ [proposed].** Pixel (i, j) is the same sky position in every band.
- Bilinear interpolation from the source map in surface brightness (MJy/sr). PACS is converted from Jy/pixel before interpolation, as in v1.
- **No beam matching in the primary product [proposed].** Each band keeps its natural blur (nominally about 9, 13, 18, 25 and 36″). The grid adds no detail at long wavelengths.

Named sensitivity: all bands convolved to the 500 µm beam. It needs verified beam kernels.

## 4. Source-map selection

- **One map per band per clump [proposed].** Among maps that cover all 2,500 pixels with full finite bilinear support, use the one whose nominal field longitude is nearest. Different bands may use different fields.
- Never fill one band's image from two maps. Overlapping 160 µm maps differ by a median of 102 MJy/sr, and by up to 655, so filling could create artificial steps.
- If no single map covers the field, mark the clump `no_single_map` for that band and exclude it from the main sample. If this removes more than 1% of any partition beyond the ordinary coverage losses, revisit with offset-matched stitching before building the full set.
- Record the field used in each band. Also check that a model cannot simply recognise the field (section 9).

## 5. Missing data

- A pixel is valid when its interpolated coverage weight is at least 1 − 1e-6 and its value is finite. Invalid pixels are NaN in the stored product, with a mask. They are never set to zero.
- **Main sample: all five bands fully valid [proposed].** No band is filled in or dropped for an individual clump.
- For each incomplete clump, record the affected band, the invalid fraction, whether invalid pixels fall inside the target ellipse, and whether they form an interior hole or touch the map edge.
- All 47 incomplete v1 cutouts include 250 µm, and the cause is unknown. If bright clumps are missing because of detector saturation, the exclusion is not random and must be reported as a selection effect.

## 6. Background

The PACS maps have no absolute zero level. Stored pixels stay **unsubtracted**; the background value is stored alongside and subtracted when model inputs are made.

- **Subtract at 70 and 160 µm [proposed].** SPIRE bands are not background-subtracted in the primary product.
- **Background pixels:** valid pixels outside the target ellipse scaled by 1.5 in both axes, and outside the same 1.5× ellipse of every other accepted parent that reaches the field.
- **Estimate:** 3σ-clipped median, up to five iterations. Record the pixel count, the robust scatter (1.4826 × MAD) and the estimate.
- At least 500 of 2,500 pixels must remain. Otherwise mark `background_insufficient` and do not extrapolate.
- Subtraction also removes real extended emission. A faint clump on bright, uneven background may go negative. Neither case is corrected or clipped.

The pilot must report how the estimate changes with a 2.0× mask and without masking neighbours. Background is measured in all five bands so that subtracting it in SPIRE remains testable. SPIRE brightness also varies with longitude, so it may be a location shortcut as well.

## 7. Normalization

Applied when model inputs are made, never to stored images.

1. Subtract background (section 6).
2. `y = asinh(x / s_b)`, where `s_b` is the median over training clumps of that band's robust background scatter. One value per band.
3. `z = (y − μ_b) / σ_b`, with per-band mean and standard deviation from training pixels.

`s_b`, `μ_b` and `σ_b` are fitted on **training clumps only**, separately for each buffer setting if buffers are used. Per-image min–max or per-image standardization is not allowed, because it erases brightness. No upper clipping in the primary product. Saturation is dealt with as in section 5.

The final constants are not fitted in the pilot.

## 8. Extra channel and augmentation

- **Ellipse channel [proposed]:** a sixth channel, 1 inside the target FWHM ellipse and 0 outside, by pixel centre. It identifies the target when another clump is in the field, which is about a third of fields at 150″. It also gives the model the clump's angular size and orientation, and labels count sources inside that ellipse. Every image result must therefore be reported **with and without** this channel, and compared against catalogue size alone.
- **Augmentation [proposed], training only:** horizontal and vertical flips and 90° rotations, applied to all channels together. No rescaling, cropping, arbitrary rotation, shifts, noise or brightness changes.

## 9. Boundary and leakage rules

- The conservative support is the 150″ square plus the 29.7″ interpolation guard used in v1. It must lie entirely inside the clump's longitude section, including the outer 10° and 60° edges. Clumps that fail are excluded from every model.
- The 1′ and 5′ training buffers and the shared-identity component screen are re-run on the new footprint. Validation and test IDs stay identical across buffer settings.
- **Field-recognition check:** on the training and validation inputs, test whether per-image summary values predict the source field better than expected from sky position. Report it. Do not tune on it.
- **Brightness control:** report a simple model using only per-band background-subtracted totals and peaks, to show whether a CNN uses structure.

## 10. Quality control

**Automatic, every clump:** file opens; five bands and masks present at 50 × 50; identical WCS in all bands; centre within 0.01″ of the catalogue position; orientation correct; units MJy/sr; mask agrees exactly with finite pixels; single source map per band; duplicates detected by array hash; FITS checksums valid. Also flag, without excluding: any negative pixel after subtraction, peak more than 15″ from the centre, extreme brightness, and other parents in the field.

**Independent check:** at least 64 clumps, including ones near l = 30° and near map edges, with values recomputed from source pixels by code that does not import the builder.

**By eye:** contact sheets covering each cell D label group and longitude region. Each image is scored pass, question or fail with a reason. Labels are hidden in the first pass.

## 11. Pilot

100 clumps, seed 20261125, **training and validation only**. No test-section clump.

| Group | Count | Rule |
|---|---:|---|
| Training, representative | 48 | 4 longitude bins (17–24.5, –32, –39.5, –47) × 3 label groups × 4 |
| Validation, representative | 24 | 2 longitude bins (10–13.5, –17) × 3 label groups × 4 |
| Stress: incomplete in v1 | 8 | v1 partial coverage |
| Stress: stitched at 160 µm in v1 | 6 | more than one map used in v1 |
| Stress: largest | 5 | largest v1 square |
| Stress: brightest at 70 µm | 4 | highest v1 maximum |
| Stress: most crowded | 5 | most other parent centres in 150″ |

Label groups, cell D: presence 0; binary class 0; binary class 1. Within each stress group, take the extremes where the rule has an order, otherwise draw at random. A clump counts once, in the first group that takes it. Representative clumps come from the current zero-buffer partitions. Stress clumps may be outside them.

The pilot checks the pipeline. Its stress-enriched sample must not be used to estimate rates for the whole dataset. Whole-sample counts come from a separate coverage run on all parents.

**Pilot passes when:** all automatic checks pass or are explained; the independent values agree to a relative error below 1e-5; no image draws on two maps in one band; the six v1-stitched 160 µm cases show no visible seam; no image is empty, misoriented or off-centre; the user has looked at the contact sheets.

## 12. Evidence behind these values

Measured 25 November 2026 from the current project data.

| Finding | Value |
|---|---|
| v1 square side | median 48″; 5th–95th percentile 31–72″; maximum 116″ |
| v1 cutouts under two nominal beams across at 500 µm | 95.3% |
| v1 cutouts entirely negative | 11.6% at 70 µm; 7.4% at 160 µm; 0 for SPIRE |
| Entirely negative at 70 µm by split | 12.4% train; 18.9% validation; 2.9% test |
| Field median vs. share of negative-median cutouts, 70 µm | Spearman −0.81 (25 fields). Sky differences may contribute. |
| 160 µm, overlapping map pairs | median absolute offset 102 MJy/sr; maximum 655; within-pair scatter 14–30 |
| Complete at 150″ in all bands, any map allowed | 17,435 of 17,505 zero-buffer clumps |
| Field crossing l = 17° or 47° at 150″ | 12; 30 with the guard |
| Another parent's centre in the field | 20% at 120″; 32% at 150″; 45% at 180″ |

Beam sizes are nominal and are not recorded in the local FITS headers. Single-map completeness at 150″ had not been measured when this was written.

## 13. Not decided here

Network architecture, how six channels enter a pretrained backbone, loss functions and training settings. The choice of training buffer for the headline result also stays open.
