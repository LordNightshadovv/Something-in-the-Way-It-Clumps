# Hi-GAL image-cutout policy v1.2 — freeze record

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-27.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user decided to freeze with option B as the main sample and to keep option A. Claude (Opus) wrote this record.
Independence: decision record. Not an independent scientific validation.
Attribution evidence: current chat and this write record.
Revision history: 2026-11-27, Claude: initial freeze record.

## Frozen specification

As of 27 November 2026, the image-cutout specification is frozen. It consists of:

| Document | SHA-256 |
|---|---|
| [v1](image_cutout_policy_v1.md) | `33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e` |
| [v1.1](image_cutout_policy_v1_1.md) | `5745fb593d199971616d966d505ce480fd514e2ff3e04534188ee0df050efc8d` |
| this record | (not self-hashed) |

Where they differ, this record governs over v1.1, and v1.1 over v1. Items marked **[proposed]** in v1 and v1.1 are adopted as written. Any later change needs a new dated revision; the frozen documents stay unchanged.

Evidence: [pilot review](../Reviews/2026-11-25_claude_image_cutout_pilot_review.md) and [option B review](../Reviews/2026-11-26_claude_image_cutout_option_b_review.md).

## Samples and inputs

All samples use the same stored images. They differ only in which clump IDs are included and in the input layers.

| Sample | Role | Rule | Input layers | Zero-buffer counts, train / validation / test |
|---|---|---|---|---|
| **B** | **Main** | v1.1 section A | 7: five bands, ellipse, validity | 11,199 / 2,834 / 3,429 (17,462) |
| **A** | **Kept, reported alongside B** | Every band complete in a single map (v1 section 5) | 6: five bands, ellipse | 11,152 / 2,802 / 3,425 (17,379) |
| C | Sensitivity | Every clump passing section support; same fill | 7 | 11,201 / 2,840 / 3,429 (17,470) |

- **Nesting.** A ⊂ B ⊂ C, checked on all 17,596 parents. A is B without the 83 zero-buffer clumps that have filled holes.
- **Validity layer.** A has no filled pixels, so its validity layer would be all ones and is omitted.
- **Ellipse layer.** Every result for A and B is also reported without the ellipse layer (v1 section 8).
- **Validity-layer comparison.** Results for B are also reported without the validity layer (v1.1 A5).
- **Provisional counts.** Counts are for the current zero-buffer set before the split and identity rules are re-run on the new footprint (v1.1 section D). The final build may change them and must report every difference.

## Reporting and comparisons

1. **B is the headline.** Every headline result is accompanied by the same result for A.
2. **Same-ID comparisons.** Catalogue, image and combined models are compared on identical IDs within each sample. Catalogue models are re-run on the B IDs and on the A IDs.
3. **Training on B, testing on A.** Report models trained on B and evaluated on A's test IDs, to separate the effect of training data from the effect of the test set.
4. **Bright-clump loss is a stated limitation.** Report it with every result (v1.1 A7). Under B it is 27.5% [20.3, 35.6] of the brightest 1% at 250 µm (train and validation).
5. **The cause of the map holes is unresolved.** Many holes coincide with bright peaks, but some lie in faint regions. Do not attribute them to saturation without further evidence.

## Not frozen by this record

- Normalization constants (fitted on training clumps at build time, v1 section 7).
- Network architecture, how 6 or 7 layers enter a pretrained backbone, and training settings.
- The headline training buffer.

## Not done before freezing

The user decided to freeze before the formal pass/question/fail scoring of the contact sheets (v1 section 10) was completed. The automatic and independent checks passed, as recorded in the two reviews.

## Next steps

Build all 17,596 clumps under this specification. Then re-run section support, the shared-identity screen, the buffers and split exports, and the catalogue inputs and models. Verify independently, fit normalization on training clumps, and inspect the full set by eye before any model uses it.
