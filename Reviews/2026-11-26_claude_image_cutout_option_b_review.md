# Image-cutout option B review

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-26.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user chose option B. Claude (Opus) wrote the v1.1 amendment and this review, and looked at all 17 contact sheets. A Claude Sonnet subagent (requested at xhigh effort) built and measured option B. A second Claude Sonnet subagent (requested at xhigh effort) checked it with its own code.
Independence: internal supervising review by the spec author. The checking code is independent of the builder's code but shares the specification, the raw-map validity definition (finite and covered) and this session. Not an external scientific validation.
Attribution evidence: current chat, spawn and write records; [independent evidence](2026-11-25_claude_image_cutout_option_b_evidence/).
Revision history: 2026-11-26, Claude: initial version.

Reviewed: [run](../Runs/2026-11-25_image_cutout_option_b_v1/README.md) against [spec v1.1](../Policies/image_cutout_policy_v1_1.md). Follows the [pilot review](2026-11-25_claude_image_cutout_pilot_review.md).

## Verdict

Option B is implemented as written and the counts are reproduced by separate code with no discrepancies. It recovers 81 train and validation clumps. It does **not** remove the bright-clump selection effect: it still drops 27% of the brightest 1% at 250 µm, because those clumps' own centres are missing. Not frozen: the user has not finished inspecting the sheets, and normalization is not fitted.

## Sample (zero-buffer set)

| Partition | n | Strict (A) | Option B | Keep all (C) |
|---|---:|---:|---:|---:|
| Train | 11,217 | 11,152 | 11,199 | 11,201 |
| Validation | 2,855 | 2,802 | 2,834 | 2,840 |
| Test (counts only) | 3,433 | 3,425 | 3,429 | 3,429 |
| Total | 17,505 | 17,379 | 17,462 | 17,470 |

Including clumps outside that set, B keeps 17,464 of 17,596. Of the 47 clumps excluded in November, 2 return (18975 and 20682, training, outside the zero-buffer set).

## Bright-clump loss (train + validation, n = 14,146; exact 95% intervals)

| Tail | A | B | C |
|---|---|---|---|
| 250 µm flux, top 1% (142) | 36.6% [28.7, 45.1] | 27.5% [20.3, 35.6] | 0% [0, 2.6] |
| 250 µm flux, top 5% (708) | 11.6% [9.3, 14.2] | 6.4% [4.7, 8.4] | 0.4% [0.1, 1.2] |
| 70 µm flux, top 1% (52) | 44.2% [30.5, 58.7] | 42.3% [28.7, 56.8] | 0% [0, 6.8] |
| 70 µm flux, top 5% (258) | 16.3% [12.0, 21.4] | 12.0% [8.3, 16.6] | 0% [0, 1.4] |

Percentages include section-support losses, which are the same under A, B and C (61 clumps in l < 47). B excludes 50 clumps in l < 47 for coverage: 47 with a hole inside the ellipse and 3 at a map edge (5113, 6023, 7356). Excluded clumps have a median 250 µm flux of 607 Jy against 9.6 Jy for retained ones.

**Labels, cell D.** Binary class 1 among binary-eligible clumps is 1 of 13 under B's exclusions, 6 of 35 under A's, and 41% for all l < 47 (n = 2,892). Uncorrected Fisher p = 0.020 (B) and 0.005 (A). Excluded clumps may lean toward class 0 (mean class ≤ 1.5), but the samples are small, several comparisons were made, and 42 of the 50 have only the older v3 labels. Presence rates are consistent with the rest.

## Independent check

- All 17,596 rows of the rule table: 2,920,936 cells compared, 0 mismatches. 4- and 8-connectivity and a stricter stencil change no decision.
- 85 of 85 headline counts; all brightness tables and label tables: 0 differences.
- 151 extracted clumps: 1,880,094 pixels agree to 1.6e-7 against input size; 0 NaN mismatches; no stored pixel filled. Six images exceed 1e-5 against the pixel's own value (near-zero pixels), as before.
- Fill function: identical to an independently written one on 405 of 405 images. 45% of filled pixels (869 of 1,948) have tied nearest neighbours, so the tie rule matters.
- Not checked independently: assembly of the 7-channel input beyond the fill, and the shared-identity components.

## What I saw

- **Recovered clumps (81):** holes are outside the ellipse, mostly small, and the fill makes smooth patches. Two (7831 and 7848) have over 5% of a band filled and show large filled areas near bright emission. A few holes lie immediately beside the ellipse (18975, 20682).
- **Excluded clumps (50):** most holes cover the target's own bright centre. Some are large regions beside it.
- **Bright complete clumps (20):** clean and centred, with no missing pixels. Some have a neighbour as bright as the target.
- **Not all holes are at bright peaks.** Several single-pixel holes lie in faint regions (for example 21068, 12140, 11255), and so do the small 160 µm ones (19928, 19930, 19938, 19953, 19956). Saturation is therefore unlikely to explain every hole. The cause is unresolved.

This was one pass by eye, not the formal pass/question/fail scoring in spec v1 section 10.

## Remaining before a freeze

1. The user looks at the sheets.
2. The user confirms or changes the items marked [proposed] in v1 and v1.1.
3. Decide how to handle the unresolved bright loss: report it as a limitation (recommended) or use option C.
4. Then: fit normalization on training clumps, re-run the splits, catalogue inputs and catalogue models on the final IDs, and build the full set.
