# Full image-cutout build (v2) review

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-27.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user approved the freeze and the full build and set an 85% CPU limit. One Claude Sonnet subagent (requested at xhigh effort) built the dataset. A second Claude Sonnet subagent (requested at xhigh effort) checked it with its own code. Claude (Opus) wrote this review and looked at 4 of 28 contact-sheet pages.
Independence: internal supervising review by the specification author. The checking code is independent of the builder's code but shares the specification, the validity definition and this session. Not an external scientific validation.
Attribution evidence: current chat, spawn and write records; [independent evidence](2026-11-27_claude_image_cutouts_v2_evidence/).
Revision history: 2026-11-27, Claude: initial version.

Reviewed: [run](../Runs/2026-11-27_image_cutouts_v2/README.md) against the [frozen specification](../Policies/image_cutout_policy_v1_2_freeze.md).

## Verdict

The dataset matches the frozen specification, and no check found a disagreement in any count, ID set, pixel, mask, constant or loader output. It is ready for model use on training and validation data. The user has not yet looked at the sheets, and the formal per-image scoring was not done.

## Counts (train / validation / test)

| Sample | 0′ | 1′ | 5′ |
|---|---|---|---|
| A | 11,152 / 2,802 / 3,425 | 11,136 / 2,802 / 3,425 | 11,082 / 2,802 / 3,425 |
| **B** | 11,201 / 2,834 / 3,429 | 11,185 / 2,834 / 3,429 | 11,131 / 2,834 / 3,429 |
| C | 11,227 / 2,858 / 3,432 | 11,211 / 2,858 / 3,432 | 11,157 / 2,858 / 3,432 |

B training is 2 higher than the freeze record (18975, 20682), as expected. Validation and test IDs are identical across buffers; training buffers are nested; A ⊂ B ⊂ C. No shared-identity component crosses sections.

## Checks

| Item | Builder | Independent |
|---|---|---|
| Pixels | 25 pixels per band on every clump; prior 251 FITS byte-identical; 200 clumps rebuilt identically | 437 clumps (300 random including test, plus all 138 incomplete): 5.45 million pixels agree to 1.6e-7 against input size |
| Arrays vs FITS | all 17,596 | all 17,596, 0 mismatches |
| Rule table, flags | 0 mismatches against option B | own rule table for all 17,596: 0 mismatches in 1.85 million cells |
| Ellipse and background | — | all 17,596; agree to 6e-8 |
| Splits and buffers | verified | all 27 ID lists equal; distances agree to 3e-9 arcmin |
| Catalogue inputs | 54 of 54 November files reproduced by hash | all train/validation rows equal to November; new rows equal an independent join |
| Normalization (45 sets) | fitted on training only | exactly equal |
| Loader | tested | bit-identical to an independent construction in 15 calls |
| Tests | 80 passed | — |

## Notes

1. **Near-zero pixels.** Against the pixel's own value, 47 of 2,185 checked band images exceed 1e-5 on near-zero pixels. All pass the criterion in v1.1 section C.
2. **Neighbour ellipse convention.** In clumps 14880, 20226 and 28850, one background-mask pixel differs if a neighbour's ellipse is oriented in its own local frame rather than the target's. Background counts change by 1 pixel. Not corrected; immaterial.
3. **Clump 23534.** Its `l_bol_over_mass` is empty, inherited unchanged from the November assembly; a simple ratio gives 0.194. The rule was not traced.
4. **Coverage column.** In `cutouts_*.csv` the 83 B clumps with filled holes show `all_five_band_coverage = False`. Select rows by the sample ID lists, not by that column.
5. **CPU.** Both agents kept to the user's 85% limit except for about 15 seconds near 100% early in the independent check, after which it used 3 workers at reduced priority.
6. **Extreme-brightness flag.** The threshold is a placeholder chosen by the builder (median + 4 robust deviations of log peak, sample B training); it only selects sheets.
7. **Test data.** Test images were extracted and checked numerically; no test image was viewed and no test label was read for analysis. The loader refuses the test partition unless told otherwise.

## Not done

The user's inspection of the sheets and the formal scoring; the field-recognition and brightness controls (v1 section 9); re-running the catalogue models on the new IDs.
