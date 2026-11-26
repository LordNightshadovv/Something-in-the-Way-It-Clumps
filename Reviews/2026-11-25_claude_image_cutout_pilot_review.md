# Image-cutout pilot review (100 clumps, spec v1)

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-25.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: Claude (Opus) wrote the spec and this review, and looked at all 12 contact sheets. One Claude Sonnet subagent (requested at xhigh effort) wrote and ran the pilot. A second Claude Sonnet subagent (requested at xhigh effort) wrote and ran the independent check without opening the pilot's code.
Independence: the reviewer wrote the specification and directed both subagents, so this is an internal supervising review. The checking code is independent of the builder's code, but not of the specification or of this session. Not an external scientific validation.
Attribution evidence: current chat, spawn and write records; [independent evidence](2026-11-25_claude_image_cutout_pilot_evidence/).
Revision history: 2026-11-25, Claude: initial version.

Reviewed: [pilot run](../Runs/2026-11-25_image_cutout_pilot_v1/README.md) against [spec v1](../Policies/image_cutout_policy_v1.md) (sha256 33848d38…2554e).

## Verdict

The pipeline produces correct images. **The pilot is not formally passed**: the user has not yet inspected the sheets, the per-image pass/question/fail scoring has not been done, and the pixel criterion fails as literally written on 15 near-zero pixels (below). **The missing-data rule should not be frozen as proposed**, because it preferentially removes the brightest clumps.

## Checks

| Item | Result |
|---|---|
| Pixels, all 100 clumps, 1,248,622 values | Agree with independent code to 1.6e-7, measured against the size of the interpolated inputs. Against the pixel's own value, 15 pixels exceed 1e-5 (max 1.15e-4; largest absolute error 1.5e-4 MJy/sr). All are near zero, so this is rounding. |
| Missing pixels | 0 mismatches. All 1,378 invalid pixels are explained by missing or zero-coverage source pixels. |
| Geometry, ellipse, background mask | No mismatches: centre, orientation and grid all agree. |
| Background values | Agree to 1.6e-7 with clipping based on the MAD scatter. |
| Map choice, one map per band | 500 of 500 agree. |
| Selection and labels | Counts, strata, stress ranks and 100 of 100 labels agree. No clump with l ≥ 47. Random draws were not re-derived. |
| Whole-sample coverage | All 17,596 parents recomputed, 0 differences. |
| Rebuild with final code | Pixels, headers (except date and checksum cards) and manifest identical. Needed because one script was edited after the build. |
| Tests | 45 of 45 pass; builder-side automatic checks pass on 100 of 100. |

## Sample

| Partition | Zero-buffer set | Final under the strict rule | Lost |
|---|---:|---:|---:|
| Train | 11,217 | 11,152 | 65 |
| Validation | 2,855 | 2,802 | 53 |
| Test | 3,433 | 3,425 | 8 |

The single-map rule loses at most 0.28% extra in any partition, under the 1% limit in spec section 4.

## Main finding: missing data is tied to brightness

Across all parents, 127 are incomplete at 250 µm. All 127 holes are inside the map; none touch its edge. The holes sit in very bright surroundings: 70% have a ring median above the map's 99th percentile. In the pilot's 14 incomplete clumps the source pixels are NaN with zero coverage. Detector saturation, or masking by the map-making, is the likely cause but is **not established**.

Among train and validation parents:

- Median catalogue 250 µm flux is 171 Jy for the 121 incomplete clumps and 9.5 Jy for the retained ones.
- 52 of the brightest 142 (top 1%) at 250 µm are incomplete: 37%, 95% interval 29–45%.
- By the brightest v1 pixel at 250 µm, 33 of the top 50 are lost (all causes; l < 47).
- In 75 of the 121, no invalid pixel lies inside the target ellipse. The hole is elsewhere in the field, often at a brighter neighbour. In 46 it overlaps the ellipse.
- Labels (cell D): among labelled clumps incomplete at 250 µm, presence-positive is 19 of 75 (25%) against 21% for the retained. Binary class 1 is 3 of 19 against 41%, uncorrected p = 0.03. These samples are too small to conclude anything. The 44 clumps already excluded in November were not included in this label comparison.

v1 already excluded 47 of the incomplete clumps, so the catalogue baselines were also fitted without the most extreme bright clumps.

## Other findings

1. **v1 stitching.** The six v1 cutouts checked are offset by 66–468 MJy/sr at 160 µm where two maps meet, with a visible step in several. The single-map versions show no seam.
2. **Background.** 2.0× instead of 1.5× masking shifts the estimate by about 0.1 of the local scatter (median). Omitting neighbours rarely matters, but shifted one clump (12008, 70 µm) by 4.1 scatter units. Keep the 1.5× mask with neighbours. No clump fell below 500 pixels. The 2.0× variant differs slightly from the spec's reading for 12 clumps; conclusions do not change.
3. **Unlisted neighbours.** Bright sources outside the parent list are visible, for example around 21098. They are not masked.
4. **70 µm-dark clumps.** In at least one (5420), background subtraction makes the dark centre negative. It may be real absorption.
5. **Images to inspect:** 19483 (ellipse misses much of the bright source) and 10620 (sharp dark edge at 350 and 500 µm).
6. **Gaps in the pilot.** No complete very-bright clump was tested, because all four chosen were incomplete. No footprint was near a map border. The three lowest-ranked crowded clumps came from a 21-way tie and lie close together.

## Proposed spec changes (none applied)

1. **Section 5, missing data:** see the decision below.
2. **Section 11:** compare pixel errors with the size of the interpolated inputs, not with the pixel's own value.
3. **Section 6:** state that clipping uses 1.4826 × MAD, and that 2.0× scales every ellipse.
4. **Section 2:** state the coordinate frame (astropy's FK5-based Galactic frame). Other definitions differ by 0.024″, enough to change pixel values.
5. **Section 4:** state the fallback for incomplete bands (map with the most valid pixels) and the rule's ±4° window.

## Decision for the user: incomplete clumps

| Option | Excluded for 250 µm holes, train + validation | Consequence |
|---|---|---|
| A. Strict (as proposed) | 121 | Simple and fully real pixels, but loses 37% of the brightest 1%. |
| B. Exclude only if a hole overlaps the target ellipse | 46 | Recovers 75. Holes elsewhere are filled with the nearest valid value and marked in a mask channel. The remaining loss is reported as a selection effect. |
| C. Keep all | 0 | Fills the centres of the brightest clumps with invented values. With so few examples the network may not learn to ignore the mask. |

**Recommendation: B**, with C as a sensitivity. B has not been built, and its effect on bright-clump loss has not been measured. Any clump outside the November partitions needs the split construction re-run, including the catalogue inputs.
