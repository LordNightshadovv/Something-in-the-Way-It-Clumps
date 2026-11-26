# Hi-GAL image-cutout policy v1.1 — clumps with holes

Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant.
Model / reasoning effort: claude-opus-5-5 / not verified.
Date: 2026-11-25 (pilot and review date; see revision history).
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411.
Contributors and roles: the user chose option B from the [pilot review](../Reviews/2026-11-25_claude_image_cutout_pilot_review.md). Claude (Opus) wrote this amendment and chose the details marked **[proposed]**.
Independence: decision record by the assistant that supervised the pilot. Not an independent scientific validation.
Attribution evidence: current chat and this write record.
Revision history: 2026-11-25, Claude: initial version, written before option B was built.

## Status and scope

Amends [v1](image_cutout_policy_v1.md) (sha256 33848d38…2554e), whose bytes stay unchanged because the pilot records them. Where the two differ, this document governs. Everything else in v1 stands. **Still not frozen:** the user has not finished inspecting the pilot sheets, and the full dataset must not be built before a dated freeze entry.

## A. Missing data (replaces v1 section 5's main-sample rule)

1. **Main sample [user: option B].** A clump is kept if, in every band, no pixel whose centre lies inside the target FWHM ellipse is invalid. It is excluded if any band has an invalid pixel inside that ellipse.
2. **Holes only [proposed].** This applies to missing pixels forming interior holes of the source map. If any missing pixel in the field is connected to the unobserved area outside the map, exclude the clump (`map_edge`).
3. **Stored pixels stay NaN** with their per-band masks. Filling happens only when model inputs are made.
4. **Fill [proposed].** Each invalid pixel takes the value of the nearest valid pixel of the same band in the 50 × 50 field (Euclidean distance; ties go to the lowest row, then lowest column). Filled values are lower bounds on bright emission, not measurements. They must never be used for background, brightness totals, peaks or normalization constants.
5. **Validity channel [proposed].** One extra channel, 1 where all five bands are valid and 0 where any band was filled. The input is then seven channels: five bands, ellipse, validity. The channel is constant for nearly all clumps, so a network may not learn to use it. Report results with and without it.
6. **No limit on the filled fraction.** Clumps with more than 5% of any band filled are flagged and counted, not excluded.
7. **Report the remaining loss.** Excluded clumps are predominantly bright. Give their count, fluxes and the fraction of the brightest 1% and 5% lost, as a selection effect, in every result that uses the sample.
8. **Sensitivity:** option C, keeping every clump with a section-support pass, with the same fill and validity channel.

## B. Map choice when no map is complete (adds to v1 section 4) [proposed]

Choose, in order: fewest invalid pixels inside the target ellipse; most valid pixels in the field; nearest field longitude; lowest field longitude. One map per band, as before.

## C. Clarifications of what the pilot did (no change in behaviour)

- **Coordinates.** Galactic to equatorial conversion uses astropy's FK5-based Galactic frame.
- **Background clipping** uses 1.4826 × MAD around the median as the scatter for the 3σ clip.
- **The 2.0× background variant** scales the target and every other parent's ellipse.
- **Pilot pixel criterion.** Relative error is measured against the size of the interpolated inputs (sum of weight × absolute value), not against the pixel's own value.

## D. Sample consequences

The 47 clumps excluded in November return if they satisfy A. They must then pass the section-support and shared-identity rules, and the split exports, the catalogue inputs and the catalogue models are re-run on the same IDs. Validation and test IDs must stay identical across buffer settings. Test-section clumps are handled by coverage counts only until the final build.
