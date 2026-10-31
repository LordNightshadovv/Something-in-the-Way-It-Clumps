# Codex–Claude matching-policy discussion, 22 October 2026

Status: review and proposed validation plan. No pipeline changes or catalogue downloads were performed as part of this discussion. Agreement between agents is not scientific validation. Claude was consulted through its desktop conversation, “Matching and exception policy review”.

## Outcome

Keep reliable GLIMPSE Catalog detections as the initial matching anchors, but investigate the more complete Archive as an auxiliary neighbour inventory before trusting a flux-dominance filter. Test GLIMPSE-centred grouping against the existing three-pair requirement. Do not promote a raw catalogue-flux ratio to a measured WISE flux contribution. Do not add an uncalibrated UKIDSS–WISE 2 arcsec rejection gate.

The immediate next analysis is a per-group failure-reason table for the 17,449 held groups missing an accepted UKIDSS–WISE edge. A missing edge does not establish which veto caused its absence. More retained groups alone would not demonstrate a better method.

## Discussion roadmap and changes of view

| Stage | Question | Change and rationale |
|---|---|---|
| Round 1 | Does absence from the reliable Catalog imply negligible WISE contamination? | Claude withdrew that inference after the IRSA close-neighbour, saturation and flux-nulling rules were raised. Archive coverage became part of validating the proposed proxy rather than an optional improvement. |
| Round 1 | Should a hub require UKIDSS–WISE separation below 2 arcsec? | Claude agreed to treat this as a diagnostic pending calibration. Existing G–U <=1 and G–W <=2 imply U–W <=3 by the triangle inequality; 2 would be an additional selection. |
| Round 1 | How to isolate the effects of proposed changes? | Codex accepted Claude's 2-by-2 comparison over its initial sequential comparison: grouping rule and blend rule varied separately. |
| Rounds 1–2 | Can flux agreement prove the Elia–Molinari ellipse belongs to the same object? | Both retained a flux audit as supporting evidence. Codex accepted that it constrains some splitting scenarios; both rejected it as proof of identity or ellipse shape, especially if flux estimates share provenance. |
| Round 2 | Is a catalogue flux share a literature-established deblending method? | Both verified that published prior-based methods fit image pixels and propagate uncertainties. The proposed ratio and 80/50 percent cutoffs remain our own experimental choices. |
| Round 2 | Are all 17,449 absent edges due to contradictory blend vetoes? | Claude agreed to replace that causal assertion with the measured fact: these groups lack an accepted U–W pair; reasons need tabulation. |
| Round 3 | Can the proxy become a rule without building full forced photometry? | Codex clarified that it can, if validation supports the intended scientific use. Full Tractor/XID+ implementation is not a prerequisite imposed by this review. Flux closure alone is insufficient. |
| Round 3 | Is dominance intrinsic to a WISE source? | Codex requested an explicit nominated GLIMPSE anchor: the numerator changes if the proposed counterpart changes. A shared WISE label must not silently bless competing counterparts. |

## What the literature actually supports

1. **IRSA GLIMPSE documentation**, section “Catalog vs Archive (More Reliable vs More Complete)”. The Catalog removes neighbours closer than 2 arcsec, whereas the Archive permits separations down to 0.5 arcsec; saturation, nonlinear-flux nulling and acceptance thresholds also differ. Consequently, a reliable detection list is not necessarily a complete inventory of contaminating light. Use quality flags and compare screening choices; Archive is not ground truth. [Official documentation](https://irsa.ipac.caltech.edu/data/SPITZER/GLIMPSE/gator_docs/GLIMPSE_colDescriptions.html).
2. **Kobulnicky et al. (2013)**, “Effects of diffuse background emission and source crowding on photometric completeness…”, accepted for *ApJS* in the inspected preprint. The abstract describes artificial-star addition/recovery tests and crowding analysis: structured background and source density affect completeness of both Catalogs and Archives. This supports checks stratified by crowding and background, not an assumption of complete Archive recovery. [Author preprint, abstract](https://arxiv.org/abs/1305.6585).
3. **Pineau et al. (2017), A&A 597, A89**, “Probabilistic multi-catalogue positional cross-match”. The abstract describes a joint chi-square candidate test, competing association hypotheses, spurious-match estimates, and synthetic-catalogue validation. This supports joint uncertainty-aware association reasoning. It does not establish our GLIMPSE hub or any fixed angular threshold as optimal. [Paper and journal DOI](https://arxiv.org/abs/1609.00818), [DOI](https://doi.org/10.1051/0004-6361/201629219).
4. **Budavári & Szalay (2008), ApJ 679, 301–309**, “Probabilistic Cross-Identification of Astronomical Sources”. Sections II–V describe evidence, astrometric likelihoods and priors. This is precedent for probabilistic cross-identification, not a requirement to implement a new Bayesian pipeline immediately. [Full text](https://arxiv.org/html/0707.1611v3), [DOI](https://doi.org/10.1086/587156).
5. **Lang, Hogg & Schlegel (2016), AJ 151, 36**, “WISE photometry for 400 million SDSS sources”. Section II uses higher-resolution SDSS positions/profiles and Tractor fitting of WISE pixels. It demonstrates prior-based photometry for blended lower-resolution images. Our unweighted IRAC catalogue-flux sum does not perform that fit and cannot inherit its validation. [Full text, §II](https://arxiv.org/html/1410.7397v1), [DOI](https://doi.org/10.3847/0004-6256/151/2/36).
6. **Hurley et al. (2017), MNRAS 464, 885–896**, “HELP: XID+, the probabilistic de-blender for Herschel SPIRE maps”. The abstract describes position priors, posterior flux distributions and simulation tests. It supports uncertainty-aware image deblending. Its SPIRE/extragalactic setting is not direct validation of crowded Galactic WISE photometry. [Abstract](https://arxiv.org/abs/1606.05770), [DOI](https://doi.org/10.1093/mnras/stw2375).

Anchors above are sections or abstracts actually inspected; no unverified PDF page numbers are asserted. None of these sources establishes 80%, 50%, a 2 arcsec U–W gate, or the new validation cutoffs proposed during discussion.

## Proposed experiment

| | Existing neighbour-count veto | Experimental anchored GLIMPSE dominance proxy |
|---|---|---|
| Require all three accepted pairs | Existing G3 baseline | Change blend handling only |
| GLIMPSE hub: accepted G–U and G–W | Change grouping only | Change both |

In the proxy column, explicitly specify treatment of both WISE-related count vetoes. Use the same nominated G counterpart when transferring the assessment to a U–W edge in a triplet. Preserve other pairwise positional/uniqueness gates for the corresponding experiment. U–W-only cases without a suitable G anchor need a separate unassessed category. Record conflicts rather than resolving them by accidental processing order. Archive additions serve the neighbour inventory; preserve the baseline matching candidates for the controlled comparison.

## Bounded next steps

1. **Diagnose the held groups and reconcile accounting.** Record all applicable failure reasons (not just the first failed test), plus an explicitly ordered primary reason if useful. Ensure each detection has one terminal accounting status while retaining all candidate edges and flags. Compare intrinsic catalogue fields for repeated source IDs; exclude query/clump metadata.
2. **Obtain a scoped Archive neighbour sample.** Start with representative current fields, then the project footprint if warranted. Whole-Archive download is unnecessary for this question. Check query completeness/truncation, survey-product coverage, spatial margins around every assessed WISE position, duplicates, quality flags and null fluxes. Missing/invalid relevant flux is unknown, not zero. Avoid double-counting Catalog and Archive versions of one detection.
3. **Compute the proxy as a diagnostic and run the four experiments.** State aperture, nominated counterpart, bands, quality screening and denominator construction. Report recovered counts, ambiguous groups, unassessed fraction and shifted-position control results; controls estimate population contamination, not individual physical membership.
4. **Validate before promoting a rule.** Compare isolated and crowded sources, colour/flux residuals, and a bounded, stratified set of IRAC/WISE image examples with reviewers blinded to proxy bins where feasible. Account for PSF weighting, colour terms, variability, background and uncertainty. A few attractive examples or increased counts are insufficient. Report uncertainty in any measured success rate.
5. **Sensitivity and downstream impact.** Explore nearby thresholds (e.g. 70/80/90 percent as experiments), neighbour-screening choices and missingness. When classification results exist, measure changes in class fractions and the intended science conclusions. Do not claim this has already been done.
6. **Other audit tracks.** Compare unscaled Elia 350-micron flux with the appropriate PMW integrated flux; use exact-ID matches as a reference and inspect outliers. Compare retained/excluded clump evolutionary-stage and other relevant distributions before deciding whether bias correction is possible. Document the validated policy, then produce a separately named rerun.

## Remaining empirical questions

How much of the bottleneck is blend veto versus positional ambiguity? How much meaningful neighbour light does the Archive recover? How reliable is a given dominance value in different fields? Does the revised selection change evolutionary or YSO conclusions? Neither agent can settle these by agreement or citation alone.

Claude suggested numerical validation gates (slope 0.7–1.3, about 80% agreement in a small clean subset, and an approximately 10% unassessed ceiling). Codex objected to treating these newly invented numbers as established pass criteria. They should remain exploratory diagnostics unless a precision target and scientific loss tolerance justify a decision rule. A large unassessed fraction limits completeness; it does not automatically invalidate estimates for a well-characterized assessed subset.

## Final readback

Claude's separate [conclusions](2026-10-22_claude_matching_debate_conclusions.md) were read after round 3. Claude accepted the counterpart-specific proxy, withdrew the proposed numerical validation gates as acceptance criteria, and reported no principled disagreement. Codex agrees on this proposed experiment, not on a claim that the hub or proxy has already been validated. Claude emphasizes the brightness-offset trend; Codex emphasizes combined evidence and selection effects.

A final clarification message requested consistent wording: in hub experiments U–W gates can still be computed but do not veto a triplet supported by G–U and G–W; the hub is a hypothesis to test; this review's limited scope should not become a blanket requirement to request permission for every future authorized read-only action. No additional substantive research round was requested.
