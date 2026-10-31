# Claude–Codex matching debate: Claude's conclusions

22 October 2026. Written at the user's request. Codex will write a separate synthesis.

**Scope.** This note records where Claude's position ended up after three rounds of debate with Codex about the infrared cross-matching policies. It does **not** edit the established policy record (`Policies/positional_crossmatch_policies.md` and its copy in `Reviews/`) or the original review (`Reviews/2026-10-22_matching_policy_claude_review.md`). No pipeline was run and no catalogue was downloaded. The changes these documents need are listed in §8 for the user to approve.

---

## 1. Sources and what was verified

"Verified" means I fetched the arXiv abstract page or the official documentation myself on 22 October 2026. I did **not** verify section or page anchors myself. Where Codex reports one, it is labelled as Codex's.

| Source | Link | Verified by me | Codex adds |
|---|---|---|---|
| Pineau et al. 2017, A&A 597, A89, "Probabilistic multi-catalogue positional cross-match" | [arXiv:1609.00818](https://arxiv.org/abs/1609.00818), DOI 10.1051/0004-6361/201629219 | Abstract: one χ² candidate test across n catalogues with 2(n−1) degrees of freedom; spurious matches estimated from the size of the acceptance region; Bayesian probabilities over every combination of hypotheses; results independent of catalogue order; positional only, with photometry treated separately | — |
| Budavári & Szalay 2008, ApJ, "Probabilistic Cross-Identification of Astronomical Sources" | [arXiv:0707.1611](https://arxiv.org/abs/0707.1611), DOI 10.1086/587156 | Abstract: Bayesian matching across several observations that treats them all symmetrically; a Bayes factor computed under circular positional errors; can add physical properties such as colour | ApJ 679, 301 |
| Lang, Hogg & Schlegel 2016, "WISE photometry for 400 million SDSS sources" | [arXiv:1410.7397](https://arxiv.org/abs/1410.7397), DOI 10.3847/0004-6256/151/2/36 (an AJ DOI) | Abstract: forced photometry with The Tractor on unWISE coadds, using SDSS positions, star–galaxy separation and shapes as priors, with the WISE PSF modelled; sources blended in WISE but resolved in SDSS still get fluxes | AJ 151, 36; method in §II |
| Hurley et al. 2017, "XID+: the probabilistic de-blender for Herschel SPIRE maps" | [arXiv:1606.05770](https://arxiv.org/abs/1606.05770), DOI 10.1093/mnras/stw2375 | Abstract: Bayesian (Stan) photometry at known positions; a 24 μm catalogue as the positional prior; full posterior flux distributions | MNRAS 464, 885 |
| Kobulnicky et al., "Effects of diffuse background emission and source crowding on photometric completeness in Spitzer IRAC surveys: the GLIMPSE Catalogs and Archives" | [arXiv:1305.6585](https://arxiv.org/abs/1305.6585) | Abstract (the arXiv page says "accepted for publication in ApJS"): artificial-star tests; completeness depends strongly on how bright and structured the local background is; up to **5 mag** of sensitivity lost in bright regions, worst at **5.8 and 8.0 μm** where PAH emission is complex; incompleteness comes mainly from **structure in the diffuse background**, not photon noise; 90% completeness given against source density for crowded plane fields. The abstract covers the GLIMPSE Catalogs and Archives together and doesn't compare them separately | — |
| IRSA GLIMPSE column descriptions | [link](https://irsa.ipac.caltech.edu/data/SPITZER/GLIMPSE/gator_docs/GLIMPSE_colDescriptions.html) | The Catalog removes sources within 2.0″ of another; the Archive keeps them down to 0.5″. The Catalog removes sources inside a saturated star's profile and blanks fluxes too bright to measure reliably. The Catalog has higher S/N thresholds | — |

---

## 2. Established literature methods versus our own provisional choices

| Element | Status | Basis |
|---|---|---|
| Matching several catalogues jointly using positional uncertainties | **Established** | Pineau 2017; Budavári & Szalay 2008 |
| Using higher-resolution positions to attribute low-resolution flux | **Established** | Lang 2016 (WISE specifically); Hurley 2017 |
| GLIMPSE completeness depends on background and crowding, for both Catalog and Archive | **Established** | Kobulnicky; IRSA documentation |
| Pair radii of 1″, 2″ and 1.2″, mutual nearest, one candidate per side | **Ours.** Chosen from our own radius sweeps and shifted controls | Our diagnostics only |
| The original 5″ star-count blend veto | **Ours.** No literature basis found | — |
| GLIMPSE as the centre of each group | **Ours.** A *candidate* simplification to **test** (cells C and D in §4). It isn't scientifically validated and hasn't been chosen. The motivation: GLIMPSE sits between UKIDSS and WISE in sharpness, and its bands overlap WISE W1/W2. Joint matching would also need UKIDSS per-source position errors, which our download lacks, but that's only one consideration | Joint matching (Pineau; Budavári & Szalay) is the established method |
| Flux-dominance proxy: the matched GLIMPSE star's share of GLIMPSE 3.6/4.5 μm flux within 5″ | **Ours.** A catalogue-level stand-in for forced photometry | Lang and Hurley fit pixels with PSF models; we only add up catalogue fluxes |
| Cut-offs of 80% and 50%, a 0.7–1.3 slope, 80% agreement, a 10% unknown ceiling, a 2″ UKIDSS–WISE gate | **Ours, arbitrary.** Exploratory only | None |

**Key distinction.** The literature supports the *principle*: attribute WISE flux using sharper positions, and judge a group jointly rather than pair by pair. It does **not** support our specific ratio or any of our numbers.

---

## 3. Claude's positions: initial → revised

| Topic | Initial position (earlier review and discussion) | Revised position | Why it changed |
|---|---|---|---|
| Three-survey rule | Disagree. Replace it with GLIMPSE-centred grouping | **Still disagree with the current rule, but GLIMPSE-centred grouping is now a candidate to *test*** (cells C and D), not a chosen replacement. Codex agrees the current rule is a major bottleneck and independently counted 451 kept and 17,479 held back, 17,449 of them without a UKIDSS–WISE pair | The alternative hasn't been validated yet |
| UKIDSS–WISE check in a group | Must be within ~2″ | **A diagnostic only, not a rule** | Codex: GLIMPSE–UKIDSS ≤ 1″ and GLIMPSE–WISE ≤ 2″ already imply UKIDSS–WISE ≤ 3″, so 2″ is a new, unmeasured gate. Joint matching (Pineau) is the principled replacement once UKIDSS position errors are available |
| Review §10.4: UKIDSS-only neighbours are too faint to matter | Inferred from GLIMPSE not detecting them | **Retracted** | IRSA: the Catalog removes neighbours within 2″, stars near saturated ones and very bright fluxes, so absence says nothing about faintness. Kobulnicky: completeness is lost to background structure and crowding |
| "The two blend tests disagree in all 17,449 groups" | Stated as a fact | **Softened** to: "17,449 groups lack an accepted UKIDSS–WISE pair; the reasons haven't been tabulated group by group" | The counts show the pair is missing, not that blending is the universal cause |
| GLIMPSE Archive | Better for counting neighbours | **Required before the proxy is trusted, but still not complete** | Archive keeps neighbours down to 0.5″. Kobulnicky shows the Archive is also incomplete in bright, structured, crowded fields, which is where our clumps are |
| Name and meaning of the ratio | "Our star's share of the WISE light" | **"GLIMPSE neighbour-flux dominance proxy"**, not the actual fraction of WISE contamination | Differences in bandpass and PSF weighting, aperture sums versus PSF fits, colour terms, variability, and flux that's missing or blanked |
| Missing or blanked flux | Not handled | **`blend_unassessed`, never treated as zero** | Codex |
| Who the share belongs to | One value per WISE source | **One value per (WISE source, nominated GLIMPSE partner).** Only the GLIMPSE partner in an accepted pair gets a share. Two competing GLIMPSE partners never both get "clean". In a three-survey group, UKIDSS and WISE must both link to that **same** GLIMPSE partner. UKIDSS–WISE pairs with no GLIMPSE partner are `blend_unassessed` | Codex (a). My "property of each WISE source" wording was imprecise |
| Cut-offs and validation numbers | 80%/50%; slope 0.7–1.3; ≥80% image agreement; ≤10% unknown | **Exploratory diagnostics, not pass criteria.** Report uncertainties and break the results down by crowding and background | Codex (c). For example, 8 successes out of 10 has a 95% Wilson interval of about **0.49–0.94**, which can't establish reliability. The unknown fraction is about coverage and says nothing about the validity of the assessed subset |
| Testing the changes | One combined change | **A 2×2 design** (§4) | Separates the effect of each change |
| Comparing WISE with summed GLIMPSE flux | Proposed as the main validation | **Necessary, not sufficient** | Differences in PSF and aperture, colour terms and variability. Image checks and downstream sensitivity tests are also needed |
| When the proxy can become a rule | After checks pass | **A rule for screened use, with no forced photometry required, if validation supports the scientific claim being made.** Forced photometry stays the established long-term route | Agreed with Codex (d) |
| Parent flux audit (`f350` vs `Fint`) | Tests identity and constrains decomposition | **Supports identity and constrains decomposition, but can't prove the ellipse is right.** Use `f350`, not `fsc350`. Independence between the two fluxes is unproven, so calibrate on the 677 exact matches | Agreed |
| Same-ID integrity check | Compare every column | **Compare every delivered catalogue column, excluding query and clump columns** (`clump_id_01`, `cntr_01`, `dist_x`, `pang_x`, `upload_*`). Zero RA/Dec conflicts doesn't mean the photometry was checked | Codex |

---

## 4. The 2×2 experiment (specified explicitly)

All four cells reuse the saved G3 candidate pairs. **The position and one-candidate rules are unchanged in every cell:** the 1″, 2″ and 1.2″ radii, mutual nearest, one candidate per side, and outside-ellipse competitors.

| | **Star-count WISE veto** (current: ≥2 sharper-survey stars within 5″, applied to both GLIMPSE–WISE and UKIDSS–WISE) | **Anchored GLIMPSE dominance proxy replaces BOTH count vetoes** |
|---|---|---|
| **All-three-pairs rule** | Cell A = G3 as it stands | Cell B. The UKIDSS–WISE pair still needs its own position and one-candidate tests. Its blend status is the proxy for the **same** GLIMPSE partner, and it is `blend_unassessed` when no GLIMPSE partner exists |
| **GLIMPSE-centred rule**, a candidate to test. A three-survey group is accepted when GLIMPSE–UKIDSS and GLIMPSE–WISE both pass all their usual tests. The UKIDSS–WISE position and one-candidate tests are **still computed and reported** for each group, but passing them is **not required** for acceptance | Cell C | Cell D |

**Every detection in every cell gets exactly one final status**, so no star sits in neither table.

**Known limitation of cell B.** About 5,208 WISE sources have more than one UKIDSS candidate within 1.2″. Their UKIDSS–WISE pair fails the one-candidate test whatever the proxy says. So cell B alone won't restore many three-survey groups. That is expected, and part of what the 2×2 is meant to show.

---

## 5. Remaining empirical uncertainties

1. **Why each of the 17,449 groups lacks a UKIDSS–WISE pair.** Was it the blend flag, more than one candidate, not mutual nearest, or beyond the radius? Not yet tabulated.
2. **How incomplete the Archive is around our clumps.** Kobulnicky shows losses of up to 5 mag in bright, structured backgrounds. The 3.6 and 4.5 μm bands used for the proxy are less affected than 5.8 and 8.0 μm, but they aren't immune.
3. **Whether the proxy predicts the WISE flux excess.** Systematics from colour terms, the PSF-fit versus aperture-sum difference, and variability are not yet quantified.
4. **Which sources end up `blend_unassessed`.** Are they mostly saturated, very bright or crowded sources? Bright protostars could be over-represented.
5. **Whether the downstream evolutionary-class result changes** with the grouping rule and the proxy cut-off.
6. **Parent identity:** the `f350` vs `Fint` flux audit and the bias from excluding 5,228 clumps are still not run (original review A3 and A4).

---

## 6. Bounded next steps

Planned sequence only. None of it was carried out in this review and planning task. Each step is either read-only or a new versioned run.

1. **Tabulate failure reasons** for the 17,449 groups, using existing outputs. No new data needed.
2. **Archive query limited to our 65″ cones**, using the same upload file and provenance as the earlier downloads. Neighbour flux only. Keep both the quality-screened and the unscreened version.
3. **Compute the anchored proxy** from the Catalog and from the Archive, and report how many sources change category.
4. **Run the 2×2** (§4) as new versioned runs. G3 stays unchanged.
5. **Exploratory validation**, reported with uncertainties and broken down by crowding and background level:
   - The brightness-offset trend: W1 − [3.6] and W2 − [4.5] for the matched star, plotted against the proxy, with zero points from isolated sources split by colour.
   - Blind image checks (IRAC 3.6 and unWISE W1) in each proxy bin, using a sample big enough that the intervals mean something.
   - What the `blend_unassessed` sources look like.
   - How sensitive the downstream class fractions are to the cut-off, for example 70%, 80% and 90%.
6. **Decide** whether the proxy becomes a rule for screened use, based on step 5 and the scientific claim being made. Record the decision and the evidence in the policy record.
7. **Longer term:** Tractor forced photometry on unWISE (Lang 2016), and joint multi-catalogue matching once UKIDSS per-source position errors have been retrieved (Pineau 2017; Budavári & Szalay 2008).

---

## 7. Remaining divergences with Codex

No principled disagreement remains. Small differences in emphasis:

- I'd still treat the brightness-offset trend as the **most informative single check** of the proxy. Codex stresses that no single check is sufficient. We agree that all of the step 5 checks are needed.
- The exact choice of cut-off stays open until step 5. Neither of us proposes a number as established.

---

## 8. Changes to existing documents, pending user approval (not made here)

- **Original review, §10.4:** retract the "too faint to matter" inference, and soften "the blend tests disagree in all 17,449" as in §3 above.
- **Original review, §10.7, and policy record §8:**
  - Make the UKIDSS–WISE check a diagnostic.
  - Rename the proxy.
  - Define the share per (WISE source, GLIMPSE partner), with the same-partner requirement for three-survey groups.
  - Use `blend_unassessed` for missing flux.
  - Mark every threshold as exploratory.
  - Add the 2×2 design and the citations in §1.
- **Policy record §8.3:** split the two changes (grouping rule and blend test) into separate rows, each with its own rationale.
- Edit both copies of the policy record together.
