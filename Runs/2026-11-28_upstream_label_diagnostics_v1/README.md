# Upstream label diagnostics v1 (read-only: P1, P2, P4) and P5 geometry helpers

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment; not independently verified) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output here and wrote this README and `DECISIONS_FOR_USER.md`. The diagnostics follow the 2026-11-28 remediation prompt (P1, P2, P4, P5), which Antigravity drafted from its independent audit (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e) at the user's request; the Claude primary assistant relayed the brief.
Independence: same-agent implementation, checks and analysis. Not an independent check. The figures were compared with the audit's, but the audit's own computation was not rerun.
Attribution evidence: spawn brief and write records of the current session. Model identifier from the subagent's own environment statement. `Reviews/AUTHORSHIP.md` was not edited; the supervisor should add the index entry.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28, Antigravity (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e): corrected P4 disconnected-chain breakdown (`G–U–W` vs `U–W–G`) to match `p4_uw_edge_deletion_summary.json` and added `.drop_duplicates()` guard in `p4_uw_edge_diagnostics.py`.

> **Read-only.** Nothing here changes an upstream rule, a label, a frozen run or a frozen script. The only decisions taken are listed in [DECISIONS_FOR_USER.md](DECISIONS_FOR_USER.md) and are the user's to make.
> **Test discipline.** Only train and validation files were read from the model-ready assembly (`ids_train_*`, `ids_validation_*`, `y_train_*`, `y_validation_*`; the `y_` files only to confirm that the join reproduces the assembly's own presence rows). No test-partition file was opened or named in code, and no model was fitted or scored. Split-aware numbers are label counts and label base rates in train and validation. All other counts are whole-catalogue and split-agnostic. `outputs/*provenance.json` records `test_partition_files_read: []`.

## Results against the audit

| Item | Audit figure | This run (Cell D unless stated) |
|---|---|---|
| P2: native Class I/II YSOs that are `unmatched_under_policy` with an in-radius candidate (not count-eligible) | 548 (547–622 across cells) | **548** (A 621, B 547, C 622, D 548) |
| P2 (i): has a GLIMPSE–AllWISE candidate within 2.0″ (`GW_candidate_count_within_radius > 0`) | not decomposed | **321** entities (182 GLIMPSE, 139 AllWISE; 312 clumps) |
| P2 (ii): `GW == 0` and `GU > 0` (GLIMPSE, vetoed only by a UKIDSS star within 1.0″) | the audit attributes the veto to UKIDSS stars | **218** entities (152 Class II, 66 Class I; 217 clumps) |
| P2 (iii): `GW == 0`, `GU == 0`, `UW > 0` (AllWISE, vetoed only by a UKIDSS star within 1.2″) | not decomposed | **9** entities (9 clumps) |
| P2 remainder | | 0 |
| P1: presence-zero clumps with `N_classified == 0` | 1,007 (7.6% of 13,268) | **1,007** |
| P1: presence-zero clumps with `N_eligible_non_excess == 0` | 1,122 | **1,122** (115 of them have a classified contaminant) |
| P1: Cell A zeros with `N_classified == 0` | 1,678 (12.6%) | **1,678** (also 1,835 with `N_eligible_non_excess == 0`) |
| P4: UW edges deleted by the hub rule | not counted | C **481** of 495 gated; D **480** of 495 |
| P4: deleted edges whose removal disconnects a component | "non-triangle chains" | C **30**; D **49** |
| P4: native Class I/II detections in those components | | C **9**; D **7** |

The audit's P2 sentence ("547–622 native YSOs are disqualified solely because unused UKIDSS stars fall within 1.0″") is accurate as a count of vetoed YSOs but not as a statement of cause: 321 of the 548 (59%) also have an AllWISE candidate within 2.0″, which is a different, cross-survey ambiguity. Only 227 (41%; 218 + 9, the same in every cell) are vetoed by UKIDSS neighbours alone.

## P2: in-radius veto decomposition (`scripts/p2_p1_diagnostics.py`)

Selection: `terminal_status == unmatched_under_policy`, survey GLIMPSE I or AllWISE, native label Class I, I\*, I recovered, II or II TD, `has_in_radius_candidate == True` (all are `count_eligible == False`). `cell_D_detection_labels.parquet` and `four_way/cell_D_detection_accounting.parquet` agree on every shared column (compared by key; the labels file is the accounting ledger in another row order). The entity label equals `native_classifications.parquet` for every one of the 548. Outputs: `p2_p1_results.json` (all four cells), `p2_unmatched_native_yso_entities_by_category.csv` (one row per entity), `p2_hypothetical_gw_only_clump_table.csv` (one row per affected clump).

Hypothetical only: if `has_in_radius_candidate` counted only GW candidates, the 227 entities with `GW == 0` would become count-eligible and add one to `N_I` or `N_II` of each clump they link to. Cell D: 226 clumps contain a freed entity (10 of them also contain an entity that stays vetoed). Presence: 151 clumps would go null → 1 against v3.1 (148 `possible_yso_unresolved`, 3 `possible_yso_unresolved;conflict`), 150 against the draft v3.2 labels, and 75 are already 1. No clump with a freed entity is presence 0. The class tasks: 151 clumps would gain a defined `mean_class` and `binary_class`; of clumps already defined, 15 would change `binary_class` and 42 `mean_class`. The UKIDSS-only null rule is untouched and no upstream file is changed.

## P1: unclassifiable zeros (`scripts/p2_p1_diagnostics.py`)

Zero clumps are the v3.1 `has_detected_yso == 0` clumps (identical to the zero class of the draft v3.2). `N_classified` and `N_eligible_non_excess` come from the Evo-Stats primary clump statistics (equal to the v2 `N_classified`). All 1,007 Cell D zeros with `N_classified == 0` have at least one recorded GLIMPSE/AllWISE detection, so none is caught by the 13-clump rule: their detections all failed the branch quality gates.

Join to the assembly v2 ID files (train and validation only; validation IDs are identical at buffers 0, 1 and 5). The join reproduces the assembly's presence mask and label for every train and validation row in all four cells (`crosscheck_vs_assembly_v2_train_validation_presence_rows`). Cell D, buffer 0:

| Split | Partition rows | Presence rows | Positive | Zero | Zero with `N_classified == 0` | Zero with `N_eligible_non_excess == 0` | Base rate (all rows) | Base rate without `N_classified == 0` zeros |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 11,217 | 10,851 | 2,299 | 8,552 | 598 | 661 | 21.19% | 22.42% |
| validation | 2,855 | 2,774 | 571 | 2,203 | 181 | 201 | 20.58% | 22.02% |

Cell A, buffer 0: train 921 and validation 250 zeros with `N_classified == 0`. Buffers 1 and 5 and all four cells are in `p1_train_validation_label_counts.csv`. `p1_unclassifiable_zero_clumps.csv` lists every flagged clump (all four cells) with `in_train_buffer{0,1,5}` and `in_validation_buffer0` flags, for the later metric sensitivity; clumps in neither file (`not_in_train_or_validation_buffer0`) belong to the test partition or are outside the assembly, and the test ID file was deliberately not read. **No metric was computed.** The comparison of model scores with and without these rows belongs to the later rerun.

## P4: U–W edge deletion in cells C and D (`scripts/p4_uw_edge_diagnostics.py`)

The frozen script (`build_four_way_detection_ledgers.py` lines 46–49, cells C and D only) keeps a gated U–W edge only if its UKIDSS end has no G–U edge and its AllWISE end has no G–W edge. The diagnostic re-expresses the gate code (position gate, blend flag, cell B/D proxy gate, 1.0″/2.0″/1.2″ radii), rebuilds the components, and **reproduces the frozen `cell_{C,D}_detection_accounting.parquet` exactly** (status and group ID of every grouped detection: 518,726 detections in C, 522,605 in D; no difference). It then rebuilds the components with every U–W edge kept and compares.

| | Cell C | Cell D |
|---|---:|---:|
| Gated G–U / G–W / U–W edges | 247,558 / 20,741 / 495 | 247,558 / 24,236 / 495 |
| U–W edges deleted (kept) | 481 (14) | 480 (15) |
| Deleted edges inside a triangle (component stays connected) | 451 | 431 |
| Deleted edges that disconnect | 30 (22 at a UKIDSS hub, 8 at an AllWISE hub) | 49 (42, 7) |
| Disconnected components, all three-member chains (22 G–U–W + 8 U–W–G in C; 42 G–U–W + 7 U–W–G in D); four-member G1–U1–W1–G2 chains | 30; none | 49; none |
| Their status if the U–W edges were kept | all `held_unresolved` | all `held_unresolved` |
| Pieces after deletion | 30 accepted pairs + 30 unmatched singletons | 49 + 49 |
| Extra connected groups created | 30 | 49 |
| Entities (held members count one each) before → after | 90 → 60 | 147 → 98 |
| Native Class I/II detections in the components | 9 (8 GLIMPSE, 1 AllWISE) | 7 (6, 1) |
| Of those, count-eligible now (accepted pair) | 8 | 6 |
| Clumps linked to those entities | 8 | 6 |

The deletion therefore turns would-be `held_unresolved` chains into an accepted pair plus a separate singleton (22 G–U + W and 8 G–W + U in C; 42 G–U + W and 7 G–W + U in D); it creates 30 and 49 extra connected groups but fewer entities, because a held group counts each member separately. It increases counted YSOs, it does not lose them. Hypothetically restoring the U–W edges would make those native YSOs held and remove them from `N_I`/`N_II`: in Cell D the 6 clumps that depend on them would all go from presence 1 to null; in Cell C 4 of 8 clumps would (the other 4 keep another YSO). The audit's example chain G1–U1–W1–G2 does not occur in C or D. Cells A and B do not delete these edges (not analysed here). Outputs: `p4_uw_edge_deletion_summary.json`, `p4_disconnected_components_cell_{C,D}.csv`, `p4_native_yso_in_disconnected_components_cell_{C,D}.csv`.

## P5: what the frozen lines do, and the corrected helpers (`scripts/p5_geometry.py`)

Neither frozen script was edited. If new overlays or offset diagnostics are generated, use these helpers.

**Blinded-review ellipse overlay**, `Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/prepare_blinded_image_review.py` line 88:

```
a=FWHMA/2; b=FWHMB/2; pa=rad(PA); t=linspace(0, 2π, 181)
east  = a·cos t·cos pa − b·sin t·sin pa;   north = a·cos t·sin pa + b·sin t·cos pa
era   = pmw_ra + east/(3600·cos(pmw_dec));  edec = pmw_dec + north/3600
ex, ey = wcs.world_to_pixel_values(era, edec)
```

The parent ellipse is defined in the Galactic frame by the G3 convention used (correctly) in `Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py` lines 201–202: axis A (FWHMA/2) lies on the bearing PA − 90° and axis B (FWHMB/2) on the bearing PA, bearings measured from Galactic north through Galactic east, with q = (x_A/a)² + (y_B/b)². The overlay (1) applies the east and north offsets along ICRS east and north, so it never rotates to the Galactic frame. For the 17,596 parent clumps Galactic north lies 59.7° to 62.9° west of celestial north (computed here), so the drawn ellipse is rotated by about 60° to 63° from where the filter put it; and (2) it treats PA as a mathematical angle counter-clockwise from east, putting axis A on the bearing 90° − PA and axis B on −PA instead of PA − 90° and PA, which mirrors the rotation sense. Only PA = 0° and 90° agree with G3 in that respect. The production filter that decides which sources lie inside the ellipse is correct; only the drawing (and any review judgement of the drawn ellipse) is affected.

Correct form: `ellipse_outline_icrs(ra, dec, fwhma, fwhmb, pa)` offsets in the Galactic tangent plane (the exact inverse of astropy's `SkyOffsetFrame`) and returns ICRS RA and Dec for `wcs.world_to_pixel_values`; `position_angle_galactic_to_icrs(pa, ra, dec) = pa + galactic_north_position_angle_in_icrs(ra, dec)` converts a Galactic position angle for any overlay that needs one in ICRS. Verified against astropy: every outline point has q = 1 to 5×10⁻⁶ under the production recipe at six centres including l ≈ 0 and b = −30°, the rotation angle agrees with an astropy position-angle measurement to 10⁻³°, and the frozen drawing violates q by more than 0.5 in every case tested.

**Offset chi-square**, `crossmatch_surveys_g3_v1.py` lines 372–380 and 391–400:

```
cosdec = cos(dec of that catalogue's row)                       # line 372
sx = east_sigma · cosdec;  sy = north_sigma                      # lines 373-374
cxy = rho·|rho|·cosdec  (sigradec_signed_square)  or  rho·sx·sy  # lines 379-380
dra = Δra · cos((dec_r + dec_l)/2) · 3600;  ddec = Δdec · 3600   # lines 391-392
chi2 = (covy·dra² + covx·ddec² − 2·covxy·dra·ddec)/det           # lines 398-399
```

`dra` is already the tangent-plane (on-sky) east offset. The east sigma (`dra` for GLIMPSE, `sigra` for AllWISE, arcsec) is also an on-sky quantity according to the audit, so multiplying it by cos(dec) again shrinks the east variance by cos²(dec) and inflates chi-square for any offset with an east component by up to 1/cos²(dec). For the parent-clump declinations (−20.7° to +24.3°) that factor is at most 1.20; it is larger elsewhere. The correction removes the factor: `combined_offset_chi2_2d(east, north, (sigE_l, sigE_r), (sigN_l, sigN_r), rho_pair, rules)`. **Needs confirming from the catalogue documentation:** whether each `dra`/`sigra` column is on-sky arcsec (assumed here, as in the audit) or coordinate-RA arcsec. `covariance_terms(..., sigma_east_in_ra_coordinate_units=True, dec_deg=...)` applies cos(dec) exactly once for the second case, and `frozen_october_offset_chi2_2d` reproduces the old behaviour for regression. These chi-square columns are diagnostics: the gates in `build_four_way_detection_ledgers.py` use positions, mutual-nearest and blend flags, not `offset_chi2_2d`, so no frozen accounting changes.

## Files

- `scripts/p2_p1_diagnostics.py` (P2, P1), `scripts/p3_split_effect.py` (presence rows added by the draft v3.2 labels in train and validation), `scripts/p4_uw_edge_diagnostics.py` (P4), `scripts/p5_geometry.py` (P5 library), `scripts/build_provenance.py`.
- `tests/test_diagnostics.py` (21 tests: synthetic cases for every function, plus read-only recomputation of the audit figures from the frozen inputs), `tests/test_p5_geometry.py` (23 tests against astropy 5.3.4, analytic cases and numerical Mahalanobis distances). 44 tests, no skips, log in `outputs/tests.log`.
- `outputs/`: the JSON and CSV results above, `p3_v3_2_presence_rows_train_validation.csv`, `p2_p1_provenance.json`, `p3_split_effect_provenance.json`, `p4_provenance.json`, `provenance.json` (SHA-256 of every script, test, README and output of this run), `tests.log`.
- `DECISIONS_FOR_USER.md`: the exact numbers and the yes/no decisions.

## Reproduce

```sh
export PYTHONDONTWRITEBYTECODE=1
P=/Users/vold/opt/anaconda3/bin/python3; R=Runs/2026-11-28_upstream_label_diagnostics_v1
nice -n 10 $P $R/scripts/p2_p1_diagnostics.py
nice -n 10 $P $R/scripts/p4_uw_edge_diagnostics.py
nice -n 10 $P $R/scripts/p3_split_effect.py      # needs Runs/2026-11-28_presence_label_v3_2/outputs
nice -n 10 $P -m pytest -p no:cacheprovider -v -rA --no-header $R/tests > $R/outputs/tests.log 2>&1
nice -n 10 $P $R/scripts/build_provenance.py
```

## Limits

Counts are descriptive. The P2 and P4 hypotheticals apply the existing entity and counting logic by hand to the affected clumps, they do not rerun the upstream pipeline, so a real rerun could differ in details (for example the combined entity label of a changed group). The P5 chi-square correction rests on the on-sky assumption above. No claim of scientific validity of any label rule is made.
