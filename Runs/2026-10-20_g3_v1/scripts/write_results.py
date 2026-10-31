from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
import yaml

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
OLD = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/crossmatch_outputs"
validation = json.loads((RUN / "final_validation.json").read_text())
assert validation["status"] == "passed"
comparison = pd.read_csv(RUN / "membership_comparison.csv")
cfg = yaml.safe_load((RUN / "matching_config_g3.yaml").read_text())
diag = pd.read_csv(RUN / "crossmatch/threshold_diagnostics.csv")
lines = ["# Completed G3 run — 20 October 2026", "",
         "G3 filtering and the full downstream provisional cross-survey match were rerun successfully. Original E0 outputs, original scripts/configuration and the accepted parent table remain unchanged, verified by SHA-256.", "",
         "## Geometry and sample", "",
         "Same 17,596 accepted parent clumps and 23,039,524 original retrieval pairings. G3 uses Galactic west toward north for stored axis A, preserving A/B order. All parent geometries are finite; no input pairing was assigned an invalid/unmatched-geometry status. See [decision and evidence](DECISION.md).", "",
         "## Ellipse membership", "",
         comparison.rename(columns={"old_E0_retained":"E0 retained", "new_G3_retained":"G3 retained",
                                    "new_unique_sources":"G3 unique IDs"}).to_markdown(index=False), "",
         f"Total retained G3 pairings: {comparison.new_G3_retained.sum():,}. Added {comparison.added.sum():,}; removed {comparison.removed.sum():,}; {comparison.added.sum()+comparison.removed.sum():,} pairings change membership. The small net difference conceals many exchanged boundary memberships.",
         "Every original pairing was compared by survey, exact source ID and clump ID. `changed_memberships.parquet` gives both q values and the 1-based record in the combined retrieval index. Pairing counts are not unique-star counts.", "",
         "## Downstream output comparison", "",
         "| Product | Historical E0 rows | G3 rows |", "|---|---:|---:|"]
for stem in ["provisionally_accepted_associations", "ambiguous_and_blended_candidates",
             "provisional_multiwavelength_sources", "unresolved_three_survey_groups",
             "unmatched_detections", "coverage_limited_cases"]:
    before = pq.ParquetFile(OLD / (stem+".parquet")).metadata.num_rows
    after = pq.ParquetFile(RUN / "crossmatch" / (stem+".parquet")).metadata.num_rows
    lines.append(f"| {stem} | {before:,} | {after:,} |")
lines += ["", "Pair radii and matching logic were held fixed. Candidate-only pools, ambiguity/blend competition and all six shifted controls were recomputed. These outputs remain provisional positional associations, not independently verified identities or physical membership. Multiwavelength group IDs are run-local; compare runs by their survey/source-ID members, not by the MW group number.", "",
          "| Pair | Fixed radius (arcsec) | Strict primary edges | Shifted-control mean | Across-run SD |",
          "|---|---:|---:|---:|---:|"]
for pair, rule in cfg["proposed_pair_policy"].items():
    row = diag[(diag.pair == pair) & (diag.radius_arcsec == rule["radius_arcsec"])].iloc[0]
    lines.append(f"| {pair} | {rule['radius_arcsec']:g} | {int(row.strict_primary_primary_reciprocal):,} | {row.estimated_false_association_fraction_mean:.3%} | {row.estimated_false_association_fraction_sd_across_runs:.3%} |")
lines += ["", "Shifted-control fractions describe populations under the control assumptions. They are not per-source probabilities. The four 30-arcsec shifts are symmetric; the two 45-arcsec shifts are east/north only, so the full six-shift set is not fully direction-balanced. Full threshold sweeps and caveats are in [crossmatch report](crossmatch/crossmatch_report.md).", "",
          "## Verification and manual exercise", "",
          f"- 180 independent synthetic geometry cases, a 25,000-row-per-survey pilot, and full filter accounting/readbacks passed.",
          "- Seven existing matching-function tests passed against the versioned matcher. Fifteen exact DataFrame comparisons against historical functions passed for a rank-based second-nearest extraction optimization; 17 other functions remain unchanged. Completed G3 candidate pools were checkpointed and reused after this performance change; pairwise/control diagnostics were recomputed.",
          f"- {len(validation['parquet_readbacks'])} downstream Parquet files read back; unique IDs and accepted pair reciprocity, blend flags, radii and one-to-one constraints checked.",
          f"- {validation['independent_separations_checked']} accepted separations independently recomputed; maximum discrepancy {validation['max_separation_error_arcsec']:.3g} arcsec.",
          f"- {validation['historical_files_sha256_unchanged']} historical files passed unchanged SHA-256 checks.",
          "- Regenerated 16 manual cases with 32 observed cached images. All 21,877 displayed source coordinates/memberships reconcile with saved G3 output; each retained record has an actual file/row locator.",
          "- Original-row spot checks passed for 64 IPAC rows and 25 UKIDSS records; 48 historical counts and 13 parent candidate-distance pairs also passed.",
          "- Calculation answers and new G3 retention/cross-survey results remain reveal-gated. Start with C01, then C07, C09, C11 and C14–C15. Your manual judgments remain to be recorded.",
          "- Web verification uses static link/structure checks, JavaScript interaction checks and localhost HTTP readback. No rendered browser QA is claimed.", "",
          "The new walkthrough is `Reviews/2026-10-20_g3_manual_clump_review/index.html`; see [server instructions](README.md). The historical walkthrough is preserved. Future G3 work should use this run's configuration and products; historical root entrypoints were not silently switched.", ""]
(RUN / "RESULTS.md").write_text("\n".join(lines))
print("Wrote", RUN / "RESULTS.md")
