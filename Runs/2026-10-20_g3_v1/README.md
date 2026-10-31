# Separate G3 pipeline run

Read `DECISION.md` for the evidence, contrary wording, adopted transformation and scope. Completion and numerical results are recorded in `RESULTS.md` and `final_validation.json` once the run finishes.

## Products

- `ellipse_full/*_ellipse_filtered.parquet`: G3-retained source–clump pairings, original catalog fields, `ellipse_q`, separation and membership.
- `ellipse_full/combined_association_index.parquet`: all original retrieval pairings, including excluded or invalid rows.
- `membership_comparison.csv` / `.json`: full historical E0 versus G3 accounting.
- `changed_memberships.parquet`: each added/removed pairing, exact survey/source/clump IDs and both q values.
- `crossmatch/`: regenerated provisional survey matches, ambiguous/blended candidates, unmatched detections, unique-survey detections, source–clump associations and shifted-control diagnostics.
- `matching_config_g3.yaml`: local restored data paths and unchanged provisional infrared thresholds.
- `original_sha256.json`: historical-file preservation snapshot.

The parent table is not duplicated or changed; all products cite the existing accepted parent table. These results do not establish physical clump membership or classify sources as YSOs.

## Walkthrough

The separate pages are in `Reviews/2026-10-20_g3_manual_clump_review`. Open C01 first; calculation and cross-survey checks remain reveal-gated. Source inspectors show original raw records and actual saved G3 records. Historical E0 records remain visible for comparison.

From Warp or Terminal, in the **Astro x AI** project folder:

```sh
/Users/vold/opt/anaconda3/bin/python Runs/2026-10-20_g3_v1/scripts/serve_walkthrough.py start
```

Open **http://127.0.0.1:8770/index.html**. This dedicated port does not replace the old walkthrough on 8769.

```sh
/Users/vold/opt/anaconda3/bin/python Runs/2026-10-20_g3_v1/scripts/serve_walkthrough.py status
/Users/vold/opt/anaconda3/bin/python Runs/2026-10-20_g3_v1/scripts/serve_walkthrough.py stop
```

Starting from your own terminal detaches the server, so closing that terminal does not stop it. Logout/reboot or OS process termination can still stop it. The helper binds only to localhost and checks its server identity and PID before stopping.

## Reproduction

Use the saved scripts and configuration; `setup_run.py` is a one-time provenance record and refuses to overwrite its initial snapshot. The filter refuses to overwrite existing Parquet outputs. A future scientific rerun should use a new version directory, preserving this one.

Run sequence used here: G3 synthetic checks → pilot filter → full filter → every-pairing E0/G3 comparison → run-specific configuration → full cross-survey diagnostics → attach actual outputs to the exercise → render pages → final validation.
