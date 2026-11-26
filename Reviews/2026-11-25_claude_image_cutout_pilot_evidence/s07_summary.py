"""Step 7: duplicate-array check and assembly of RESULTS_SUMMARY.json from the individual result files."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

E = X.EVID
man = pd.read_csv(X.PILOT_OUT + "/pilot_manifest.csv")
hashes = {}
for cid in man.clump_id:
    with fits.open("%s/cutouts/clump_%05d.fits" % (X.PILOT_OUT, int(cid))) as f:
        for b in X.BANDS:
            h = hashlib.sha256(np.ascontiguousarray(np.array(f["B%d" % b].data)).tobytes()).hexdigest()
            hashes.setdefault((b, h), []).append(int(cid))
dups = {str(k): v for k, v in hashes.items() if len(v) > 1}
R = json.load(open(E + "/results_abcd.json"))
F = json.load(open(E + "/checkF_coverage.json"))
G = json.load(open(E + "/checkG_bright_loss.json"))
S = json.load(open(E + "/checkE_selection.json"))
out = dict(
    authorship=dict(
        author="Claude Code, Anthropic CLI (subagent)", model="claude-sonnet-5-5 (Sonnet 5.5)", reasoning_effort="unknown",
        date="2026-11-25", source_session="unknown (subagent spawned from chat 06e09333-8e5a-477a-97e5-57579d667411 per the parent's task text; not independently verified)",
        role="independent verifier of the image-cutout pilot",
        independence="Did not open, import or run the pilot's scripts/ or tests/ or Runs/2026-11-15_spatial_datasets_v1/scripts/. "
                     "Worked from the policy, raw maps, parent table, train/validation labels and pilot output files. Same project and same "
                     "delegating session as the pilot supervisor; not independent of the user's intent."),
    duplicate_array_check=dict(n_arrays=len(hashes) and sum(len(v) for v in hashes.values()), duplicates=dups),
    A=dict(n_images=R["A"]["n_images"], n_px_compared=R["A"]["n_px_compared_total"], per_band=R["A"]["per_band"],
           frame_sensitivity=R["A"]["sensitivity_to_galactic_frame_realisation"]),
    B={k: v for k, v in R["B"].items()}, C=R["C"], D={k: v for k, v in R["D"].items() if k != "rows_with_other_map_agreeing_somewhere"},
    E=S, F=dict(subset300=F["subset300"], flagged=F["flagged_single_incomplete"], all=F["all_17596"],
                headline_diffs=F["headline_diffs_vs_coverage_summary_json"], totals_match=F["cascade_totals_match"]),
    G_headlines=dict(
        n_incomplete_250=G["n_incomplete_250_all_parents"], classification=G["classification_counts"],
        top_tail_f250=G["top_tail_loss"]["f250"], top_tail_f350=G["top_tail_loss"]["f350"], labels=G["labels"]))
json.dump(out, open(E + "/RESULTS_SUMMARY.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("duplicates:", dups)
