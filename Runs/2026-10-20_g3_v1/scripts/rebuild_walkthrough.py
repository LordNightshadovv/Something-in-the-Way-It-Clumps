"""Reuse checked image cutouts/raw locators; attach actual separately saved G3 records."""
from pathlib import Path
import json, shutil, hashlib
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import filter_catalogs_g3 as g3
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1]
OLD = ROOT / "Reviews/2026-10-18_manual_clump_review"
OUT = ROOT / "Reviews/2026-10-20_g3_manual_clump_review"
OUT.mkdir(exist_ok=True)
(OUT / "cases").mkdir(exist_ok=True)
(OUT / "maps").mkdir(exist_ok=True)
for f in (OLD / "maps").glob("*.fits"):
    target = OUT / "maps" / f.name
    if not target.exists():
        shutil.copy2(f, target)
for name in ["image_manifest.json", "selection.json", "locate_original.py"]:
    shutil.copy2(OLD / name, OUT / name)
manifest = json.loads((OUT / "image_manifest.json").read_text())
for entry in manifest:
    entry["cached_from"] = entry["path"]
    entry["path"] = str(OUT / "maps" / Path(entry["path"]).name)
(OUT / "image_manifest.json").write_text(json.dumps(manifest, indent=2))
for name, target in [("pa-evidence", ROOT / "Reviews/2026-10-11_pa_convention_resolution"), ("run-results", RUN)]:
    if not (OUT / name).exists():
        (OUT / name).symlink_to(target, target_is_directory=True)
cases = [json.loads(f.read_text()) for f in sorted((OLD / "cases").glob("*.json"))]
by_clump = {str(c["clump_id"]): c for c in cases}
lookup = {}
for c in cases:
    for s in c["sources"]:
        s["saved_G3"] = None
        lookup.setdefault((str(c["clump_id"]), s["survey"], s["source_id"]), []).append(s)
saved_count = defaultdict(int)
for slug, sid in [("glimpse", "designation"), ("allwise", "designation"), ("ukidss", "sourceID")]:
    f = RUN / "ellipse_full" / f"{slug}_ellipse_filtered.parquet"
    offset = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=100000, columns=[sid, "clump_id", "ellipse_q"]):
        for i, row in enumerate(batch.to_pylist()):
            cid = g3.normalized_id(row["clump_id"])
            if cid not in by_clump:
                continue
            key = (cid, slug, g3.normalized_id(row[sid]))
            assert key in lookup, ("Missing raw review record", key)
            for s in lookup[key]:
                assert abs(s["q_G3"] - row["ellipse_q"]) < 1e-8, key
                s["saved_G3"] = {"file": str(f), "row_1based": offset+i+1, "ellipse_q": row["ellipse_q"]}
            saved_count[(cid, slug)] += 1
        offset += batch.num_rows
checked = 0
geometry, invalid = g3.load_parent_geometry(g3.PARENT_TABLE)
for c in cases:
    for slug in ["glimpse", "allwise", "ukidss"]:
        ss = [s for s in c["sources"] if s["survey"] == slug]
        if not ss:
            assert saved_count[(str(c["clump_id"]), slug)] == 0
            continue
        frame = pd.DataFrame([{"sid": s["source_id"], "cid": str(c["clump_id"]), "ra": s["ra"], "dec": s["dec"]} for s in ss])
        spec = g3.SurveyInput(slug, Path("."), "sid", "cid", "ra", "dec", "parquet")
        q, sep, inside, status, cid = g3.ellipse_values(frame, spec, geometry, invalid)
        assert int(inside.sum()) == saved_count[(str(c["clump_id"]), slug)]
        for s, qval, keep in zip(ss, q, inside):
            assert abs(s["q_G3"] - qval) < 1e-8
            assert bool(s["saved_G3"]) == bool(keep)
            checked += 1
    (OUT / "cases" / f"{c['case']}.json").write_text(json.dumps(c, indent=2))

s = (OLD / "render.py").read_text()
s = s.replace("clump-review-v1-", "clump-review-g3-v1-")
s = s.replace("{case:C.case,clump_id:C.clump_id,notes:note.value}", "{run:'2026-10-20_g3_v1',case:C.case,clump_id:C.clump_id,notes:note.value}")
s = s.replace("C.case+'-my-review.json'", "C.case+'-g3-v1-my-review.json'")
s = s.replace("s.saved_E0?'yes':'no'];", "s.saved_E0?'yes':'no','reveal in inspector'];")
s = s.replace("A–H are columns", "A–I are columns")
s = s.replace("<th>H · saved E0 retained?</th>", "<th>H · historical E0 retained?</th><th>I · G3 result (reveal)</th>")
s = s.replace("Green solid = G3 exercise geometry. Orange dashed = saved pipeline E0 convention.",
              "Green solid = adopted G3 geometry used in the new saved run. Orange dashed = historical E0 geometry, preserved for comparison.")
s = s.replace("G3 inside (exercise)", "New saved G3 retained")
s = s.replace("G3=sum(v['survey']==s and v['q_G3']<=1 for v in C['sources'])",
              "G3=sum(v['survey']==s and bool(v['saved_G3']) for v in C['sources'])")
s = s.replace("Compare raw UKIDSS pairings with saved E0 retained rows.", "Compare raw UKIDSS pairings with both historical E0 and new saved G3 retained rows.")
s = s.replace("Saved E0 q = '+(s.saved_E0?s.saved_E0.ellipse_q:'not retained')+",
              "Saved E0 q = '+(s.saved_E0?s.saved_E0.ellipse_q:'not retained')+'; saved G3 q = '+(s.saved_G3?s.saved_G3.ellipse_q:'not retained')+")
needle = "'</p><details><summary>Original raw fields: inspect a value"
replacement = """'</p><details class="answers"><summary>Reveal saved G3 record and retention</summary><p>'+ (s.saved_G3?'New saved G3 output: <span class="mono">'+esc(s.saved_G3.file)+'</span>, record '+s.saved_G3.row_1based+', column ellipse_q.':'Not retained in the new G3 output for this clump; inspect the raw coordinates and calculate q before revealing the answer.')+'</p></details><details><summary>Original raw fields: inspect a value"""
assert needle in s
s = s.replace(needle, replacement)
s = s.replace("The solid green G3 ellipses are a review calculation using the convention supported by the earlier Molinari map check. Orange dashed E0 ellipses reproduce the existing filtering convention. No production catalog, association, matching threshold or configuration was changed for this exercise.",
              "The solid green G3 ellipses now correspond to the separately saved 20 October G3 run. Orange dashed E0 ellipses show the preserved historical convention. Every source inspector links actual retained G3 records and historical E0 records where present. The parent identities and infrared match radii were held fixed.")
s = s.replace("Builders: prepare.py extracts and checks originals; fetch_images.py retrieves cutouts; render.py creates figures and pages. Re-running reads the source catalogs and writes only this review folder.",
              "This version reuses the checked raw-row extracts and 32 cached observed cutouts from the 18 October exercise. Runs/2026-10-20_g3_v1/scripts/rebuild_walkthrough.py attaches actual saved G3 output records and checks every displayed source; render.py creates these pages.")
s = s.replace("<h1>Manual clump-association review</h1>", "<h1>Manual clump-association review · G3 run</h1>")
s = s.replace("../2026-10-11_pa_convention_resolution/PA_convention_report.md", "pa-evidence/PA_convention_report.md")
s = s.replace("<h2>Sources and reproducibility</h2>", '<h2>Sources and reproducibility</h2><p><a href="run-results/DECISION.md">G3 adoption evidence and contrary wording</a> · <a href="run-results/RESULTS.md">New pipeline results</a></p>')
(OUT / "render.py").write_text(s)
start = (OLD / "START_HERE.md").read_text().replace(
    "This is an exercise, not a new production run. The existing E0 output and the G3 review calculation are deliberately shown separately.",
    "This exercise now references the separately saved 20 October G3 run. Historical E0 results remain available for comparison. Column I and the source inspector identify actual retained G3 records.")
(OUT / "START_HERE.md").write_text(start)
(OUT / "validation.json").write_text(json.dumps({"status": "passed", "displayed_raw_sources_checked_against_G3": checked,
    "cases": len(cases), "cached_FITS_images": len(list((OUT / "maps").glob("*.fits"))),
    "saved_G3_counts_reconciled_for_every_case_and_survey": True,
    "previous_raw_locator_validation": str(OLD / "validation.json")}, indent=2))
print(f"Prepared {len(cases)} cases; verified {checked} displayed sources.", flush=True)
