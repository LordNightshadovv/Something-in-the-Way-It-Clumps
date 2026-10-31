"""Add reveal-gated cross-survey output locators to the new exercise sources."""
from pathlib import Path
from collections import defaultdict
import json
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1]
OUT = ROOT / "Reviews/2026-10-20_g3_manual_clump_review"
slugs = {"GLIMPSE I":"glimpse", "AllWISE":"allwise", "UKIDSS GPS DR8":"ukidss"}
files = sorted((OUT / "cases").glob("*.json"))
cases = [json.loads(f.read_text()) for f in files]
lookup = defaultdict(list)
for case in cases:
    for source in case["sources"]:
        source["crossmatch"] = {"accepted": [], "ambiguous_examples": [], "ambiguous_rows": 0, "unmatched_status": None}
        lookup[(source["survey"], source["source_id"])].append(source["crossmatch"])
for filename, accepted in [("provisionally_accepted_associations.parquet", True),
                           ("ambiguous_and_blended_candidates.parquet", False)]:
    path = RUN / "crossmatch" / filename
    cols = ["pair", "left_source_id", "right_source_id", "separation_arcsec", "provisional_status", "possible_blend"]
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000, columns=cols):
        for i, row in enumerate(batch.to_pylist()):
            left, right = row["pair"].split("__")
            targets = lookup.get((slugs[left], row["left_source_id"]), []) + lookup.get((slugs[right], row["right_source_id"]), [])
            if not targets:
                continue
            rec = {"file": str(path), "row_1based": offset+i+1, **row}
            for target in targets:
                if accepted:
                    target["accepted"].append(rec)
                else:
                    target["ambiguous_rows"] += 1
                    if len(target["ambiguous_examples"]) < 5:
                        target["ambiguous_examples"].append(rec)
        offset += batch.num_rows
path = RUN / "crossmatch/unmatched_detections.parquet"
offset = 0
for batch in pq.ParquetFile(path).iter_batches(batch_size=100000):
    for i, row in enumerate(batch.to_pylist()):
        for target in lookup.get((slugs[row["survey"]], row["source_id"]), []):
            target["unmatched_status"] = {"file": str(path), "row_1based": offset+i+1, "status": row["status"]}
    offset += batch.num_rows
for f, case in zip(files, cases):
    f.write_text(json.dumps(case, indent=2))
p = OUT / "render.py"
s = p.read_text()
needle = "'.</p></details>';document.getElementById('inspector')"
replacement = """'.</p></details><details><summary>Reveal saved cross-survey matching records</summary><p>These are global detection-level results, separate from membership in this particular clump. Accepted remains provisional. At most five ambiguous examples are shown; the count includes all rows.</p><pre>'+esc(JSON.stringify(s.crossmatch,null,2))+'</pre></details>';document.getElementById('inspector')"""
if needle in s:
    p.write_text(s.replace(needle, replacement))
else:
    assert "Reveal saved cross-survey matching records" in s
print("Attached actual provisional crossmatch record locators to all 16 cases.")
