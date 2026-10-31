"""Compare every retrieval pairing with historical E0, and prepare unchanged IR rules."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1]
PARENT = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table"
old = PARENT / "ellipse_footprint_filter/outputs/full"
new = RUN / "ellipse_full"
report = json.loads((new / "ellipse_filter_validation_report.json").read_text())
assert report["counts_reconcile"] and report["synthetic_geometry_validation"]["pass"]
counts = {}
writer = None
total = 0
cols = ["survey", "source_id", "clump_id", "ellipse_q", "inside_ellipse", "validation_status"]
oldpf = pq.ParquetFile(old / "combined_association_index.parquet")
newpf = pq.ParquetFile(new / "combined_association_index.parquet")
assert oldpf.metadata.num_rows == newpf.metadata.num_rows
for ob, nb in zip(oldpf.iter_batches(batch_size=100000, columns=cols),
                  newpf.iter_batches(batch_size=100000, columns=cols)):
    o, n = ob.to_pandas(), nb.to_pandas()
    assert o[cols[:3]].equals(n[cols[:3]]), "Pairing order/identity changed"
    oi, ni = o.inside_ellipse.fillna(False).to_numpy(bool), n.inside_ellipse.fillna(False).to_numpy(bool)
    delta = oi != ni
    for survey in n.survey.unique():
        mask = n.survey.to_numpy() == survey
        c = counts.setdefault(survey, Counter())
        c.update(input_pairings=int(mask.sum()), old_E0_retained=int((mask & oi).sum()),
                 new_G3_retained=int((mask & ni).sum()),
                 added=int((mask & ~oi & ni).sum()), removed=int((mask & oi & ~ni).sum()),
                 unchanged_inside=int((mask & oi & ni).sum()))
    if delta.any():
        changed = n.loc[delta, cols[:3]].copy()
        changed["retrieval_pairing_record_1based"] = total + np.flatnonzero(delta) + 1
        changed["q_E0"] = o.ellipse_q.to_numpy()[delta]
        changed["q_G3"] = n.ellipse_q.to_numpy()[delta]
        changed["retained_E0"] = oi[delta]
        changed["retained_G3"] = ni[delta]
        table = pa.Table.from_pandas(changed, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(RUN / "changed_memberships.parquet", table.schema, compression="zstd")
        writer.write_table(table)
    total += len(n)
if writer:
    writer.close()
assert total == newpf.metadata.num_rows
cfg = yaml.safe_load((ROOT / "matching_config.yaml").read_text())
cfg["data_root"] = str(ROOT / "Maps & Catalog")
cfg["output_dir"] = str(RUN / "crossmatch")
cfg["geometry_convention"] = "G3"
for name, spec in cfg["surveys"].items():
    f = new / f"{spec['slug']}_ellipse_filtered.parquet"
    spec["filtered_path"] = str(f)
    ids = pd.read_parquet(f, columns=[spec["id"]])[spec["id"]]
    spec["expected_unique"] = int(ids.nunique())
    counts[name]["new_unique_sources"] = int(ids.nunique())
for policy in cfg["proposed_pair_policy"].values():
    policy["evidence_note"] = "Historical provisional radius held fixed to isolate G3. Reassess using this run's diagnostics; no new radius optimization performed."
(RUN / "matching_config_g3.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
(RUN / "membership_comparison.json").write_text(json.dumps(
    {"all_pairings_identity_checked": total, "surveys": counts}, indent=2))
pd.DataFrame([{"survey": k, **v} for k, v in counts.items()]).to_csv(RUN / "membership_comparison.csv", index=False)
print(json.dumps(counts, indent=2), flush=True)
