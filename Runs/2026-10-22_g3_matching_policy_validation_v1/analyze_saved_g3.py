#!/usr/bin/env python3
"""Audit saved G3 matching outputs and enumerate controlled grouping diagnostics."""
from __future__ import annotations
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Runs/2026-10-20_g3_v1/crossmatch"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def key(s,id): return (str(s),str(id))
def components(edges):
    adj=defaultdict(set)
    for a,b in edges:
        adj[a].add(b); adj[b].add(a)
    seen=set()
    for n in adj:
        if n in seen: continue
        comp=set(); stack=[n]
        while stack:
            x=stack.pop()
            if x in comp: continue
            comp.add(x); seen.add(x); stack.extend(adj[x]-comp)
        yield comp

accepted=pd.read_parquet(BASE/"provisionally_accepted_associations.parquet")
accepted_uw={(str(r.left_source_id),str(r.right_source_id)) for r in accepted[accepted.pair=="UKIDSS GPS DR8__AllWISE"].itertuples()}
held=pd.read_parquet(BASE/"unresolved_three_survey_groups.parquet")
unmatched=pd.read_parquet(BASE/"unmatched_detections.parquet")
groups=pd.read_parquet(BASE/"provisional_multiwavelength_sources.parquet")
coverage=pd.read_parquet(BASE/"coverage_limited_cases.parquet")
pairuw=pd.read_parquet(BASE/"pairwise_match_candidates/ukidss__allwise.parquet")
pairuw["left_source_id"]=pairuw.left_source_id.astype(str); pairuw["right_source_id"]=pairuw.right_source_id.astype(str)
pairuw_by_ids={(r.left_source_id,r.right_source_id):r for r in pairuw.itertuples()}
uw_acceptance_edges=pairuw[pairuw.separation_arcsec<=1.2]
uw_left_degree=uw_acceptance_edges.groupby("left_source_id").right_source_id.nunique().to_dict()
uw_right_degree=uw_acceptance_edges.groupby("right_source_id").left_source_id.nunique().to_dict()

# Cause ledger: enumerate independent failed gates for each held G-U-W component.
causes=[]
for rec in held.to_dict("records"):
    m={x["survey"]:str(x["source_id"]) for x in json.loads(rec["members_json"])}
    u,w=m["UKIDSS GPS DR8"],m["AllWISE"]
    if (u,w) in accepted_uw:
        causes.append({"provisional_group_id":rec["provisional_group_id"],"ukidss_id":u,"allwise_id":w,"uw_separation_arcsec":float("nan"),"reasons":"accepted_UW_edge;held_for_other_pairwise_support"})
        continue
    e=pairuw_by_ids.get((u,w))
    reasons=[]
    if e is None:
        reasons.append("no_UW_candidate_within_5arcsec")
        sep=float("nan")
    else:
        # Candidate table stores all edges through 5 arcsec; one row per ID pair.
        sep=float(e.separation_arcsec)
        if sep>1.2: reasons.append("separation_over_1p2arcsec")
        else:
            if not bool(e.mutual_nearest): reasons.append("non_reciprocal_nearest")
            if uw_left_degree.get(u,0)!=1 or uw_right_degree.get(w,0)!=1: reasons.append("multiple_candidates_within_1p2arcsec")
            if bool(e.possible_blend): reasons.append("wise_blend_veto")
            if bool(e.left_candidate_only_outside_ellipse) or bool(e.right_candidate_only_outside_ellipse): reasons.append("outside_ellipse_competitor")
            if not reasons: reasons.append("other_acceptance_condition")
    causes.append({"provisional_group_id":rec["provisional_group_id"],"ukidss_id":u,"allwise_id":w,"uw_separation_arcsec":sep,"reasons":";".join(reasons)})
cause_df=pd.DataFrame(causes); cause_df.to_csv(OUT/"held_group_uw_failure_reasons.csv",index=False)

# One terminal status per unique selected detection for the unchanged baseline.
ledger={}
def add_status(survey,source_id,status,group_id=None):
    k=(str(survey),str(source_id))
    rec={"survey":k[0],"source_id":k[1],"terminal_status":status,"group_id":group_id}
    if k in ledger: raise RuntimeError(f"Detection assigned more than once: {k}")
    ledger[k]=rec
for rec in groups.to_dict("records"):
    status="accepted_multi" if int(rec["survey_count"])==3 else "accepted_pair"
    for m in json.loads(rec["members_json"]): add_status(m["survey"],m["source_id"],status,rec["provisional_group_id"])
for rec in held.to_dict("records"):
    for m in json.loads(rec["members_json"]): add_status(m["survey"],m["source_id"],"held_unresolved",rec["provisional_group_id"])
for rec in unmatched.to_dict("records"):
    add_status(rec["survey"],rec["source_id"],"unmatched_under_policy")
for rec in coverage.to_dict("records"):
    add_status(rec["survey"],rec["source_id"],"unassessed")
ledger_df=pd.DataFrame(ledger.values()).sort_values(["survey","source_id"])
ledger_df.to_parquet(OUT/"baseline_detection_accounting.parquet",index=False)

# Intrinsic repeated-ID field comparison on G3 filtered source-clump tables.
intrinsic_conflicts=[]; input_counts={}
for slug,idcol in [("glimpse","designation"),("allwise","designation"),("ukidss","sourceID")]:
    f=pd.read_parquet(ROOT/f"Runs/2026-10-20_g3_v1/ellipse_full/{slug}_ellipse_filtered.parquet")
    exclude={"clump_id","clump_id_01","cntr_01","dist_x","pang_x","ra_01","dec_01","batch_id","upload_ID","upload_RA","upload_Dec","distance","separation_arcsec","ellipse_q","inside_ellipse"}
    cols=[c for c in f.columns if c not in exclude and c!=idcol]
    dup=f[f.duplicated(idcol,keep=False)]
    bad=[]
    for sid,g in dup.groupby(idcol,sort=False,dropna=False):
        for c in cols:
            if g[c].nunique(dropna=False)>1:
                bad.append({"survey":slug,"source_id":str(sid),"column":c,"distinct_values":g[c].astype(str).drop_duplicates().tolist()[:5],"rows":len(g)})
    intrinsic_conflicts.extend(bad)
    input_counts[slug]={"association_rows":len(f),"unique_ids":int(f[idcol].nunique()),"repeated_ids":int(dup[idcol].nunique()),"intrinsic_conflict_fields":len(bad)}
pd.DataFrame(intrinsic_conflicts).to_json(OUT/"repeated_id_intrinsic_conflicts.json",orient="records",indent=2)

# Build the unchanged strict edge graph and G-centred hub graph from the saved edge set.
def norm_pair(row):
    return (row.pair, str(row.left_source_id), str(row.right_source_id))
edge_set=set(norm_pair(r) for r in accepted.itertuples())
edge_lookup={(p,l,r) for p,l,r in edge_set}
all_edges=[]
for r in accepted.itertuples():
    a,b=r.pair.split("__")
    all_edges.append((key(a,r.left_source_id),key(b,r.right_source_id)))
comps=list(components(all_edges))
strict_groups=[]; strict_held=[]
for c in comps:
    surveys=Counter(x[0] for x in c)
    # Direct pair support check, using normalized accepted edge IDs.
    by={s:next((sid for ss,sid in c if ss==s),None) for s in surveys}
    pairs=[("GLIMPSE I","UKIDSS GPS DR8"),("GLIMPSE I","AllWISE"),("UKIDSS GPS DR8","AllWISE")]
    complete=(len(surveys)==3 and all((f"{x}__{y}",by[x],by[y]) in edge_lookup or (f"{y}__{x}",by[y],by[x]) in edge_lookup for x,y in pairs))
    (strict_groups if complete or len(surveys)<3 else strict_held).append(c)

hub_edges=[]
for r in accepted.itertuples():
    a,b=r.pair.split("__")
    if a=="GLIMPSE I" or b=="GLIMPSE I": hub_edges.append((key(a,r.left_source_id),key(b,r.right_source_id)))
hub_comps=list(components(hub_edges)); hubs=[c for c in hub_comps if {x[0] for x in c}=={"GLIMPSE I","UKIDSS GPS DR8","AllWISE"}]

summary={"saved_baseline":{"accepted_three_survey_groups":int(((groups.survey_count==3)).sum()),"held_three_survey_groups":len(held),"held_groups_lacking_accepted_UW_edge":int(len(cause_df)-int(cause_df.reasons.str.startswith("accepted_UW_edge").sum())),"accepted_pair_edges":len(accepted),"unmatched_rows":len(unmatched)},"held_group_failure_reasons":cause_df.reasons.str.get_dummies(sep=";").sum().to_dict(),"detection_accounting":{"unique_detection_rows":len(ledger_df),"terminal_status_counts":ledger_df.terminal_status.value_counts().to_dict()},"input_integrity":input_counts,"strict_graph_components":len(comps),"strict_complete_triplets_recomputed":sum(len(c)==3 and len({x[0] for x in c})==3 and all(any(x[0]==s for x in c) for s in ["GLIMPSE I","UKIDSS GPS DR8","AllWISE"]) for c in strict_groups),"hub_triplets_from_same_accepted_G_links":len(hubs),"proxy_cells":"UNASSESSED: no GLIMPSE Archive neighbour retrieval was possible in this execution environment; no catalogue-only proxy substituted."}
(OUT/"baseline_and_comparison_summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n")
pd.DataFrame([
 {"cell":"A","triplets_counted":int((groups.survey_count==3).sum()),"status":"baseline reproduced from saved G3 edges and group products","limitation":"not a fresh candidate/control rerun"},
 {"cell":"B","triplets_counted":"NA","status":"not executed; proxy unassessed","limitation":"Archive neighbours and proxy inputs unavailable"},
 {"cell":"C","triplets_counted":len(hubs),"status":"hub triplets reconstructed from accepted G-U and G-W edges","limitation":"saved-edge diagnostic only; shifted controls not rerun"},
 {"cell":"D","triplets_counted":"NA","status":"not executed; proxy unassessed","limitation":"Archive neighbours and proxy inputs unavailable"}
]).to_csv(OUT/"four_way_comparison_status.csv",index=False)
(OUT/"baseline_and_comparison_summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n")
hash_paths=[ROOT/"Policies/positional_crossmatch_policies_v2.md",Path(__file__),Path(__file__).with_name("run_config.json"),ROOT/"Runs/2026-10-20_g3_v1/matching_config_g3.yaml",ROOT/"Runs/2026-10-20_g3_v1/ellipse_full/glimpse_ellipse_filtered.parquet",ROOT/"Runs/2026-10-20_g3_v1/ellipse_full/allwise_ellipse_filtered.parquet",ROOT/"Runs/2026-10-20_g3_v1/ellipse_full/ukidss_ellipse_filtered.parquet",BASE/"provisionally_accepted_associations.parquet",BASE/"unresolved_three_survey_groups.parquet",BASE/"pairwise_match_candidates/ukidss__allwise.parquet"]
(OUT/"input_hashes.json").write_text(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in hash_paths},indent=2)+"\n")
print(json.dumps(summary,indent=2,default=str))
