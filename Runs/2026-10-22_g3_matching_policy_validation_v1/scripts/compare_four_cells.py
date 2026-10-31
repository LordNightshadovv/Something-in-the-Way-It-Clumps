#!/usr/bin/env python3
"""Execute the four fixed-radius selection/grouping cells on complete G3 candidates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]; RUN=Path(__file__).resolve().parents[1]
X=RUN/"crossmatch"; AR=RUN/"archive"; OUT=RUN/"four_way"; OUT.mkdir(exist_ok=True)
PAIR_FILES={"GU":"glimpse__ukidss.parquet","GW":"glimpse__allwise.parquet","UW":"ukidss__allwise.parquet"}
RADIUS={"GU":1.0,"GW":2.0,"UW":1.2}
NAME={"GU":"GLIMPSE I__UKIDSS GPS DR8","GW":"GLIMPSE I__AllWISE","UW":"UKIDSS GPS DR8__AllWISE"}
proxies=pd.read_parquet(AR/"proxy_assessments.parquet")
proxy=proxies.set_index(["glimpse_id","wise_id"],drop=False)

def accepted_positions(code):
    d=pd.read_parquet(X/"pairwise_match_candidates"/PAIR_FILES[code])
    d=d[d.separation_arcsec<=RADIUS[code]].copy()
    left=d.left_source_id.astype(str); right=d.right_source_id.astype(str)
    ld=left.value_counts().to_dict(); rd=right.value_counts().to_dict()
    pos=d.mutual_nearest.fillna(False)&left.map(ld).eq(1)&right.map(rd).eq(1)&~d.left_candidate_only_outside_ellipse.fillna(False)&~d.right_candidate_only_outside_ellipse.fillna(False)
    d["position_gate_pass"]=pos
    d["baseline_gate_pass"]=pos & ~d.possible_blend.fillna(False)
    return d

edges={c:accepted_positions(c) for c in PAIR_FILES}
gup=edges["GU"].query("position_gate_pass").copy()
gwb=edges["GW"].query("position_gate_pass").copy()
uwp=edges["UW"].query("position_gate_pass").copy()
gw=edges["GW"]

# Join Archive diagnostics to all primary G-W candidates; this is a nominated-pair proxy.
gw["glimpse_id"]=gw.left_source_id.astype(str); gw["wise_id"]=gw.right_source_id.astype(str)
gw=gw.merge(proxies,on=["glimpse_id","wise_id"],how="left",suffixes=("","_proxy"),validate="one_to_one")
assessed=gw.proxy_assessment_status.eq("assessed_both_bands")
clean80=assessed & gw.share36.ge(.8) & gw.share45.ge(.8)
clean50=assessed & gw.share36.ge(.5) & gw.share45.ge(.5)
clean70=assessed & gw.share36.ge(.7) & gw.share45.ge(.7)
clean90=assessed & gw.share36.ge(.9) & gw.share45.ge(.9)
proxy_mask={"80":clean80,"50":clean50,"70":clean70,"90":clean90}

def triples(gw_frame, threshold=None):
    """Same-anchor GU/GW pairs; optionally require an exact positional U-W edge."""
    use=gw_frame
    if threshold is not None: use=use[proxy_mask[threshold].reindex(use.index,fill_value=False)]
    merged=gup[["left_source_id","right_source_id","separation_arcsec"]].merge(
        use[["left_source_id","right_source_id","separation_arcsec"]+(["share36","share45","share_error_independent36","share_error_independent45","proxy_assessment_status","proxy_bin_80_50"] if threshold is not None else [])],
        on="left_source_id",suffixes=("_gu","_gw"),validate="one_to_one")
    merged=merged.rename(columns={"left_source_id":"glimpse_id","right_source_id_gu":"ukidss_id","right_source_id_gw":"wise_id","separation_arcsec_gu":"g_u_sep_arcsec","separation_arcsec_gw":"g_w_sep_arcsec"})
    if threshold is not None:
        uwset=set(zip(uwp.left_source_id.astype(str),uwp.right_source_id.astype(str)))
        merged["uw_gate_pass"]=[(str(u),str(w)) in uwset for u,w in zip(merged.ukidss_id,merged.wise_id)]
    return merged

tri_C=triples(gw[gw.baseline_gate_pass])
tri_D=triples(gw[gw.position_gate_pass],"80")
tri_sens={t:triples(gw[gw.position_gate_pass],t) for t in ("50","70","80","90")}
tri_B={t:tri[tri.uw_gate_pass].copy() for t,tri in tri_sens.items()}

# Rebuild A from all three independent pair gates and compare to the saved run.
g_pairs=set(zip(gup.left_source_id.astype(str),gup.right_source_id.astype(str)))
gw_A=gw[gw.baseline_gate_pass]
gw_pairs=set(zip(gw_A.left_source_id.astype(str),gw_A.right_source_id.astype(str)))
uw_A=uwp[uwp.baseline_gate_pass]
uw_pairs=set(zip(uw_A.left_source_id.astype(str),uw_A.right_source_id.astype(str)))
gw_by_g={}
for g,w in gw_pairs: gw_by_g.setdefault(g,set()).add(w)
tri_A=[]
for g,u in g_pairs:
    for w in gw_by_g.get(g,()):
        if (u,w) in uw_pairs: tri_A.append((g,u,w))
base_groups=pd.read_parquet(X/"provisional_multiwavelength_sources.parquet")
saved_triplets=int((base_groups.survey_count==3).sum())
if len(tri_A)!=saved_triplets: raise RuntimeError(f"A reproduction mismatch: {len(tri_A)} vs {saved_triplets}")
saved_triplet_members=set()
for r in base_groups[base_groups.survey_count==3].itertuples():
    m={x["survey"]:str(x["source_id"]) for x in json.loads(r.members_json)}
    saved_triplet_members.add((m["GLIMPSE I"],m["UKIDSS GPS DR8"],m["AllWISE"]))
if set(tri_A)!=saved_triplet_members: raise RuntimeError("A triplet membership differs from the saved G3 baseline")

# Catalog/WISE properties and photometric residuals remain diagnostics, not deblended flux truth.
gcat=pd.read_parquet(X/"unique_survey_detections/glimpse.parquet").set_index("designation",drop=False)
wcat=pd.read_parquet(X/"unique_survey_detections/allwise.parquet").set_index("designation",drop=False)
for name,tri in [("A",pd.DataFrame(tri_A,columns=["glimpse_id","ukidss_id","wise_id"])) ,("B",tri_B["80"]),("C",tri_C),("D",tri_D)]:
    if name!="A": tri=tri.copy()
    if len(tri):
        gg=gcat.loc[tri.glimpse_id].reset_index(drop=True); ww=wcat.loc[tri.wise_id].reset_index(drop=True)
        tri["glimpse_mag36"]=pd.to_numeric(gg.mag3_6,errors="coerce").to_numpy()
        tri["glimpse_mag45"]=pd.to_numeric(gg.mag4_5,errors="coerce").to_numpy()
        tri["glimpse_color36_45"]=pd.to_numeric(gg.color36_45,errors="coerce").to_numpy()
        tri["glimpse_density36"]=pd.to_numeric(gg.dens_3_6,errors="coerce").to_numpy()
        tri["glimpse_sky36"]=pd.to_numeric(gg.sky_3_6,errors="coerce").to_numpy()
        tri["w1mpro"]=pd.to_numeric(ww.w1mpro,errors="coerce").to_numpy(); tri["w2mpro"]=pd.to_numeric(ww.w2mpro,errors="coerce").to_numpy()
        tri["w1_minus_irac36"]=tri.w1mpro-tri.glimpse_mag36; tri["w2_minus_irac45"]=tri.w2mpro-tri.glimpse_mag45
    tri.to_parquet(OUT/f"cell_{name}_triplets.parquet",index=False)

summary_rows=[]
def add(cell,count,status,details=""):
    summary_rows.append({"cell":cell,"accepted_triplets":int(count),"status":status,"details":details})
add("A",len(tri_A),"reproduced by fixed-radii gates and exact three-edge support","matches saved G3 complete-triplet count")
add("B",len(tri_B["80"]),"executed: three pair gates plus assessed nominated-pair proxy >=0.80 in both bands","intermediate and unassessed proxy cases are not accepted")
add("C",len(tri_C),"executed: same-anchor G-U/G-W hub; U-W diagnostic only","existing G-W count veto retained")
add("D",len(tri_D),"executed: same-anchor G-U/G-W hub plus assessed proxy >=0.80 both bands","intermediate and unassessed proxy cases are not accepted")
pd.DataFrame(summary_rows).to_csv(OUT/"four_way_triplet_counts.csv",index=False)
pd.DataFrame([{"cell":"B","cutoff_both_bands":float(t)/100,"triplets":int(len(tri_B[t]))} for t in ("50","70","80","90")]+[{"cell":"D","cutoff_both_bands":float(t)/100,"triplets":int(len(tri_sens[t]))} for t in ("50","70","80","90")]).to_csv(OUT/"proxy_threshold_sensitivity.csv",index=False)

# Proxy coverage, completeness and retained counts by observed GLIMPSE anchor properties.
eligible=gw[gw.position_gate_pass].copy()
props=gcat.reset_index(drop=True)[["designation","mag3_6","dens_3_6","sky_3_6","f3_6","f4_5","color36_45"]].copy()
props["brightness_bin"]=pd.cut(pd.to_numeric(props.mag3_6,errors="coerce"),[-np.inf,10,13,16,np.inf],labels=["<=10","10-13","13-16",">16"])
for col,label in [("dens_3_6","crowding_bin"),("sky_3_6","background_bin")]:
    vals=pd.to_numeric(props[col],errors="coerce"); q=vals.quantile([1/3,2/3]).to_list()
    props[label]=pd.cut(vals,[-np.inf,*q,np.inf],labels=["low","mid","high"],duplicates="drop")
props["available_bands"]=(pd.to_numeric(props.f3_6,errors="coerce").notna().astype(int)+2*pd.to_numeric(props.f4_5,errors="coerce").notna().astype(int)).map({0:"neither",1:"3.6_only",2:"4.5_only",3:"both"})
eligible=eligible.merge(props,left_on="left_source_id",right_on="designation",how="left",validate="many_to_one")
eligible["d_proxy_status"]=eligible.proxy_assessment_status.fillna("no_anchor_assessment")
eligible["share_min"]=eligible[["share36","share45"]].min(axis=1)
for dim in ["crowding_bin","brightness_bin","background_bin","available_bands","d_proxy_status","proxy_bin_80_50"]:
    by=eligible.groupby(dim,dropna=False).agg(candidate_pairs=("left_source_id","size"),assessed=("proxy_assessment_status",lambda x:int(x.eq("assessed_both_bands").sum())),median_min_share=("share_min","median"),pass80=("proxy_bin_80_50",lambda x:int(x.eq("clean_ge_0p80_both").sum()))).reset_index()
    by.insert(0,"stratification",dim); by.rename(columns={dim:"stratum"},inplace=True)
    by.to_csv(OUT/f"stratification_{dim}.csv",index=False)

# WISE-to-IRAC residuals by proxy bin and color bin, using the archive-matched anchor magnitude.
res=eligible[eligible.proxy_assessment_status.eq("assessed_both_bands")].copy()
res=res.merge(wcat.reset_index(drop=True)[["designation","w1mpro","w2mpro"]].rename(columns={"designation":"wise_lookup_id"}),left_on="right_source_id",right_on="wise_lookup_id",how="left")
res["w1_minus_irac36"]=pd.to_numeric(res.w1mpro,errors="coerce")-pd.to_numeric(res.archive_anchor_mag36,errors="coerce")
res["w2_minus_irac45"]=pd.to_numeric(res.w2mpro,errors="coerce")-pd.to_numeric(res.archive_anchor_mag45,errors="coerce")
res["color_bin"]=pd.qcut(pd.to_numeric(res.color36_45,errors="coerce"),4,labels=["Q1","Q2","Q3","Q4"],duplicates="drop")
def quantiles(frame,by):
    out=[]
    for val,part in frame.groupby(by,dropna=False):
        for col in ["w1_minus_irac36","w2_minus_irac45"]:
            v=part[col].dropna()
            out.append({"stratum":str(val),"residual":col,"n":len(v),"median":v.median(),"q10":v.quantile(.1),"q90":v.quantile(.9)})
    return pd.DataFrame(out)
quantiles(res,"proxy_bin_80_50").to_csv(OUT/"wise_irac_residuals_by_proxy_bin.csv",index=False)
quantiles(res,"color_bin").to_csv(OUT/"wise_irac_residuals_by_color.csv",index=False)
res.to_parquet(OUT/"wise_irac_residual_diagnostics.parquet",index=False)

blendtest={"total_position_gate_gw_candidates":int(gw.position_gate_pass.sum()),"baseline_count_veto_rejects_among_position_pass":int((gw.position_gate_pass&gw.possible_blend.fillna(False)).sum()),"proxy_assessed_position_gate_gw":int((gw.position_gate_pass&assessed.reindex(gw.index,fill_value=False)).sum()),"proxy_unassessed_position_gate_gw":int((gw.position_gate_pass&~assessed.reindex(gw.index,fill_value=False)).sum()),"proxy_80pass_position_gate_gw":int((gw.position_gate_pass&clean80.reindex(gw.index,fill_value=False)).sum()),"candidate_proxy_flux_validity":proxies.proxy_assessment_status.value_counts().to_dict()}
(OUT/"candidate_gate_and_proxy_summary.json").write_text(json.dumps(blendtest,indent=2,default=str)+"\n")
print(pd.DataFrame(summary_rows).to_string(index=False));print(json.dumps(blendtest,indent=2))
