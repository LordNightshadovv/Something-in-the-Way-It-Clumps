#!/usr/bin/env python3
"""Map Catalog anchors to Archive rows and compute explicitly uncalibrated shares."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]; RUN=Path(__file__).resolve().parents[1]
X=RUN/"crossmatch"; AR=RUN/"archive"; OUT=AR/"proxy_assessments.parquet"
links=pd.read_parquet(AR/"allwise_glimpse_archive_neighbors.parquet")
g=pd.read_parquet(X/"unique_survey_detections/glimpse.parquet").set_index("designation",drop=False)
allwise=pd.read_parquet(X/"unique_survey_detections/allwise.parquet")
qmap={str(r.designation):i+1 for i,r in enumerate(allwise.itertuples())}
gw=pd.read_parquet(X/"pairwise_match_candidates/glimpse__allwise.parquet")
gw=gw[gw.separation_arcsec<=2.0].copy()
gw=gw[~gw.left_candidate_only_outside_ellipse.fillna(False)&~gw.right_candidate_only_outside_ellipse.fillna(False)]
gw=gw.drop_duplicates(["left_source_id","right_source_id"])
byq={int(q):d for q,d in links.groupby("query_id",sort=False)}

def numeric(a): return pd.to_numeric(a,errors="coerce").to_numpy(dtype=float,na_value=np.nan)
def angular_arcsec(ra1,dec1,ra2,dec2):
    a1,a2=np.deg2rad(ra1),np.deg2rad(ra2); d1,d2=np.deg2rad(dec1),np.deg2rad(dec2)
    h=np.sin((d2-d1)/2)**2+np.cos(d1)*np.cos(d2)*np.sin((a2-a1)/2)**2
    return np.rad2deg(2*np.arcsin(np.sqrt(np.clip(h,0,1))))*3600

rows=[]
for row in gw.itertuples():
    gid,wid=str(row.left_source_id),str(row.right_source_id)
    if gid not in g.index or wid not in qmap: continue
    q=qmap[wid]; neigh=byq.get(q)
    rec={"glimpse_id":gid,"wise_id":wid,"separation_g_w_arcsec":float(row.separation_arcsec),"archive_query_id":q,"archive_neighbor_count":0 if neigh is None else len(neigh)}
    cat=g.loc[gid]
    if isinstance(cat,pd.DataFrame): cat=cat.iloc[0]
    if neigh is None or neigh.empty:
        rec.update({"anchor_archive_status":"no_archive_neighbours","anchor_archive_id":None,"catalog_archive_sep_arcsec":np.nan})
        rows.append(rec); continue
    sep=angular_arcsec(float(cat.ra),float(cat.dec),numeric(neigh.ra),numeric(neigh.dec))
    order=np.argsort(sep); j=int(order[0]); d=float(sep[j]); anchor=neigh.iloc[j]
    n_within=int(np.sum(sep<=0.5))
    rec.update({"anchor_archive_status":"matched_unique_le_0p5arcsec" if d<=0.5 and n_within==1 else ("ambiguous_within_0p5arcsec" if n_within>1 else "no_unique_archive_correspondence_le_0p5arcsec"),"anchor_archive_id":str(anchor.designation) if d<=0.5 and n_within==1 else None,"catalog_archive_sep_arcsec":d,"anchor_archive_candidates_le_0p5arcsec":n_within})
    anchor_index=j
    for band,fluxcol,errcol,sqfcol,mfcol,magcol in [("36","f3_6","df3_6","sqf_3_6","mf3_6","mag3_6"),("45","f4_5","df4_5","sqf_4_5","mf4_5","mag4_5")]:
        flux=numeric(neigh[fluxcol]); err=numeric(neigh[errcol]); flags=numeric(neigh[sqfcol])
        # GLIMPSE-I SQF bits 19 and 20 flag predicted saturation and saturated-wing area.
        satmask=(1<<18)|(1<<19)
        sat=np.isfinite(flags)&((np.nan_to_num(flags,nan=0).astype(np.int64)&satmask)!=0)
        valid=np.isfinite(flux)&(flux>0)&np.isfinite(err)&(err>=0)&~sat
        total=float(np.nansum(flux[valid]))
        all_complete=bool(valid.all())
        a_flux=float(flux[anchor_index]) if valid[anchor_index] else np.nan
        share=(a_flux/total) if all_complete and total>0 and np.isfinite(a_flux) else np.nan
        share_err=np.nan
        if all_complete and total>0 and np.isfinite(a_flux):
            e0=float(err[anchor_index]); other_var=max(float(np.sum(err**2))-e0**2,0.0)
            share_var=((total-a_flux)**2*e0**2+a_flux**2*other_var)/(total**4)
            share_err=float(np.sqrt(share_var))
        screened=(flags==0)&valid
        scr_total=float(np.nansum(flux[screened])); scr_share=(a_flux/scr_total) if screened[anchor_index] and scr_total>0 else np.nan
        rec.update({f"anchor_archive_f{band}":a_flux,f"anchor_catalog_f{band}":float(pd.to_numeric(pd.Series([cat[fluxcol]]),errors="coerce").iloc[0]),f"anchor_archive_sqf{band}":float(flags[anchor_index]) if np.isfinite(flags[anchor_index]) else np.nan,
                    f"archive_valid_flux_count{band}":int(valid.sum()),f"archive_invalid_flux_count{band}":int((~valid).sum()),f"archive_valid_flux_sum{band}":total,f"archive_all_flux_complete{band}":all_complete,f"share{band}":share,f"share_error_independent{band}":share_err,
                    f"strict_sqf0_flux_sum{band}":scr_total,f"strict_sqf0_neighbor_count{band}":int(screened.sum()),f"strict_sqf0_share_conditional{band}":scr_share,
                    f"anchor_catalog_archive_flux_ratio{band}":float(pd.to_numeric(pd.Series([cat[fluxcol]]),errors="coerce").iloc[0])/a_flux if a_flux>0 and pd.notna(cat[fluxcol]) else np.nan,
                    f"catalog_mag{band}":float(pd.to_numeric(pd.Series([cat[magcol]]),errors="coerce").iloc[0]) if pd.notna(cat[magcol]) else np.nan,
                    f"archive_anchor_mag{band}":float(pd.to_numeric(pd.Series([anchor[magcol]]),errors="coerce").iloc[0]) if pd.notna(anchor[magcol]) else np.nan})
    assessed=rec.get("anchor_archive_status")=="matched_unique_le_0p5arcsec" and bool(rec.get("archive_all_flux_complete36")) and bool(rec.get("archive_all_flux_complete45")) and np.isfinite(rec.get("share36",np.nan)) and np.isfinite(rec.get("share45",np.nan))
    rec["proxy_assessment_status"]="assessed_both_bands" if assessed else "blend_unassessed"
    rec["conservative_min_band_share"]=min(rec["share36"],rec["share45"]) if assessed else np.nan
    rec["proxy_bin_80_50"]=("clean_ge_0p80_both" if rec["share36"]>=0.8 and rec["share45"]>=0.8 else ("fail_lt_0p50_either" if rec["share36"]<0.5 or rec["share45"]<0.5 else "intermediate_0p50_to_0p80")) if assessed else "blend_unassessed"
    rows.append(rec)
df=pd.DataFrame(rows)
df.to_parquet(OUT,index=False)
summary={"archive_neighbor_links":len(links),"unique_archive_sources":int(links.designation.nunique()),"candidate_primary_gw_pairs_within_2arcsec":len(gw),"proxy_rows":len(df),"anchor_archive_correspondence":df.anchor_archive_status.value_counts(dropna=False).to_dict(),"proxy_assessment":df.proxy_assessment_status.value_counts(dropna=False).to_dict(),"proxy_bins":df.proxy_bin_80_50.value_counts(dropna=False).to_dict(),"all_band_flux_completeness":{b:int(df.get(f"archive_all_flux_complete{b}",pd.Series(dtype=bool)).fillna(False).sum()) for b in ("36","45")},"catalog_archive_flux_ratios":{b:{"n":int(df[f"anchor_catalog_archive_flux_ratio{b}"].notna().sum()),"median":float(df[f"anchor_catalog_archive_flux_ratio{b}"].median()),"q10":float(df[f"anchor_catalog_archive_flux_ratio{b}"].quantile(.1)),"q90":float(df[f"anchor_catalog_archive_flux_ratio{b}"].quantile(.9))} for b in ("36","45")}}
(AR/"proxy_summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n")
df.to_csv(AR/"proxy_assessments.csv",index=False)
print(json.dumps(summary,indent=2,default=str))
