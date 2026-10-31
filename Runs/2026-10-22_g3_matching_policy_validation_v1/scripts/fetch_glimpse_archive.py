#!/usr/bin/env python3
"""Fetch scoped GLIMPSE Archive neighbours around unique G3 AllWISE detections."""
from __future__ import annotations
import json, re, time
from pathlib import Path
import pandas as pd
import requests
from astropy.table import Table

ROOT=Path(__file__).resolve().parents[3]
RUN=Path(__file__).resolve().parents[1]
X=RUN/"crossmatch"
ARCH=RUN/"archive"
CHUNKS=ARCH/"response_chunks"
CHUNKS.mkdir(parents=True,exist_ok=True)
OUTROWS=1_000_000
BATCH=500
CATALOG="glimpse_s07_ar"
SELCOLS=",".join(["designation","ra","dec","l","b","dra","ddec","mag3_6","d3_6m","f3_6","df3_6","rms_f3_6","sn_3_6","sky_3_6","dens_3_6","n3_6","m3_6","sqf_3_6","mf3_6","mag4_5","d4_5m","f4_5","df4_5","rms_f4_5","sn_4_5","sky_4_5","dens_4_5","n4_5","m4_5","sqf_4_5","mf4_5","csf"])

def read_count(text:str)->int:
    m=re.search(r"^\\RowsRetrieved\s*=\s*(\d+)",text,re.M)
    if not m: raise RuntimeError("IRSA response lacks RowsRetrieved")
    return int(m.group(1))
def valid_chunk(path:Path)->bool:
    try:
        s=path.read_text(errors="replace")
        if "[struct stat=\"ERROR\"" in s: return False
        t=Table.read(path,format="ascii.ipac")
        return len(t)==read_count(s)
    except Exception:return False

wise=pd.read_parquet(X/"unique_survey_detections/allwise.parquet")
spec=json.loads((RUN/"outputs/input_hashes.json").read_text())
source=[{"wise_id":str(r.designation),"wise_ra":float(r.ra),"wise_dec":float(r.dec)} for r in wise.itertuples()]
(ARCH/"archive_query_input_manifest.json").write_text(json.dumps({"catalog":CATALOG,"radius_arcsec":5,"unique_allwise_positions":len(source),"input_g3_hashes":spec,"batch_size":BATCH,"outrows":OUTROWS},indent=2)+"\n")
session=requests.Session()
for start in range(0,len(source),BATCH):
    end=min(start+BATCH,len(source)); path=CHUNKS/f"archive_{start:06d}_{end:06d}.tbl"
    if valid_chunk(path): continue
    batch=source[start:end]
    table=Table({"ra":[x["wise_ra"] for x in batch],"dec":[x["wise_dec"] for x in batch],"major":[5.0]*len(batch),"query_id":list(range(start+1,end+1))})
    temp=CHUNKS/f"upload_{start:06d}_{end:06d}.tbl"
    table.write(temp,format="ascii.ipac",overwrite=True)
    for attempt in range(3):
        with temp.open("rb") as f:
            response=session.post("https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query",
                data={"catalog":CATALOG,"spatial":"Upload","uradius":"5","uradunits":"arcsec","outfmt":"1","outrows":str(OUTROWS),"selcols":SELCOLS},
                files={"filename":(temp.name,f)},timeout=180)
        body=response.text
        if response.status_code==200 and "[struct stat=\"ERROR\"" not in body and "RowsRetrieved" in body:
            n=read_count(body)
            parsed=Table.read(body.splitlines(),format="ascii.ipac")
            if len(parsed)!=n: raise RuntimeError(f"Chunk {start}:{end} row-count mismatch header={n} parsed={len(parsed)}")
            if n>=OUTROWS: raise RuntimeError(f"Chunk {start}:{end} reached outrows ceiling; subdivide before continuing")
            path.write_text(body)
            break
        if attempt==2: raise RuntimeError(f"Chunk {start}:{end} failed: HTTP {response.status_code}: {body[:500]}")
        time.sleep(2**attempt)
    temp.unlink(missing_ok=True)
    print(f"Archive upload positions {start+1}-{end}: {read_count(path.read_text()):,} neighbours",flush=True)
    time.sleep(0.25)

# Merge links without collapsing the same Archive detection found around different WISE sources.
frames=[]; chunk_summary=[]
for path in sorted(CHUNKS.glob("archive_*.tbl")):
    if not valid_chunk(path): raise RuntimeError(f"Invalid saved chunk {path}")
    t=Table.read(path,format="ascii.ipac").to_pandas()
    if "query_id_01" not in t or "designation" not in t: raise RuntimeError(f"Missing input link or source ID in {path}")
    q=pd.to_numeric(t.query_id_01,errors="coerce")
    if q.isna().any(): raise RuntimeError(f"Null query_id_01 in {path}")
    t["query_id"]=q.astype("int64")
    frames.append(t)
    chunk_summary.append({"file":path.name,"rows":len(t),"query_positions":len(set(t.query_id))})
links=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
links=links.merge(pd.DataFrame(source).assign(query_id=range(1,len(source)+1)),on="query_id",how="left",validate="many_to_one")
if links.designation.isna().any() or links.wise_id.isna().any(): raise RuntimeError("Archive responses contain unknown/unmapped source links")
if (links.dist_x>5.00001).any(): raise RuntimeError("Archive response contains a row outside the requested 5 arcsec")
links.to_parquet(ARCH/"allwise_glimpse_archive_neighbors.parquet",index=False)
inventory=links.drop_duplicates("designation",keep="first").copy()
inventory.to_parquet(ARCH/"glimpse_archive_unique_inventory.parquet",index=False)
per_query=links.groupby("query_id").size().rename("archive_neighbor_count").reset_index()
allq=pd.DataFrame({"query_id":range(1,len(source)+1)}).merge(per_query,on="query_id",how="left")
allq["archive_neighbor_count"]=allq.archive_neighbor_count.fillna(0).astype("int32")
allq.to_csv(ARCH/"archive_query_coverage_by_wise.csv",index=False)
summary={"catalog":CATALOG,"radius_arcsec":5,"input_unique_allwise_positions":len(source),"response_chunks":chunk_summary,"neighbor_links":len(links),"unique_archive_sources":len(inventory),"input_positions_with_rows":int((allq.archive_neighbor_count>0).sum()),"input_positions_without_rows":int((allq.archive_neighbor_count==0).sum()),"max_neighbors_per_position":int(allq.archive_neighbor_count.max()),"outrows_ceiling_per_chunk":OUTROWS,"coverage_note":"A zero-row cone is a catalog non-detection within the query; it is not proof of no source or complete instrument coverage."}
(ARCH/"archive_retrieval_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
