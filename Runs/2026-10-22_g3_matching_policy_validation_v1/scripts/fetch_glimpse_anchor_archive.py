#!/usr/bin/env python3
"""Fetch scoped Archive records around the complete reliable G3 Catalog anchor inventory."""
from pathlib import Path
import json,re,time
import pandas as pd, requests
from astropy.table import Table
RUN=Path(__file__).resolve().parents[1]; X=RUN/'crossmatch'; A=RUN/'archive'; D=A/'anchor_response_chunks'; D.mkdir(exist_ok=True)
BATCH=500; LIMIT=1_000_000; CATALOG='glimpse_s07_ar'
COLS='designation,ra,dec,l,b,dra,ddec,mag3_6,d3_6m,f3_6,df3_6,rms_f3_6,sn_3_6,sky_3_6,dens_3_6,n3_6,m3_6,sqf_3_6,mf3_6,mag4_5,d4_5m,f4_5,df4_5,rms_f4_5,sn_4_5,sky_4_5,dens_4_5,n4_5,m4_5,sqf_4_5,mf4_5,csf'
g=pd.read_parquet(X/'unique_survey_detections/glimpse.parquet'); src=[{'glimpse_id':str(r.designation),'ra':float(r.ra),'dec':float(r.dec)} for r in g.itertuples()]
def parse(path):
 if not path.exists():return None
 s=path.read_text(errors='replace'); m=re.search(r'^\\RowsRetrieved\s*=\s*(\d+)',s,re.M)
 if not m or '[struct stat="ERROR"' in s:return None
 try:
  t=Table.read(path,format='ascii.ipac')
  return t if len(t)==int(m.group(1)) else None
 except:return None
(A/'anchor_archive_input_manifest.json').write_text(json.dumps({'catalog':CATALOG,'radius_arcsec':5,'unique_glimpse_catalog_anchors':len(src),'batch_size':BATCH,'outrows':LIMIT},indent=2)+'\n')
def parse_text(body):
 m=re.search(r'^\\RowsRetrieved\s*=\s*(\d+)',body,re.M)
 if not m or '[struct stat="ERROR"' in body:return False
 try:return len(Table.read(body.splitlines(),format='ascii.ipac'))==int(m.group(1)) and int(m.group(1))<LIMIT
 except:return False
s=requests.Session()
for st in range(0,len(src),BATCH):
 en=min(st+BATCH,len(src)); p=D/f'anchor_{st:06d}_{en:06d}.tbl'
 if parse(p) is None:
  t=Table({'ra':[z['ra'] for z in src[st:en]],'dec':[z['dec'] for z in src[st:en]],'major':[5.]* (en-st),'query_id':list(range(st+1,en+1))}); tmp=D/f'upload_{st:06d}_{en:06d}.tbl'; t.write(tmp,format='ascii.ipac',overwrite=True)
  for attempt in range(3):
   with tmp.open('rb') as f:r=s.post('https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query',data={'catalog':CATALOG,'spatial':'Upload','uradius':'5','uradunits':'arcsec','outfmt':'1','outrows':str(LIMIT),'selcols':COLS},files={'filename':(tmp.name,f)},timeout=180)
   if r.status_code==200 and parse_text(r.text):p.write_text(r.text);break
   if attempt==2:raise RuntimeError(f'{st}:{en} HTTP {r.status_code}: {r.text[:300]}')
   time.sleep(2**attempt)
  tmp.unlink(missing_ok=True)
 print(f'G anchor Archive positions {st+1}-{en}',flush=True);time.sleep(.2)
frames=[]
for p in sorted(D.glob('anchor_*.tbl')):
 t=parse(p)
 if t is None:raise RuntimeError(f'bad response {p}')
 d=t.to_pandas()
 if len(d):
  if 'query_id_01' not in d:raise RuntimeError('missing query_id_01')
  d['query_id']=pd.to_numeric(d.query_id_01,errors='raise').astype('int64');frames.append(d)
links=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
links=links.merge(pd.DataFrame(src).assign(query_id=range(1,len(src)+1)),on='query_id',how='left',validate='many_to_one')
if links.glimpse_id.isna().any() or (links.dist_x>5.00001).any():raise RuntimeError('unmapped or outside radius')
links.to_parquet(A/'glimpse_anchor_archive_neighbors.parquet',index=False)
summary={'input_anchors':len(src),'links':len(links),'unique_archive_sources':int(links.designation.nunique()),'positions_with_rows':int(links.query_id.nunique()),'positions_without_rows':len(src)-int(links.query_id.nunique()),'chunks':len(list(D.glob('anchor_*.tbl'))),'max_rows_per_chunk':max((len(parse(p)) for p in D.glob('anchor_*.tbl')),default=0)}
(A/'anchor_archive_retrieval_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
