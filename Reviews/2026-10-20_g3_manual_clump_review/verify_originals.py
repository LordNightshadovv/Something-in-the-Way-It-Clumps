"""Verify provenance against original rows; augment positional-match evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
O=Path(__file__).resolve().parent
cases=[json.loads(f.read_text()) for f in sorted((O/'cases').glob('*.json'))]
report={'cases':len(cases),'images':0,'raw_ipac_focus_rows_checked':0,'parquet_focus_rows_checked':0,'saved_counts_checked':0,'positional_candidates_checked':0}
for r in json.loads((O/'image_manifest.json').read_text()):
 d,h=fits.getdata(r['path'],header=True);assert np.isfinite(d).any();report['images']+=1
def parquet_row(path,row1):
 pf=pq.ParquetFile(path);index=row1-1
 for k in range(pf.num_row_groups):
  n=pf.metadata.row_group(k).num_rows
  if index<n:return pf.read_row_group(k).slice(index,1).to_pylist()[0]
  index-=n
 raise AssertionError('Out of bounds')
for C in cases:
 assert len(C['sources'])==len({s['label'] for s in C['sources']})
 for survey in ['glimpse','allwise','ukidss']:
  assert sum(s['survey']==survey and bool(s['saved_E0']) for s in C['sources'])==C['parent'][survey+'_count'];report['saved_counts_checked']+=1
 for s in C['sources']:
  if s['label'] not in C['focus']:continue
  if s['survey']=='ukidss':
   r=parquet_row(s['raw']['_file'],s['raw']['_data_row_1based']);assert str(r['sourceID'])==s['source_id'];assert r['RA']==s['ra'];assert r['Dec']==s['dec'];report['parquet_focus_rows_checked']+=1
  if s['saved_E0']:
   z=s['saved_E0'];r=parquet_row(z['file'],z['row_1based']);assert str(r['clump_id'])==str(C['clump_id']);assert str(r['sourceID' if s['survey']=='ukidss' else 'designation'])==s['source_id'];assert abs(r['ellipse_q']-s['q_E0'])<1e-6
for survey in ['glimpse','allwise']:
 selected=[s for C in cases for s in C['sources'] if s['survey']==survey and s['label'] in C['focus']]
 wanted={s['raw']['_physical_line']:s for s in selected};path=selected[0]['raw']['_file'];header=None
 with open(path) as f:
  for line_no,line in enumerate(f,1):
   if header is None and line.startswith('|'):
    header=line;bars=[i for i,c in enumerate(header) if c=='|'];names=[header[a+1:b].strip() for a,b in zip(bars,bars[1:])];spans=[(0,bars[1])]+[(bars[i]+1,bars[i+1]) for i in range(1,len(bars)-1)]
   if line_no not in wanted:continue
   s=wanted.pop(line_no);raw={n:line[a:b].strip() for n,(a,b) in zip(names,spans)}
   assert all(raw[k]==v for k,v in s['raw'].items() if not k.startswith('_'));report['raw_ipac_focus_rows_checked']+=1
   if not wanted:break
 assert not wanted
with fits.open(cases[0]['pmw']['file']) as hd:
 tab=hd[1].data;allcoords=SkyCoord(tab['RAJ2000']*u.deg,tab['DEJ2000']*u.deg)
 for C in cases:
  p=C['parent'];C['nearest_PMW_candidates']=[]
  if p['query_ra_j2000_deg'] is None:continue
  q=SkyCoord(p['query_ra_j2000_deg']*u.deg,p['query_dec_j2000_deg']*u.deg)
  for rank in [1,2]:
   idx,d,_=q.match_to_catalog_sky(allcoords,nthneighbor=rank);idx=int(idx);distance=float(d.arcsec)
   assert abs(distance-p[f'd{rank}_arcsec'])<1e-5
   C['nearest_PMW_candidates'].append(dict(rank=rank,Name=str(tab['Name'][idx]),fits_record_1based=idx+1,RAJ2000=float(tab['RAJ2000'][idx]),DEJ2000=float(tab['DEJ2000'][idx]),separation_arcsec=distance))
  report['positional_candidates_checked']+=1
  (O/'cases'/f"{C['case']}.json").write_text(json.dumps(C,indent=2))
report['status']='PASS'
(O/'original_locator_recheck.json').write_text(json.dumps(report,indent=2));print(report)
