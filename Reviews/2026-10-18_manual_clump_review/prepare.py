"""Read-only extraction for a manual review exercise; never writes production data."""
from pathlib import Path
import json, csv, hashlib, subprocess, shutil
from urllib.parse import urlencode
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=ROOT/'Maps & Catalog'
P=next(DATA.rglob('higal_parent_clumps_v1.csv'))
parent=pd.read_csv(P);parent['csv_row']=np.arange(len(parent))+2
pc=SkyCoord(parent.pmw_ra.to_numpy()*u.deg,parent.pmw_dec.to_numpy()*u.deg)
nn,dist,_=pc.match_to_catalog_sky(pc,nthneighbor=2)
parent['nearest_parent']=parent.clump_id.to_numpy()[nn];parent['neighbor_arcsec']=dist.arcsec
counts={}
for s in ['glimpse','allwise','ukidss']:
 d=pd.read_parquet(P.parent/f'ellipse_footprint_filter/outputs/full/{s}_ellipse_filtered.parquet',columns=['clump_id'])
 counts[s]=d.clump_id.astype(str).value_counts()
 parent[s+'_count']=parent.clump_id.astype(str).map(counts[s]).fillna(0).astype(int)
selected=[]
def add(cid,topic):
 cid=int(cid)
 if cid not in [x[0] for x in selected]:selected.append((cid,topic))
for cid,topic in [(6671,'A smaller than B: trace the stored axes'),(6062,'Negative PA: equivalent angles'),(6350,'High-latitude comparison'),(13233,'Isolated far-infrared morphology'),(17198,'Geometry and infrared detections'),(21457,'A second orientation control'),(18583,'Boundary membership comparison'),(18203,'Independent repeat of the geometry check')]:add(cid,topic)
add(8230,'Crowded GLIMPSE field')
add(16298,'Crowded UKIDSS field')
z=parent[(parent.ukidss_count==0)&parent.pmw_glon_deg.between(46.9,47.8)]
add(z.iloc[0].clump_id,'No retained UKIDSS sources: distinguish causes')
add(parent[parent.match_method=='exact_name'].iloc[0].clump_id if (parent.match_method=='exact_name').any() else parent[parent.match_method.str.contains('exact')].iloc[0].clump_id,'Exact-name parent match control')
add(parent.sort_values('d1_arcsec',ascending=False).iloc[0].clump_id,'Positional match close to the 5 arcsec limit')
over=parent[(parent.neighbor_arcsec<parent.r_fwhm_arcsec)&(parent.glimpse_count>0)].sort_values('neighbor_arcsec').iloc[0]
add(over.clump_id,'Overlapping clumps: first member');add(over.nearest_parent,'Overlapping clumps: second member')
add(parent.iloc[0].clump_id,'Low-longitude survey-product edge')
assert len(selected)==16
ids={str(x[0]) for x in selected}; chosen=parent[parent.clump_id.astype(str).isin(ids)].copy()
(OUT/'maps').mkdir(exist_ok=True);(OUT/'cases').mkdir(exist_ok=True)
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.generic):x=x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def dump(path,x):path.write_text(json.dumps(clean(x),indent=2,allow_nan=False))
dump(OUT/'selection.json',[dict(case=f'C{i:02}',topic=t,**parent[parent.clump_id==cid].iloc[0].to_dict()) for i,(cid,t) in enumerate(selected,1)])
print('Selected',selected,flush=True)

# Preserve all original fields for the selected raw pairings, including physical line numbers.
raw={s:[] for s in ['glimpse','allwise','ukidss']}
for s in ['glimpse','allwise']:
 f=DATA/f'Catalogs/{s}_higal_bulk.tbl'
 with f.open() as h:
  for lineno,line in enumerate(h,1):
   if line.startswith('|'):
    bars=[i for i,c in enumerate(line) if c=='|'];names=[line[a+1:b].strip() for a,b in zip(bars,bars[1:])]
    spans=[(0,bars[1])]+[(bars[i]+1,bars[i+1]) for i in range(1,len(bars)-1)]
    for _ in range(3):next(h);lineno+=1
    break
  start=lineno+1; k=names.index('clump_id_01');a,b=spans[k]
  for physical,line in enumerate(h,start):
   if line[a:b].strip() not in ids:continue
   rec={n:line[a:b].strip() for n,(a,b) in zip(names,spans)}
   rec.update(_file=str(f),_physical_line=physical,_data_row_1based=physical-start+1)
   raw[s].append(rec)
 dump(OUT/f'{s}_raw_selected.json',raw[s]); print('Raw',s,len(raw[s]),flush=True)
f=P.parent/'ukidss_gps_dr8_wsa_crossid/ukidss_gps_dr8_all_pairings.parquet'
offset=0
for batch in pq.ParquetFile(f).iter_batches(batch_size=100000):
 d=batch.to_pandas(); mask=d.clump_id.astype(str).isin(ids)
 for ix,row in d[mask].iterrows():
  rec=row.to_dict();rec['sourceID']=str(rec['sourceID']);rec.update(_file=str(f),_data_row_1based=offset+int(ix)+1)
  raw['ukidss'].append(rec)
 offset+=len(d)
dump(OUT/'ukidss_raw_selected.json',raw['ukidss']);print('Raw ukidss',len(raw['ukidss']),flush=True)

# Locate the exact rows retained in the existing E0 processing output.
filtered={s:{} for s in raw}
for s in raw:
 f=P.parent/f'ellipse_footprint_filter/outputs/full/{s}_ellipse_filtered.parquet';offset=0
 for b in pq.ParquetFile(f).iter_batches(batch_size=100000):
  d=b.to_pandas();sub=d[d.clump_id.astype(str).isin(ids)]
  for ix,r in sub.iterrows():
   sid=str(r['sourceID' if s=='ukidss' else 'designation'])
   filtered[s][(str(r.clump_id),sid)]=dict(file=str(f),row_1based=offset+int(ix)+1,ellipse_q=float(r.ellipse_q))
  offset+=len(d)

pmwf=next(DATA.rglob('J_A+A_591_A149_higalpmw.fits'))
with fits.open(pmwf) as hd:
 tab=hd[1].data
 print('PMW columns',tab.names,flush=True)
 pmw={}
 for _,r in chosen.iterrows():
  ix=np.where(tab['Name']==r.pmw_name)[0]; assert len(ix)==1
  j=int(ix[0]); pmw[int(r.clump_id)]={'file':str(pmwf),'hdu':1,'data_row_1based':j+1,'fields':{n:clean(tab[n][j]) for n in ['Name','RAJ2000','DEJ2000','FWHMA','FWHMB','PA']}}
  for n in ['FWHMA','FWHMB','PA']: assert np.isclose(tab[n][j],r[n])

eliafile=next(DATA.rglob('higal-elia-2021.csv'));elia=pd.read_csv(eliafile)
cache=ROOT/'Reviews/2026-10-11_pa_convention_resolution/maps/esa'
manifest=[];cases=[]
for i,(cid,topic) in enumerate(selected,1):
 r=parent[parent.clump_id==cid].iloc[0];center=SkyCoord(r.pmw_ra*u.deg,r.pmw_dec*u.deg)
 cg=center.galactic;Pangle=np.deg2rad(r.PA);a=r.FWHMA/2;b=r.FWHMB/2
 sources=[]
 for s in raw:
  rows=[v for v in raw[s] if str(v['clump_id' if s=='ukidss' else 'clump_id_01'])==str(cid)]
  for n,v in enumerate(rows,1):
   ra=float(v['RA' if s=='ukidss' else 'ra']);dec=float(v['Dec' if s=='ukidss' else 'dec'])
   c=SkyCoord(ra*u.deg,dec*u.deg);E,N=cg.spherical_offsets_to(c.galactic);e,north=center.spherical_offsets_to(c)
   E,N,e,north=E.arcsec,N.arcsec,e.arcsec,north.arcsec
   qa=(-E*np.cos(Pangle)+N*np.sin(Pangle))/a;qb=(E*np.sin(Pangle)+N*np.cos(Pangle))/b
   q3=qa**2+qb**2;q0=((e*np.sin(Pangle)+north*np.cos(Pangle))/a)**2+((e*np.cos(Pangle)-north*np.sin(Pangle))/b)**2
   sid=str(v['sourceID' if s=='ukidss' else 'designation']);saved=filtered[s].get((str(cid),sid))
   if saved:assert abs(saved['ellipse_q']-q0)<1e-6
   sources.append(dict(label=s[0].upper()+str(n).zfill(3),survey=s,source_id=sid,ra=ra,dec=dec,west=-E,north=N,q_E0=q0,q_G3=q3,saved_E0=saved,raw=v))
 # Label a manageable set: near boundary, changed membership, and WISE blending candidates.
 focus=[]
 def focus_add(v):
  if v and v['label'] not in focus:focus.append(v['label'])
 for s in raw:
  vs=[v for v in sources if v['survey']==s]
  if vs:focus_add(min(vs,key=lambda v:abs(v['q_G3']-1)))
  changes=[v for v in vs if (v['q_E0']<=1)!=(v['q_G3']<=1)]
  if changes:focus_add(min(changes,key=lambda v:abs(v['q_G3']-1)))
 wise=[v for v in sources if v['survey']=='allwise' and v['q_G3']<=1]
 high=[v for v in sources if v['survey']=='glimpse']
 pairs=[]
 for w in wise:
  wc=SkyCoord(w['ra']*u.deg,w['dec']*u.deg)
  near=sorted([(float(wc.separation(SkyCoord(v['ra']*u.deg,v['dec']*u.deg)).arcsec),v) for v in high],key=lambda x:x[0])
  near=[(d,v) for d,v in near if d<=5]
  if len(near)>1:
   focus_add(w)
   for d,v in near[:2]:focus_add(v);pairs.append(dict(left=w['label'],right=v['label'],separation_arcsec=d))
   break
 ix=elia.index[elia.id==cid];assert len(ix)==1
 er=elia.loc[ix[0]]
 nearparents=parent[(center.separation(pc).arcsec<90)&(parent.clump_id!=cid)]
 case=dict(case=f'C{i:02}',topic=topic,clump_id=cid,parent=r.to_dict(),parent_file=str(P),pmw=pmw[cid],elia=dict(file=str(eliafile),csv_row=int(ix[0])+2,fields=er.to_dict()),sources=sources,focus=focus,pairs=pairs,neighbors=nearparents.to_dict('records'))
 cases.append(case);dump(OUT/'cases'/f'C{i:02}.json',case)
 for band,hips in [('350','https://skies.esac.esa.int/Herschel/SPIRE350'),('W1','https://alasky.cds.unistra.fr/AllWISE/W1')]:
  dest=OUT/'maps'/f'C{i:02}_{band}.fits';cached=cache/f'{r.pmw_name}.fits'
  if band=='350' and cached.exists():
   shutil.copy2(cached,dest);url=cached.with_suffix('.url').read_text().strip();origin=str(cached)
  else:
   url='https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urlencode(dict(hips=hips,width=240,height=240,fov=0.1,projection='TAN',coordsys='galactic',ra=r.pmw_ra,dec=r.pmw_dec,format='fits'));origin='download'
  manifest.append(dict(case=f'C{i:02}',band=band,path=str(dest),url=url,origin=origin))
dump(OUT/'image_requests.json',manifest)
print('EXTRACTION COMPLETE',len(cases),flush=True)
