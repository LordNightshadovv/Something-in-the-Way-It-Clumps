#!/usr/bin/env python3
"""Primary Codex review checks; separate from Luna's implementation.
Author: Codex primary, exact model/effort unknown; 2026-11-15.
Source chat/session: unknown. Role: supervising reviewer, not independent of design.
"""
from pathlib import Path
import json, math, csv, hashlib
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'Runs/2026-11-15_spatial_datasets_v1'
OUT=RUN/'outputs'
report={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
m=pd.read_csv(OUT/'master_spatial_catalogue.csv',dtype={'clump_id':str,'elia_id':str})
assert len(m)==17596 and m.clump_id.nunique()==17596
m=m.set_index('clump_id',drop=False)
report['parent_rows']=len(m)
sets={}
for b in [0,1,5]:
 parts={}
 for sec in ['train','validation','test']:
  p=OUT/f'{sec}_buffer_{b}arcmin.csv';a=pd.read_csv(p,dtype={'clump_id':str,'elia_id':str}).set_index('clump_id',drop=False)
  expect=m[(m.spatial_section==sec)&m[f'included_buffer_{b}arcmin']]
  pd.testing.assert_frame_equal(a.sort_index(),expect.sort_index(),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
  parts[sec]=set(a.index)
  assert a.all_five_band_coverage.all()
  lo,hi={'train':(17,47),'validation':(10,17),'test':(47,60)}[sec]
  assert (a.support_glon_min_deg>=lo).all() and (a.support_glon_max_deg<=hi).all()
  if sec=='train':
   dl=np.minimum(a.support_glon_min_deg.to_numpy()-17,47-a.support_glon_max_deg.to_numpy())
   lat=np.maximum(abs(a.support_glat_min_deg.to_numpy()),abs(a.support_glat_max_deg.to_numpy()))
   d=np.rad2deg(np.arcsin(np.cos(np.deg2rad(lat))*np.sin(np.deg2rad(dl))))*60
   assert (d>=0).all() if b==0 else (d>b).all()
  sets[b,sec]=parts[sec]
 assert not(parts['train']&parts['validation'] or parts['train']&parts['test'] or parts['validation']&parts['test'])
 included=m[m[f'included_buffer_{b}arcmin']]
 assert included.groupby('shared_entity_component_id').spatial_section.nunique().max()==1
report['exports']={f'{sec}_{b}arcmin':len(v) for (b,sec),v in sets.items()}
assert sets[5,'train']<=sets[1,'train']<=sets[0,'train']
for sec in ['validation','test']:assert sets[0,sec]==sets[1,sec]==sets[5,sec]
for cell in 'ABCD':
 src=pd.read_csv(ROOT/f'Runs/2026-11-10_presence_label_v3/outputs/cell_{cell}_presence_labels.csv',dtype={'clump_id':str}).set_index('clump_id')
 for col in src:
  pd.testing.assert_series_equal(src[col].sort_index(),m[f'cell_{cell}__{col}'].sort_index(),check_dtype=False,check_names=False)
report['all_label_columns_and_nulls_preserved']=True
elia=pd.read_csv(ROOT/'Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv',dtype={'id':str}).set_index('id')
for col in elia:
 expected=elia.loc[m.elia_id,col].reset_index(drop=True)
 actual=m[f'elia__{col}'].reset_index(drop=True)
 pd.testing.assert_series_equal(expected,actual,check_dtype=False,check_names=False)
report['all_elia_properties_exact_id_join']=True
manifest=pd.read_csv(OUT/'footprint_coverage_manifest.csv',dtype={'clump_id':str}).set_index('clump_id',drop=False)
assert set(manifest.index)==set(m.index)
checks=0;valid=0;totalbytes=0;shapes={b:[] for b in [70,160,250,350,500]}
for row in manifest.itertuples(index=False):
 path=RUN/row.cutout_file;assert path.exists();totalbytes+=path.stat().st_size
 with fits.open(path,checksum=True) as hd:
  assert str(hd[0].header['CLUMPID'])==row.clump_id
  allgood=True
  for h in hd:assert h.verify_checksum()==1 and h.verify_datasum()==1
  for b in shapes:
   data,mask=hd[f'B{b}'].data,hd[f'M{b}'].data
   assert data.shape==mask.shape and data.shape[0]==data.shape[1]
   assert set(np.unique(mask)).issubset({0,1})
   assert np.array_equal(np.isfinite(data),mask.astype(bool))
   assert hd[f'B{b}'].header['BUNIT']=='MJy/sr'
   good=bool(mask.all());assert good==getattr(row,f'valid_{b}um')
   allgood&=good;shapes[b].append(data.shape[0])
  assert allgood==row.all5valid
  valid+=int(allgood);checks+=1
 if checks%3000==0:print('image checksum/mask checks',checks,flush=True)
report.update(image_files_checked=checks,all_five_valid=valid,cutout_bytes=totalbytes)
report['array_side_pixels']={str(b):{'min':int(min(v)),'median':float(np.median(v)),'max':int(max(v))} for b,v in shapes.items()}
# Source-value checks use manual bilinear weights, not the extractor's sampler.
rng=np.random.default_rng(20261115)
ids=list(manifest[manifest.all5valid].index)
chosen=list(rng.choice(ids,size=60,replace=False))
near30=m.loc[ids].assign(delta=lambda x: abs(x.pmw_glon_deg-30)).sort_values('delta').head(4).index
chosen=list(dict.fromkeys(chosen+list(near30)))
errors=[]
for cid in chosen:
 row=manifest.loc[cid]
 with fits.open(RUN/row.cutout_file) as hd:
  parent=m.loc[cid];a=float(parent.FWHMA)/2;baxis=float(parent.FWHMB)/2;angle=np.deg2rad(float(parent.PA));t=np.linspace(0,2*np.pi,20001)
  xx=a*np.cos(t)*np.cos(angle)-baxis*np.sin(t)*np.sin(angle)
  yy=a*np.cos(t)*np.sin(angle)+baxis*np.sin(t)*np.cos(angle)
  half=float(hd[0].header['HALFW']);assert abs(max(abs(xx).max(),abs(yy).max())-half)<1e-5
  corners=[]
  for b in shapes:
   h=hd[f'B{b}'];w=WCS(h.header);n=h.data.shape[0]
   assert abs(n*abs(w.wcs.cdelt[0])*3600-2*half)<1e-9
   l0,b0=w.pixel_to_world_values((n-1)/2,(n-1)/2)
   lx,_=w.pixel_to_world_values((n-1)/2+1,(n-1)/2)
   _,by=w.pixel_to_world_values((n-1)/2,(n-1)/2+1)
   assert lx<l0 and by>b0
   corners.append(np.array(w.pixel_to_world_values([-.5,n-.5,n-.5,-.5],[-.5,-.5,n-.5,n-.5])))
   fields=row[f'source_{b}um'].split(';')
   # For single-source cases the recorded contributor is unambiguous.
   if len(fields)!=1:continue
   p=ROOT/fields[0].split('|')[0].removeprefix('image=')
   with fits.open(p,memmap=True) as sh:
    sw=WCS(sh[0].header);yy=xx=n//2;l,lat=w.pixel_to_world_values(xx,yy)
    sky=SkyCoord(l=l*u.deg,b=lat*u.deg,frame='galactic').icrs;sx,sy=sw.world_to_pixel(sky)
    ix,iy=int(np.floor(sx)),int(np.floor(sy));dx,dy=sx-ix,sy-iy;z=sh[0].data[iy:iy+2,ix:ix+2].astype(float)
    assert z.shape==(2,2) and np.isfinite(z).all()
    e=z[0,0]*(1-dx)*(1-dy)+z[0,1]*dx*(1-dy)+z[1,0]*(1-dx)*dy+z[1,1]*dx*dy
    if b in [70,160]:e/=abs(np.linalg.det(sw.pixel_scale_matrix))*(math.pi/180)**2*1e6
    err=abs(float(h.data[yy,xx])-e)/max(1,abs(e));assert err<1e-5,(cid,b,err);errors.append(err)
  assert max(np.max(abs(c-corners[0])) for c in corners)<1e-10
report['sampled_geometry_clumps']=len(chosen)
report['independent_source_value_checks']=len(errors)
report['max_source_value_relative_error']=max(errors)
report['reviewed_script_hashes']={p.name:sha(p) for p in (RUN/'scripts').glob('*.py')}
report['master_sha256']=sha(OUT/'master_spatial_catalogue.csv')
report['status']='all_primary_checks_passed'
p=Path(__file__).with_name('primary_checks.json');p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
