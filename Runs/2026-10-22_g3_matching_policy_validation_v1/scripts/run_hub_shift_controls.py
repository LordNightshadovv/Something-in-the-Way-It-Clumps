#!/usr/bin/env python3
"""Rerun six full G-centered hub controls with the same candidate/blend competition."""
from pathlib import Path
import importlib.util,json,yaml,numpy as np,pandas as pd
RUN=Path(__file__).resolve().parents[1]; ROOT=RUN.parents[1]; X=RUN/'crossmatch'; OUT=RUN/'four_way'; OUT.mkdir(exist_ok=True)
modpath=RUN/'scripts/crossmatch_surveys_g3_v1.py'; spec=importlib.util.spec_from_file_location('matcher',modpath); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg=yaml.safe_load((RUN/'matching_config_g3.yaml').read_text()); S=cfg['surveys']; G0=pd.read_parquet(X/'unique_survey_detections/glimpse.parquet'); U0=pd.read_parquet(X/'unique_survey_detections/ukidss.parquet'); W0=pd.read_parquet(X/'unique_survey_detections/allwise.parquet')
auxdir=Path(cfg['data_root'])
oldaux=ROOT/'Runs/2026-10-20_g3_v1/crossmatch/boundary_candidate_detections'
GA=pd.read_parquet(oldaux/'glimpse_candidate_only_from_65arcsec.parquet'); UA=pd.read_parquet(oldaux/'ukidss_candidate_only_from_65arcsec.parquet'); WA=pd.read_parquet(oldaux/'allwise_candidate_only_from_65arcsec.parquet')
parent=pd.read_csv(ROOT/'Maps & Catalog'/cfg['parent_geometry_path']); pra=parent[cfg['parent_ra']].to_numpy(float); pdec=parent[cfg['parent_dec']].to_numpy(float); r=cfg['retrieval_radius_arcsec']-5
R={ 'GU':1.,'GW':2. }
def prep(left,right,leftaux,rightaux,ls,rs,shift=None):
 l=left.copy(); la=leftaux.copy()
 lra=l[ls['ra']].to_numpy(float);ldec=l[ls['dec']].to_numpy(float); lar=la[ls['ra']].to_numpy(float);lad=la[ls['dec']].to_numpy(float)
 lc=m.coverage_mask(lra,ldec,pra,pdec,r); lac=m.coverage_mask(lar,lad,pra,pdec,r) if len(la) else np.zeros(0,bool)
 if shift is not None:
  sr,sd=m.shift_catalog(l,ls,shift); sa,sb=m.shift_catalog(la,ls,shift); sc=m.coverage_mask(sr,sd,pra,pdec,r); sac=m.coverage_mask(sa,sb,pra,pdec,r) if len(la) else np.zeros(0,bool); eligible=lc&sc
  l=l.loc[eligible].copy().reset_index(drop=True);l[ls['ra']],l[ls['dec']]=sr[eligible],sd[eligible]
  la=la.loc[lac&sac].copy().reset_index(drop=True)
  if len(la):la[ls['ra']],la[ls['dec']]=sa[lac&sac],sb[lac&sac]
 else:
  eligible=lc; l=l.loc[lc].copy().reset_index(drop=True);la=la.loc[lac].copy().reset_index(drop=True)
 rc=m.coverage_mask(right[rs['ra']].to_numpy(float),right[rs['dec']].to_numpy(float),pra,pdec,r); rac=m.coverage_mask(rightaux[rs['ra']].to_numpy(float),rightaux[rs['dec']].to_numpy(float),pra,pdec,r) if len(rightaux) else np.zeros(0,bool)
 rr=right.loc[rc].copy().reset_index(drop=True);raux=rightaux.loc[rac].copy().reset_index(drop=True)
 cand=m.search_candidates(l,rr,ls,rs,5.)
 if len(cand):cand['left_candidate_only_outside_ellipse']=False;cand['right_candidate_only_outside_ellipse']=False
 b=m.boundary_pair_candidates(l,rr,la,raux,ls,rs,5.)
 if len(b):cand=m.refresh_candidate_relationships(pd.concat([cand,b],ignore_index=True,sort=False) if len(cand) else b)
 return l,rr,cand

def accepted(left,right,cand,ls,rs,radius,wise=False):
 if not len(cand):return pd.DataFrame(columns=['g','other'])
 d=cand[cand.separation_arcsec<=radius].copy()
 if wise:
  sub=cand[cand.separation_arcsec<=5]
  counts=sub.groupby('right_source_id').left_source_id.nunique().to_dict(); d['possible_blend']=d.right_source_id.map(lambda w:counts.get(w,0)>=2)
 else:d['possible_blend']=False
 dl=d.groupby('left_source_id').right_source_id.nunique();dr=d.groupby('right_source_id').left_source_id.nunique()
 strict=d.mutual_nearest.fillna(False)&d.left_source_id.map(dl).eq(1)&d.right_source_id.map(dr).eq(1)&~d.possible_blend
 primary=~d.left_candidate_only_outside_ellipse.fillna(False)&~d.right_candidate_only_outside_ellipse.fillna(False)
 q=d[strict&primary][['left_source_id','right_source_id']].drop_duplicates().copy();q.columns=['g','other'];return q

# Fixed G anchor strata for describing where hub yields and control fractions vary.
G=G0.set_index(S['GLIMPSE I']['id'],drop=False); gcat=G.reset_index(drop=True)
for col,cut,label in [('mag3_6',[-np.inf,10,13,16,np.inf],['<=10','10-13','13-16','>16']),('dens_3_6',None,None),('sky_3_6',None,None)]:
 if col=='mag3_6':gcat['brightness_bin']=pd.cut(pd.to_numeric(gcat[col],errors='coerce'),cut,labels=label)
 else:
  v=pd.to_numeric(gcat[col],errors='coerce');q=v.quantile([1/3,2/3]).to_list();gcat['crowding_bin' if col=='dens_3_6' else 'background_bin']=pd.cut(v,[-np.inf,*q,np.inf],labels=['low','mid','high'],duplicates='drop')
gcat['available_bands']=(pd.to_numeric(gcat.f3_6,errors='coerce').notna().astype(int)+2*pd.to_numeric(gcat.f4_5,errors='coerce').notna().astype(int)).map({0:'neither',1:'3.6_only',2:'4.5_only',3:'both'})
shifts=[tuple(map(float,x)) for x in cfg['control_shifts_arcsec']]; allrows=[]; saved=[]; saved_real=[]; position_saved=[]; position_real=[]
for i,sh in enumerate(shifts,1):
 print(f'control {i}/{len(shifts)} shift={sh}',flush=True)
 for mode in ['real_comparable','shifted']:
  shift=None if mode=='real_comparable' else sh
  g1,u1,gu=prep(G0,U0,GA,UA,S['GLIMPSE I'],S['UKIDSS GPS DR8'],shift)
  g2,w1,gw=prep(G0,W0,GA,WA,S['GLIMPSE I'],S['AllWISE'],shift)
  gua=accepted(g1,u1,gu,S['GLIMPSE I'],S['UKIDSS GPS DR8'],1.)
  gwa=accepted(g2,w1,gw,S['GLIMPSE I'],S['AllWISE'],2.,True)
  gwpos=accepted(g2,w1,gw,S['GLIMPSE I'],S['AllWISE'],2.,False)
  links=gua.merge(gwa,on='g',suffixes=('_u','_w'))
  poslinks=gua.merge(gwpos,on='g',suffixes=('_u','_w'))
  # Ensure G eligibility was intersected consistently across both right-survey footprints.
  keep=set(g1[S['GLIMPSE I']['id']].astype(str))&set(g2[S['GLIMPSE I']['id']].astype(str));links=links[links.g.astype(str).isin(keep)]
  counts=links.groupby('g').size();links=links[counts.reindex(links.g).to_numpy()==1].copy()
  poslinks=poslinks[poslinks.g.astype(str).isin(keep)].copy();pc=poslinks.groupby('g').size();poslinks=poslinks[pc.reindex(poslinks.g).to_numpy()==1].copy()
  if mode=='real_comparable':position_real.append(poslinks.assign(control_run=i,shift_east_arcsec=sh[0],shift_north_arcsec=sh[1]))
  else:position_saved.append(poslinks.assign(control_run=i,shift_east_arcsec=sh[0],shift_north_arcsec=sh[1]))
  if mode=='real_comparable':
   base=links.copy(); base['shift_east_arcsec']=sh[0];base['shift_north_arcsec']=sh[1];base['control_run']=i;saved_real.append(base)
  else:
   links['shift_east_arcsec']=sh[0];links['shift_north_arcsec']=sh[1];links['control_run']=i;links['control_triplet']=True;saved.append(links)
  strata=gcat.set_index(S['GLIMPSE I']['id'],drop=False)
  for dim in ['all','crowding_bin','brightness_bin','background_bin','available_bands']:
   if dim=='all': nreal=base.g.nunique();nctrl=links.g.nunique()
   else:
    def getn(frame):
     ids=frame.g.astype(str).unique(); ss=strata.reindex(ids);return ss.groupby(dim,dropna=False).size()
    a=getn(base);b=getn(links)
    for val in sorted(set(a.index)|set(b.index),key=str):
     nr=int(a.get(val,0)); nc=int(b.get(val,0)); allrows.append({'run':i,'shift_east_arcsec':sh[0],'shift_north_arcsec':sh[1],'selection':mode,'stratification':dim,'stratum':str(val),'eligible_real_hubs':nr,'control_hubs':nc,'control_over_real':nc/max(nr,1)})
    continue
   allrows.append({'run':i,'shift_east_arcsec':sh[0],'shift_north_arcsec':sh[1],'selection':mode,'stratification':dim,'stratum':'all','eligible_real_hubs':nreal if mode=='real_comparable' else base.g.nunique(),'control_hubs':nctrl if mode=='shifted' else nreal,'control_over_real':nctrl/max(nreal,1) if mode=='shifted' else 0.})
 pd.DataFrame(allrows).to_csv(OUT/'hub_shift_control_runs_partial.csv',index=False)
if saved:pd.concat(saved,ignore_index=True).to_parquet(OUT/'hub_shifted_control_triplets.parquet',index=False)
if saved_real:pd.concat(saved_real,ignore_index=True).to_parquet(OUT/'hub_comparable_real_triplets_by_shift.parquet',index=False)
if position_saved:pd.concat(position_saved,ignore_index=True).to_parquet(OUT/'hub_position_only_shifted_hubs.parquet',index=False)
if position_real:pd.concat(position_real,ignore_index=True).to_parquet(OUT/'hub_position_only_real_hubs_by_shift.parquet',index=False)
df=pd.DataFrame(allrows);df.to_csv(OUT/'hub_shift_control_runs.csv',index=False)
agg=df[df.selection.eq('shifted')].groupby(['stratification','stratum']).control_over_real.agg(['count','mean','std','min','max']).reset_index();agg.to_csv(OUT/'hub_shift_control_summary.csv',index=False)
print(agg.to_string(index=False));print('Saved shifted candidate triplets:',sum(len(x) for x in saved))
