#!/usr/bin/env python3
"""Apply A-D triplet acceptance to six shifted full-group control populations."""
from pathlib import Path
import json,numpy as np,pandas as pd
RUN=Path(__file__).resolve().parents[1]; X=RUN/'crossmatch'; AR=RUN/'archive'; O=RUN/'four_way'; O.mkdir(exist_ok=True)
# Build independent actual U-W gates; in B, its proxy replaces the count veto, while A retains it.
uw=pd.read_parquet(X/'pairwise_match_candidates/ukidss__allwise.parquet');uw=uw[uw.separation_arcsec<=1.2].copy();l=uw.left_source_id.astype(str);r=uw.right_source_id.astype(str);ld=l.value_counts();rd=r.value_counts();pos=uw.mutual_nearest.fillna(False)&l.map(ld).eq(1)&r.map(rd).eq(1)&~uw.left_candidate_only_outside_ellipse.fillna(False)&~uw.right_candidate_only_outside_ellipse.fillna(False);uw['pos']=pos;uw['base']=pos&~uw.possible_blend.fillna(False);uwpos=set(zip(uw.loc[uw.pos,'left_source_id'].astype(str),uw.loc[uw.pos,'right_source_id'].astype(str)));uwbase=set(zip(uw.loc[uw.base,'left_source_id'].astype(str),uw.loc[uw.base,'right_source_id'].astype(str)))
# Archive mappings and actual WISE-centered neighbor inventory for nominated-pair proxy in controls.
g=pd.read_parquet(X/'unique_survey_detections/glimpse.parquet');w=pd.read_parquet(X/'unique_survey_detections/allwise.parquet');gids=g.designation.astype(str).tolist();wids=w.designation.astype(str).tolist();gq={x:i+1 for i,x in enumerate(gids)};wq={x:i+1 for i,x in enumerate(wids)}
a=pd.read_parquet(AR/'glimpse_anchor_archive_neighbors.parquet');byg={int(q):z for q,z in a.groupby('query_id',sort=False)}
# Tie each reliable Catalog anchor to one unique Archive source within 0.5 arcsec.
near=a[pd.to_numeric(a.dist_x,errors='coerce').le(.5)].copy();counts=near.groupby('query_id').size();unique_q=set(counts[counts.eq(1)].index.astype(int));anchor_id={gids[q-1]:str(z.designation.iloc[0]) for q,z in near[near.query_id.isin(unique_q)].groupby('query_id',sort=False)}
allw=pd.read_parquet(AR/'allwise_glimpse_archive_neighbors.parquet');byw={int(q):z for q,z in allw.groupby('query_id',sort=False)}
def num(v):return pd.to_numeric(v,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
def proxy(gid,wid):
 q=wq.get(wid);aid=anchor_id.get(gid);z=byw.get(q) if q is not None else None
 d={'glimpse_id':gid,'wise_id':wid,'share36':np.nan,'share45':np.nan,'proxy_assessment_status':'blend_unassessed','proxy_unassessed_reason':'missing_wise_inventory_or_anchor_archive_mapping'}
 if z is None or aid is None:return d
 idx=np.flatnonzero(z.designation.astype(str).to_numpy()==aid)
 if len(idx)!=1:
  d['proxy_unassessed_reason']='nominated_archive_source_not_unique_within_wise_5arcsec';return d
 row=int(idx[0]);d['nominated_archive_source_in_wise_neighborhood']=True
 for band in ['36','45']:
  fc,ec,sc='f3_6','df3_6','sqf_3_6'
  if band=='45':fc,ec,sc='f4_5','df4_5','sqf_4_5'
  f=num(z[fc]);e=num(z[ec]);flags=num(z[sc]);sat=np.isfinite(flags)&((np.nan_to_num(flags,nan=0).astype(np.int64)&((1<<18)|(1<<19)))!=0);valid=np.isfinite(f)&(f>0)&np.isfinite(e)&(e>=0)&~sat
  total=float(np.sum(f[valid]));ok=bool(valid.all() and valid[row] and total>0);share=float(f[row]/total) if ok else np.nan
  d['share'+band]=share;d['archive_neighbor_count'+band]=len(z);d['archive_valid_flux_count'+band]=int(valid.sum());d['archive_flux_complete'+band]=bool(valid.all());d['anchor_archive_flux'+band]=float(f[row]) if valid[row] else np.nan;d['archive_flux_sum'+band]=total;d['strict_sqf0_neighbor_count'+band]=int((valid&(flags==0)).sum())
 assess=all(np.isfinite(d.get('share'+b,np.nan)) for b in ['36','45'])
 if assess:d['proxy_assessment_status']='assessed_both_bands';d['proxy_unassessed_reason']=''
 return d
proxy_cache={}
def assess_pair(gid,wid):
 key=(str(gid),str(wid))
 if key not in proxy_cache:proxy_cache[key]=proxy(*key)
 return proxy_cache[key]
real_count=pd.read_parquet(O/'hub_comparable_real_triplets_by_shift.parquet');ctrl_count=pd.read_parquet(O/'hub_shifted_control_triplets.parquet');real_pos=pd.read_parquet(O/'hub_position_only_real_hubs_by_shift.parquet');ctrl_pos=pd.read_parquet(O/'hub_position_only_shifted_hubs.parquet')
for frame in [real_count,ctrl_count,real_pos,ctrl_pos]:frame.rename(columns={'other_u':'ukidss_id','other_w':'wise_id'},inplace=True)
def matched_uw(frame,gate):
 key=uwbase if gate=='base' else uwpos
 keep=[(str(u),str(ww)) in key for u,ww in zip(frame.ukidss_id,frame.wise_id)]
 return frame.loc[keep].copy()
# Select A and C from blend-count-veto hubs; select B and D from position-only hubs then proxy.
alltrip=[]; rows=[]
for run in sorted(set(real_pos.control_run)&set(ctrl_pos.control_run)):
 realC=real_count[real_count.control_run.eq(run)].copy();ctrlC=ctrl_count[ctrl_count.control_run.eq(run)].copy()
 realP=real_pos[real_pos.control_run.eq(run)].copy();ctrlP=ctrl_pos[ctrl_pos.control_run.eq(run)].copy()
 groups={'A':(matched_uw(realC,'base'),matched_uw(ctrlC,'base')),'B':(matched_uw(realP,'pos'),matched_uw(ctrlP,'pos')),'C':(realC,ctrlC),'D':(realP,ctrlP)}
 for cell,(re,co) in groups.items():
  for side,frame in [('real',re),('control',co)]:
   q=frame.copy().reset_index(drop=True);q['cell']=cell;q['side']=side;q['run']=run
   if cell in ['B','D']:
    prs=[assess_pair(str(x.g),str(x.wise_id)) for x in q.itertuples()]
    pp=pd.DataFrame(prs,index=q.index);q=q.join(pp.drop(columns=['glimpse_id','wise_id'],errors='ignore'))
    q['proxy_pass50']=q.proxy_assessment_status.eq('assessed_both_bands')&q.share36.ge(.5)&q.share45.ge(.5)
    for t in (70,80,90):q[f'proxy_pass{t}']=q.proxy_assessment_status.eq('assessed_both_bands')&q.share36.ge(t/100)&q.share45.ge(t/100)
   else:q['proxy_assessment_status']='not_applicable'
   alltrip.append(q)
# G-source bins matching the main comparison tables.
props=g.copy();props['designation']=props.designation.astype(str)
props['brightness_bin']=pd.cut(pd.to_numeric(props.mag3_6,errors='coerce'),[-np.inf,10,13,16,np.inf],labels=['<=10','10-13','13-16','>16'])
for col,label in [('dens_3_6','crowding_bin'),('sky_3_6','background_bin')]:
 v=pd.to_numeric(props[col],errors='coerce');qq=v.quantile([1/3,2/3]).to_list();props[label]=pd.cut(v,[-np.inf,*qq,np.inf],labels=['low','mid','high'],duplicates='drop')
props['available_bands']=(pd.to_numeric(props.f3_6,errors='coerce').notna().astype(int)+2*pd.to_numeric(props.f4_5,errors='coerce').notna().astype(int)).map({0:'neither',1:'3.6_only',2:'4.5_only',3:'both'});pidx=props.set_index('designation')
trips=pd.concat(alltrip,ignore_index=True) if alltrip else pd.DataFrame();trips.to_parquet(O/'A_D_triplet_shift_control_records.parquet',index=False)
# Counts and rates are aggregated separately per shift and then summarized over six shifts.
for (cell,run),grp in trips.groupby(['cell','run']):
 real=grp[grp.side.eq('real')];ctrl=grp[grp.side.eq('control')]
 for dim in ['all','crowding_bin','brightness_bin','background_bin','available_bands','proxy_assessment_status']:
  def strat(f):
   if dim=='all':return pd.Series(['all']*len(f),index=f.index)
   if dim=='proxy_assessment_status':return f[dim].fillna('blend_unassessed').astype(str)
   return f.g.astype(str).map(pidx[dim]).astype('string').fillna('missing').astype(str)
  a=strat(real);b=strat(ctrl);levels=sorted(set(a)|set(b))
  for val in levels:
   x=real[a.eq(val)];y=ctrl[b.eq(val)]
   if dim=='proxy_assessment_status' and cell not in ['B','D']:continue
   if cell in ['B','D']:
    accepted_real=x.get('proxy_pass80',pd.Series(False,index=x.index)).fillna(False);accepted_ctrl=y.get('proxy_pass80',pd.Series(False,index=y.index)).fillna(False)
    nr=int(accepted_real.sum());nc=int(accepted_ctrl.sum());ur=int(x.proxy_assessment_status.ne('assessed_both_bands').sum());uc=int(y.proxy_assessment_status.ne('assessed_both_bands').sum())
    row={'cell':cell,'run':run,'stratification':dim,'stratum':val,'real_hubs_pre_proxy':len(x),'control_hubs_pre_proxy':len(y),'real_proxy_unassessed':ur,'control_proxy_unassessed':uc,'real_accepted':nr,'control_accepted':nc,'control_over_real_accepted':nc/nr if nr else np.nan}
   else:
    nr=len(x);nc=len(y);row={'cell':cell,'run':run,'stratification':dim,'stratum':val,'real_hubs_pre_proxy':nr,'control_hubs_pre_proxy':nc,'real_proxy_unassessed':0,'control_proxy_unassessed':0,'real_accepted':nr,'control_accepted':nc,'control_over_real_accepted':nc/nr if nr else np.nan}
   rows.append(row)
out=pd.DataFrame(rows);out.to_csv(O/'A_D_triplet_shift_control_runs.csv',index=False)
summary=out.groupby(['cell','stratification','stratum'],dropna=False).agg(shifts=('run','nunique'),mean_control_over_real=('control_over_real_accepted','mean'),sd_across_shifts=('control_over_real_accepted','std'),min_control_over_real=('control_over_real_accepted','min'),max_control_over_real=('control_over_real_accepted','max'),mean_real_accepted=('real_accepted','mean'),mean_control_accepted=('control_accepted','mean'),mean_control_unassessed=('control_proxy_unassessed','mean')).reset_index();summary.to_csv(O/'A_D_triplet_shift_control_summary.csv',index=False)
print(summary[summary.stratification.eq('all')].to_string(index=False));print('A-D shifted triplet records',len(trips),'pairs assessed',len(proxy_cache))
