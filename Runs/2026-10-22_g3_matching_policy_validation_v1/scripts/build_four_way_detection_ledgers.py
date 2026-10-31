#!/usr/bin/env python3
"""Build exhaustive per-cell terminal accounting while retaining candidate flags."""
from pathlib import Path
import hashlib
from collections import defaultdict,Counter
import numpy as np,pandas as pd
RUN=Path(__file__).resolve().parents[1];X=RUN/'crossmatch';O=RUN/'four_way'
pairfile={'GU':'glimpse__ukidss.parquet','GW':'glimpse__allwise.parquet','UW':'ukidss__allwise.parquet'}
radii={'GU':1.0,'GW':2.0,'UW':1.2}
trips={c:pd.read_parquet(O/f'cell_{c}_triplets.parquet') for c in 'ABCD'}
proxies=pd.read_parquet(RUN/'archive/proxy_assessments.parquet').set_index(['glimpse_id','wise_id'])
all_dets={s:pd.read_parquet(X/f'unique_survey_detections/{f}.parquet') for s,f in [('GLIMPSE I','glimpse'),('UKIDSS GPS DR8','ukidss'),('AllWISE','allwise')]}
keycols={'GU':('GLIMPSE I','designation','UKIDSS GPS DR8','sourceID'),'GW':('GLIMPSE I','designation','AllWISE','designation'),'UW':('UKIDSS GPS DR8','sourceID','AllWISE','designation')}
def position_gate(d):
 l=d.left_source_id.astype(str);r=d.right_source_id.astype(str);ld=l.value_counts();rd=r.value_counts()
 return d.mutual_nearest.fillna(False)&l.map(ld).eq(1)&r.map(rd).eq(1)&~d.left_candidate_only_outside_ellipse.fillna(False)&~d.right_candidate_only_outside_ellipse.fillna(False)
trip_sets={}
for c,d in trips.items():trip_sets[c]=set(zip(d.glimpse_id.astype(str),d.ukidss_id.astype(str),d.wise_id.astype(str)))
for cell in 'ABCD':
 edges={};candcounts=defaultdict(Counter);blendflags=defaultdict(bool);proxyflags=defaultdict(Counter)
 for code,file in pairfile.items():
  d=pd.read_parquet(X/f'pairwise_match_candidates/{file}');sub=d[d.separation_arcsec<=radii[code]].copy();pos=position_gate(sub);base=pos&~sub.possible_blend.fillna(False)
  if code=='GU':gate=pos
  elif code=='GW':
   if cell in ['A','C']:gate=base
   else:
    left=sub.left_source_id.astype(str);right=sub.right_source_id.astype(str);pmap=proxies.reset_index();pmap.glimpse_id=pmap.glimpse_id.astype(str);pmap.wise_id=pmap.wise_id.astype(str);pmap=pmap.set_index(['glimpse_id','wise_id']);
    def clean(row):
     try:z=pmap.loc[(str(row.left_source_id),str(row.right_source_id))];return z.proxy_assessment_status=='assessed_both_bands' and z.share36>=.8 and z.share45>=.8
     except:return False
    gate=pos&sub.apply(clean,axis=1); 
    for row in sub.itertuples():
     k=(('GLIMPSE I',str(row.left_source_id)),('AllWISE',str(row.right_source_id)))
     try:z=pmap.loc[(str(row.left_source_id),str(row.right_source_id))];status=z.proxy_assessment_status
     except:status='blend_unassessed'
     if status!='assessed_both_bands':proxyflags[k[0]][code]+=1;proxyflags[k[1]][code]+=1
  else:
   gate=base
  for row in sub.itertuples():
   l=('GLIMPSE I',str(row.left_source_id)) if code!='UW' else ('UKIDSS GPS DR8',str(row.left_source_id));r=('AllWISE',str(row.right_source_id)) if code!='GU' else ('UKIDSS GPS DR8',str(row.right_source_id))
   for node in (l,r):
    candcounts[node][code]+=1
    if bool(row.possible_blend) if pd.notna(row.possible_blend) else False:blendflags[node]=True
  allowed=sub.loc[gate,['left_source_id','right_source_id']]
  edges[code]=set((str(x.left_source_id),str(x.right_source_id)) for x in allowed.itertuples())
 # U-W is diagnostic in hub cells: preserve stand-alone baseline edges, but do not connect hub members through it.
 if cell in ['C','D']:
  linked_u={u for g,u in edges['GU']};linked_w={w for g,w in edges['GW']}
  edges['UW']={(u,w) for u,w in edges['UW'] if u not in linked_u and w not in linked_w}
 # For B, clean nominated proxy plus positional U-W gate can complete an accepted triplet even where U-W count veto fires.
 if cell=='B':
  for g,u,w in trip_sets[cell]:edges['UW'].add((u,w))
 adj=defaultdict(set);incidence=Counter()
 def add(x,y):adj[x].add(y);adj[y].add(x);incidence[x]+=1;incidence[y]+=1
 for g,u in edges['GU']:add(('GLIMPSE I',g),('UKIDSS GPS DR8',u))
 for g,w in edges['GW']:add(('GLIMPSE I',g),('AllWISE',w))
 for u,w in edges['UW']:add(('UKIDSS GPS DR8',u),('AllWISE',w))
 # Hub cells accept same-anchor G-U/G-W directly; all already connected above.
 seen=set();component={};status={};members={}
 for start in adj:
  if start in seen:continue
  stack=[start];seen.add(start);nodes=[]
  while stack:
   q=stack.pop();nodes.append(q)
   for z in adj[q]:
    if z not in seen:seen.add(z);stack.append(z)
  surveys=[q[0] for q in nodes];ids={s:i for s,i in nodes};tri=(ids.get('GLIMPSE I'),ids.get('UKIDSS GPS DR8'),ids.get('AllWISE'))
  valid_multi=len(nodes)==3 and len(set(surveys))==3 and tri in trip_sets[cell]
  st='accepted_multi' if valid_multi else ('accepted_pair' if len(nodes)==2 and len(set(surveys))==2 else 'held_unresolved')
  group_id=f'{cell}_'+hashlib.sha1('|'.join(sorted(f'{s}:{i}' for s,i in nodes)).encode()).hexdigest()[:16]
  for q in nodes:component[q]=group_id;status[q]=st;members[q]=len(nodes)
 records=[]
 for survey,df in all_dets.items():
  sid='designation' if survey!='UKIDSS GPS DR8' else 'sourceID'
  for i,x in enumerate(df[sid].astype(str)):
   node=(survey,x);st=status.get(node,'unmatched_under_policy')
   reasons=candcounts[node]
   records.append({'survey':survey,'source_id':x,'terminal_status':st,'group_id':component.get(node),'group_size':members.get(node,1),'accepted_pair_incident_count':int(incidence.get(node,0)),'GU_candidate_count_within_radius':int(reasons['GU']),'GW_candidate_count_within_radius':int(reasons['GW']),'UW_candidate_count_within_radius':int(reasons['UW']),'has_in_radius_candidate':bool(sum(reasons.values())>0),'possible_blend_flag_on_any_candidate':bool(blendflags[node]),'proxy_unassessed_GW_candidate_count':int(proxyflags[node]['GW'])})
 out=pd.DataFrame(records);out.to_parquet(O/f'cell_{cell}_detection_accounting.parquet',index=False)
 counts=out.terminal_status.value_counts().to_dict();
 if len(out)!=sum(len(x) for x in all_dets.values()) or out.duplicated(['survey','source_id']).any():raise RuntimeError(f'{cell}: nonexhaustive or duplicate detection ledger')
 pd.DataFrame([{'cell':cell,'terminal_status':k,'detections':v} for k,v in counts.items()]).to_csv(O/f'cell_{cell}_detection_accounting_summary.csv',index=False)
 print(cell,len(out),counts)
