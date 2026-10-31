#!/usr/bin/env python3
"""Versioned full selected-inventory classification; no catalogue downloads."""
from pathlib import Path
import argparse, hashlib, json, platform, sys, time
from collections import Counter
import pandas as pd
from yso_classifier import (number, good_error, derive_phase2, g09_phase1,
                            g09_phase2, kl14, wise_quality, mag, color)
RUN=Path(__file__).resolve().parents[1]; ROOT=RUN.parents[1]
MATCH=ROOT/'Runs/2026-10-22_g3_matching_policy_validation_v1'
X=MATCH/'crossmatch'; OUT=RUN/'outputs'; OUT.mkdir(exist_ok=True)
Y={'Class I':1,'Class I*':1,'Class I recovered':1,'Class II':2,'Class II TD':2}
CONT={'SFG','AGN','shock','PAH_aperture','AGB_CBe'}
VARIANTS=['primary','g_precedence','held_native','held_glimpse','global_agb','ext_RCW49','ext_l42']

def sid(x):
    if x is None or pd.isna(x): return None
    if isinstance(x,(int,float)): return str(int(x))
    s=str(x).strip();return s if s and s not in {'null','nan','None','0','-999999999'} else None

def val(x):
    n=number(x)
    return None if n is None or n<=-99 else n

def phot(row,bands,errors):
    return {'mag':{k:val(row.get(v)) for k,v in bands.items()},'error':{k:val(row.get(v)) for k,v in errors.items()}}

def glimpse_record(r):
    g=phot(r,{b:'mag'+b.replace('.','_') for b in ['3.6','4.5','5.8','8.0']},{'3.6':'d3_6m','4.5':'d4_5m','5.8':'d5_8m','8.0':'d8_0m'})
    g['status']={}
    for b in g['mag']:
        flag=number(r.get('sqf_'+b.replace('.','_')))
        if flag is None:g['status'][b]='invalid'
        elif int(flag)&((1<<18)|(1<<19)):g['status'][b]='saturated'
    tm=phot(r,{'j':'mag_j','h':'mag_h','ks':'mag_ks'},{'j':'dj_m','h':'dh_m','ks':'dks_m'})
    tm['status']={}
    for b in ['j','h','ks']:
        flag=number(r.get('sqf_'+b))
        if flag is None:tm['status'][b]='invalid'
        elif int(flag)&((1<<2)|(1<<3)|(1<<8)|(1<<19)):tm['status'][b]='invalid'
    ok=sid(r.get('tmass_designation')) is not None and sid(r.get('tmass_cntr')) is not None
    return g,tm,ok

def wise_record(r):
    bands=['w1','w2','w3','w4'];w=phot(r,{b:b+'mpro' for b in bands},{b:b+'sigmpro' for b in bands})
    w.update(snr={b:val(r.get(b+'snr')) for b in bands},rchi2={b:val(r.get(b+'rchi2')) for b in bands},status={})
    flags=str(r.get('ph_qual') or '')
    for i,b in enumerate(bands):
        if i>=len(flags) or flags[i] not in 'ABC':w['status'][b]='upper_limit' if i<len(flags) and flags[i]=='U' else 'invalid'
        if (number(r.get(b+'sat')) or 0)>0:w['status'][b]='saturated'
    tm=phot(r,{'j':'j_m_2mass','h':'h_m_2mass','ks':'k_m_2mass'},{'j':'j_msig_2mass','h':'h_msig_2mass','ks':'k_msig_2mass'})
    ok=sid(r.get('tmass_key')) is not None and number(r.get('n_2mass'))==1
    return w,tm,ok

def native():
    rows=[];funnel={}
    for survey,file in [('GLIMPSE I','glimpse'),('AllWISE','allwise')]:
        d=pd.read_parquet(X/f'unique_survey_detections/{file}.parquet')
        if d.designation.duplicated().any():raise ValueError('Duplicate native ID')
        counter=Counter()
        for i,r in enumerate(d.to_dict('records')):
            base={'survey':survey,'source_id':str(r['designation']),'metadata_conflict':bool(r.get('_source_metadata_conflict',False))}
            if file=='glimpse':
                g,tm,ok=glimpse_record(r);p1=g09_phase1(g);out={};pre={}
                for norm in ['I05_average','I05_RCW49','I05_l42']:
                    pre[norm]=derive_phase2(tm,g,norm) if ok else {}
                    p2=g09_phase2(pre[norm],tm,g,identity_ok=ok)
                    lab=p1['label'] or p2['label']
                    non=(p1['eligibility']=='eligible' and p1['label'] is None) or p2['eligibility']=='eligible_no_yso_rule'
                    out[norm]=(lab or ('eligible_non_excess' if non else 'unclassified'),p2)
                label,p2=out['I05_average'];counter['P1:'+p1['eligibility']]+=1;counter['P2:'+p2['eligibility']]+=1
                base.update(label=label,label_RCW49=out['I05_RCW49'][0],label_l42=out['I05_l42'][0],
                            route='G09_P1' if p1['label'] else ('G09_P2' if p2['label'] else 'no_selection'),
                            p1_eligible=p1['eligibility']=='eligible',p2_eligible=p2['eligibility'] in ['eligible','eligible_no_yso_rule','brightness_limit_failed'],
                            agb_diagnostic=None,agb_assessed=False,
                            branch_json=json.dumps({'P1':p1,'P2':p2,'dereddening':pre['I05_average'],'twomass_identity':ok},allow_nan=False))
            else:
                w,tm,ok=wise_record(r);res=kl14(w,tm,identity_ok=ok);q=wise_quality(w)
                assessed=q['w1'] and q['w2'];agb=None
                if assessed:
                    a=mag(w,'w1','');c=color(w,'w1','w2','');c34=color(w,'w3','w4','')
                    agb=bool(a<(-10/3)*c+9 or a<(6/7)*c+5.5 or (q['w3'] and q['w4'] and c34 is not None and c34<1.9 and c<c34-.45))
                lab=res['label'] or ('eligible_non_excess' if q['w1'] and q['w2'] and q['w3'] else 'unclassified')
                base.update(label=lab,label_RCW49=lab,label_l42=lab,route=res.get('route','KL14'),p1_eligible=False,p2_eligible=False,
                            agb_diagnostic=agb,agb_assessed=assessed,
                            branch_json=json.dumps({'KL14':res,'twomass_identity':ok,'band_status':w['status'],'cc_flags':r.get('cc_flags')},allow_nan=False))
                counter['KL14:'+res['eligibility']]+=1;counter['saturated_any']+=any(v=='saturated' for v in w['status'].values())
            if base['metadata_conflict']:
                base.update(label='invalid_metadata',label_RCW49='invalid_metadata',label_l42='invalid_metadata')
            rows.append(base);counter['label:'+base['label']]+=1
            if (i+1)%50000==0:print('Native',survey,i+1,flush=True)
        funnel[survey]=dict(counter)
    result=pd.DataFrame(rows);result.to_parquet(OUT/'native_classifications.parquet',index=False)
    (OUT/'branch_funnel.json').write_text(json.dumps(funnel,indent=2));return result

def combine(labels,precedence=False):
    """Labels ordered G then W. No selection is evidence, not proof of non-YSO."""
    labels=[x for x in labels if x!='unclassified']
    if not labels:return 'unclassified'
    if 'invalid_metadata' in labels:return 'invalid_metadata'
    ys=[x for x in labels if x in Y]
    if precedence:return labels[0]
    if ys and any(x in CONT for x in labels):return 'classification_conflict_yso_vs_contaminant'
    if ys and 'eligible_non_excess' in labels:return 'discordant_selection'
    if len({Y[x] for x in ys})>1:return 'classification_conflict_class'
    if ys:return ys[0]
    if len(set(labels))>1:return 'branch_disagreement'
    return labels[0]

def clump_stats(entity_labels,links,parents):
    z=links.merge(entity_labels[['entity_id','label','count_eligible']],on='entity_id',validate='many_to_one')
    z['I']=z['count_eligible']&z.label.map(Y).eq(1);z['II']=z['count_eligible']&z.label.map(Y).eq(2)
    z['classified']=z['count_eligible']&z.label.isin(set(Y)|CONT|{'eligible_non_excess'})
    z['excluded_or_unclassified']=~z['classified']
    a=z.groupby('clump_id')[['I','II','classified','excluded_or_unclassified']].sum().reindex(parents,fill_value=0)
    a=a.rename(columns={'I':'N_I','II':'N_II','classified':'N_classified','excluded_or_unclassified':'N_excluded_or_unclassified'})
    n=a.N_I+a.N_II;a['N_YSO']=n;a['mean_class']=(a.N_I+2*a.N_II)/n.where(n>0)
    a['binary_class']=pd.Series(pd.NA,index=a.index,dtype='Int64');m=n>0;a.loc[m,'binary_class']=(a.loc[m,'mean_class']>1.5).astype(int)
    a['delta_YSO']=n/a.N_classified.where(a.N_classified>0)
    return a.reset_index()

def cell_run(cell,native_df,assoc,parents):
    ledger=pd.read_parquet(MATCH/f'four_way/cell_{cell}_detection_accounting.parquet')
    if ledger.duplicated(['survey','source_id']).any():raise ValueError('Duplicate ledger ID')
    ledger['source_id']=ledger.source_id.astype(str)
    ledger['entity_id']=ledger.group_id.fillna(ledger.survey+':'+ledger.source_id)
    # Held groups are not merged: entity IDs remain native for counting scenarios.
    held=ledger.terminal_status.eq('held_unresolved');ledger.loc[held,'entity_id']=ledger.loc[held,'survey']+':'+ledger.loc[held,'source_id']
    links=assoc.merge(ledger[['survey','source_id','entity_id']],on=['survey','source_id'],how='left',validate='many_to_one')
    if links.entity_id.isna().any():raise ValueError('Association has no ledger detection')
    links=links[['entity_id','clump_id']].drop_duplicates()
    links.to_parquet(OUT/f'cell_{cell}_entity_clump_links.parquet',index=False)
    phot=ledger.merge(native_df,on=['survey','source_id'],how='inner',validate='one_to_one').sort_values('survey',ascending=False)
    entities=[];held_with_g=set(ledger.loc[held&ledger.survey.eq('GLIMPSE I'),'group_id'])
    for eid,group in phot.groupby('entity_id',sort=False):
        # Explicit G priority only in the named sensitivity variant.
        group=group.assign(order=group.survey.map({'GLIMPSE I':0,'AllWISE':1})).sort_values('order')
        labs=group.label.tolist();st=group.terminal_status.iloc[0]
        uncertain=st=='held_unresolved' or (st=='unmatched_under_policy' and group.has_in_radius_candidate.any())
        row={'entity_id':eid,'terminal_status':st,'group_id':group.group_id.iloc[0],
             'native_ids_json':json.dumps(dict(zip(group.survey,group.source_id))),
             'uncertain_count_identity':bool(uncertain),'label':combine(labs),
             'count_eligible':not uncertain,'g_precedence':combine(labs,True),
             'ext_RCW49':combine(group.label_RCW49.tolist()),'ext_l42':combine(group.label_l42.tolist())}
        row['held_glimpse_eligible']=not uncertain
        if st=='held_unresolved':
            row['held_glimpse_eligible']=bool('GLIMPSE I' in group.survey.values or group.group_id.iloc[0] not in held_with_g)
        wg=group[group.survey.eq('AllWISE')];gg=group[group.survey.eq('GLIMPSE I')]
        diag=bool(len(wg) and wg.agb_assessed.iloc[0] and wg.agb_diagnostic.iloc[0])
        row['global_agb']= 'AGB_CBe' if len(wg) and len(gg) and diag and row['label'] in Y else row['label']
        row['cross_survey_agb_flag']=bool(len(wg) and len(gg) and diag)
        entities.append(row)
    e=pd.DataFrame(entities)
    # UKIDSS-only entities have no prescribed classifier; keep them explicitly.
    all_entities=ledger[['entity_id','terminal_status']].drop_duplicates('entity_id')
    e=all_entities.merge(e.drop(columns='terminal_status'),on='entity_id',how='left',validate='one_to_one')
    for c in ['label','g_precedence','ext_RCW49','ext_l42','global_agb']:e[c]=e[c].fillna('unclassified')
    for c in ['count_eligible','held_glimpse_eligible','cross_survey_agb_flag']:e[c]=e[c].fillna(False).astype(bool)
    # Audit accepted memberships before collapsing links: union is explicitly chosen.
    original=assoc.merge(ledger[['survey','source_id','entity_id','terminal_status']],on=['survey','source_id'],validate='many_to_one')
    sets=original[original.terminal_status.isin(['accepted_pair','accepted_multi'])].groupby(['entity_id','survey']).clump_id.agg(frozenset)
    disagree=sets.groupby(level=0).agg(lambda xs:len(set(xs))>1)
    e['boundary_disagreement']=e.entity_id.map(disagree).fillna(False)
    e.to_parquet(OUT/f'cell_{cell}_entities.parquet',index=False)
    receipt={'detections':len(ledger),'entities':len(e),'links':len(links),'boundary_disagreement_entities':int(e.boundary_disagreement.sum()),'variants':{}}
    ref=None
    for variant in VARIANTS:
        v=e[['entity_id','label','count_eligible']].copy()
        if variant in ['g_precedence','ext_RCW49','ext_l42','global_agb']:v['label']=e[variant]
        if variant=='held_native':v['count_eligible']=True
        if variant=='held_glimpse':v['count_eligible']=e.held_glimpse_eligible
        table=clump_stats(v,links,parents)
        table.to_csv(OUT/f'cell_{cell}_{variant}_clumps.csv',index=False)
        counts={'labelled_clumps':int(table.mean_class.notna().sum()),'class_0':int(table.binary_class.eq(0).sum()),'class_1':int(table.binary_class.eq(1).sum()),'YSO_links':int(table.N_YSO.sum())}
        if ref is None:ref=table
        else:
            both=ref.binary_class.notna()&table.binary_class.notna()
            counts.update(common_labelled_clumps=int(both.sum()),binary_flips_on_common=int((ref.loc[both,'binary_class']!=table.loc[both,'binary_class']).sum()),label_availability_changes=int((ref.binary_class.isna()!=table.binary_class.isna()).sum()))
        receipt['variants'][variant]=counts
    ledger=ledger.merge(e[['entity_id','label','count_eligible']],on='entity_id',validate='many_to_one')
    assert len(ledger)==2377666 and not ledger.duplicated(['survey','source_id']).any()
    ledger.to_parquet(OUT/f'cell_{cell}_detection_labels.parquet',index=False)
    print('Completed cell',cell,receipt,flush=True);return receipt

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse-native',action='store_true');p.add_argument('--cells',default='ABCD');args=p.parse_args()
    n=pd.read_parquet(OUT/'native_classifications.parquet') if args.reuse_native else native()
    assoc=pd.read_parquet(X/'source_clump_associations.parquet')
    assoc['source_id']=assoc.designation
    u=assoc.survey.eq('UKIDSS GPS DR8');assoc.loc[u,'source_id']=assoc.loc[u,'sourceID'].astype('int64').astype(str)
    assoc=assoc[['survey','source_id','clump_id']].drop_duplicates();assoc['clump_id']=assoc.clump_id.astype(str)
    parentpath=ROOT/'Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv'
    parent=pd.read_csv(parentpath,dtype={'clump_id':str});parents=pd.Index(parent.clump_id.astype(str),name='clump_id')
    assert len(parents)==17596 and parents.is_unique
    results={c:cell_run(c,n,assoc,parents) for c in args.cells}
    paths=list((RUN/'scripts').glob('*.py'))+list((RUN/'tests').glob('*.py'))+[RUN/'config.json',ROOT/'Policies/yso_classification_policy_v2.md',parentpath,X/'source_clump_associations.parquet']+list((X/'unique_survey_detections').glob('*.parquet'))+[MATCH/f'four_way/cell_{c}_detection_accounting.parquet' for c in args.cells]
    (OUT/'provenance.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'files':{str(p.relative_to(ROOT)):digest(p) for p in paths}},indent=2))
    (OUT/'run_summary.json').write_text(json.dumps({'status':'execution_complete_scientific_validation_pending_Week_6','cells':results},indent=2))
    print('EXECUTION COMPLETE; Week 6 scientific review pending',flush=True)
if __name__=='__main__':main()
