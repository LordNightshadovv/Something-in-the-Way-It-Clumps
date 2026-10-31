"""Actual native-detection overlays. Uses saved labels, no classification rerun."""
from pathlib import Path
import json, math, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'Runs/2026-10-25_yso_classification_v2'
sys.path.insert(0,str(RUN/'scripts'))
from run_pipeline import glimpse_record, wise_record
OUT=Path(__file__).resolve().parent/'actual_sources'
OUT.mkdir(exist_ok=True)
STATS={}

def load():
    native=pd.read_parquet(RUN/'outputs/native_classifications.parquet')
    rawroot=ROOT/'Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/unique_survey_detections'
    tables={}
    for survey,file in [('GLIMPSE I','glimpse'),('AllWISE','allwise')]:
        raw=pd.read_parquet(rawroot/f'{file}.parquet').set_index('designation')
        rows=[]
        for r in native[native.survey.eq(survey)].to_dict('records'):
            if r['metadata_conflict']:continue
            b=json.loads(r['branch_json']);sid=r['source_id']
            if survey=='AllWISE':
                k=b['KL14'];q=k['quality']
                if not(q['w1'] and q['w2']):continue
                m=k['measurements'];w,_,_=wise_record(raw.loc[sid].to_dict())
                rows.append(dict(source_id=sid,label=r['label'],x=m['c23'],y=m['c12'],w1=w['mag']['w1'],w3_ok=q['w3']))
            elif r['p2_eligible']:
                d=b['dereddening'];g,t,_=glimpse_record(raw.loc[sid].to_dict())
                s1=math.hypot(g['error']['3.6'],g['error']['4.5']);s2=math.hypot(t['error']['ks'],g['error']['3.6'])
                rows.append(dict(source_id=sid,label=r['label'],x=d['X']-s1,y=d['Y']-s2,a0=d['a0'],h=t['mag']['h']-t['mag']['ks'],j=(t['mag']['j']-t['mag']['h']) if d['dereddening_route'].startswith('JHK') else np.nan,irac=g['mag']['3.6']-g['mag']['4.5'],locus_route=d['dereddening_route']))
        tables[file]=pd.DataFrame(rows)
    return tables

COLORS=[('Other / no selection','#606978',['eligible_non_excess','unclassified']),('Contaminant flag','#937393',['SFG','AGN','AGB_CBe','shock','PAH_aperture']),('Class II','#0072B2',['Class II','Class II TD']),('Class I','#C65316',['Class I','Class I*','Class I recovered'])]
def scatter(ax,d,x,y,key):
    xlim=ax.get_xlim();ylim=ax.get_ylim()
    d=d[np.isfinite(d[x]) & np.isfinite(d[y])].copy()
    inside=d[x].between(min(xlim),max(xlim))&d[y].between(min(ylim),max(ylim))
    STATS[key]={'eligible_plotted_population':len(d),'within_axes':int(inside.sum()),'outside_axes':int((~inside).sum()),'labels':d.label.value_counts().to_dict()}
    d.assign(within_axes=inside).to_csv(OUT/f'{key}_points.csv',index=False)
    for title,color,labels in COLORS:
        sub=d[d.label.isin(labels)]
        yso=title.startswith('Class')
        ax.scatter(sub[x],sub[y],s=13 if yso else 5,c=color,alpha=.75 if yso else .14,edgecolors='white' if yso else 'none',linewidths=.15,rasterized=True,zorder=4 if yso else 2,label=f'{title} (n={len(sub):,})')
    ax.set_xlim(xlim);ax.set_ylim(ylim)
    ax.legend(fontsize=7.5,loc='upper left',framealpha=.94)
    ax.text(.99,.015,f'{int(inside.sum()):,} in view / {len(d):,} eligible',transform=ax.transAxes,ha='right',fontsize=8,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'),zorder=10)

def overlay(fig,name,tables):
    # Remove teaching-region labels and synthetic points/arrows; retain equations as boundaries.
    for ax in fig.axes:
        for txt in list(ax.texts):txt.remove()
        for col in list(ax.collections):
            if name=='03_g09_reference_loci':col.remove()
        for line in ax.lines:line.set_alpha(.75)
    w=tables['allwise'];g=tables['glimpse']
    if name=='01_wise_color_regions':scatter(fig.axes[0],w[w.w3_ok],'x','y',name)
    elif name=='02_g09_phase2_regions':scatter(fig.axes[0],g[g.a0<14.5],'x','y',name)
    elif name=='03_g09_reference_loci':
        scatter(fig.axes[0],g[g.locus_route.str.startswith('JHK')],'h','j',name+'_JHK')
        scatter(fig.axes[1],g[g.locus_route.str.startswith('HK_IRAC')],'irac','h',name+'_noJ')
    else:scatter(fig.axes[0],w,'y','w1',name)
    for txt in list(fig.texts):txt.remove()
    fig.subplots_adjust(bottom=.24)
    note='Actual unique native detections; colors = saved native labels, before A–D reconciliation. No sampling.\nAxes show the rule-focused range; out-of-view counts and all plotted data are supplied in CSV.'
    if name=='01_wise_color_regions':note+='\nW1/W2/W3 quality required. Shading shows color tests only; contaminant/brightness gates still apply.'
    elif name=='02_g09_phase2_regions':note+='\nPhase 2 eligible, corrected [3.6] < 14.5; axes subtract measured-color errors. No full extinction-error propagation.'
    elif name=='03_g09_reference_loci':note+='\nObserved colors, not dereddened points. Separate with-J / no-J routes; lines are adopted intrinsic reference loci.'
    else:note+='\nW1/W2 quality required. Shading shows only the two brightness vetoes; the W3/W4 veto is not shown.'
    fig.text(.08,.04,note,fontsize=8.5)
    (OUT/'counts.json').write_text(json.dumps(STATS,indent=2)+'\n')

# Optional post-reconciliation paper export. Preserve the native-only mode above.
_native_load=load
_native_overlay=overlay
CACHE=None
CELL=None

def load():
    global CACHE,CELL,OUT
    if CACHE is None:CACHE=_native_load()
    if '--cell' not in sys.argv:return CACHE
    CELL=sys.argv[sys.argv.index('--cell')+1]
    OUT=Path(__file__).resolve().parent/'by_cell'/CELL;OUT.mkdir(parents=True,exist_ok=True)
    ledger=pd.read_parquet(RUN/f'outputs/cell_{CELL}_detection_labels.parquet',columns=['survey','source_id','entity_id','label','count_eligible'])
    result={}
    for name,survey in [('glimpse','GLIMPSE I'),('allwise','AllWISE')]:
        d=CACHE[name].rename(columns={'label':'native_label'}).merge(ledger[ledger.survey.eq(survey)],on='source_id',validate='one_to_one')
        d=d[d.count_eligible & ~d.label.str.contains('conflict|discordant|disagreement|withheld|invalid',regex=True)].copy()
        assert d.entity_id.is_unique, 'Multiple same-survey members per plotted entity'
        result[name]=d
    STATS.clear()
    return result

def overlay(fig,name,tables):
    _native_overlay(fig,name,tables)
    for t in list(fig.texts):t.remove()
    for ax in fig.axes:
        for t in list(ax.texts):t.remove()
    fig.subplots_adjust(bottom=.16)
    if CELL:
        fig.suptitle('Configuration '+CELL,fontsize=10,y=1.02,color='#555555')
