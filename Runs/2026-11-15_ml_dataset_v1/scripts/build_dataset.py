#!/usr/bin/env python3
"""Build the versioned, leakage-aware Hi-GAL parent-clump ML assembly."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ELIA = ROOT / 'Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv'
PARENT = ROOT / 'Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv'
LABEL_DIR = ROOT / 'Runs/2026-11-10_presence_label_v3/outputs'
OUT = ROOT / 'Runs/2026-11-15_ml_dataset_v1/outputs'

CORE = ['mass', 'temp', 'l_bol', 't_bol', 'lratio', 'surf_dens', 'diam', 'evol_flag']
PHOTOMETRY = ['f70','f70_tot','f70_add_tot','f160','f160_add','f250','f350','fsc350','f500','fsc500','f21','f21_tot','f22','f22_tot','f24','f24_tot','f870','f1100']
ERRORS = ['df70','df70_tot','df70_add_tot','df160','df160_add','df250','df350','dfsc350','df500','dfsc500','df21','df21_tot','df22','df22_tot','df24','df24_tot','df870','df1100','dmass','dtemp']
UPPER_LIMITS = ['ulim_70','ulim_160']
QUALITY = ['fit_type','d_flag']
META = ['id','designation','glon','glat','ra','dec','dist','vlsr','r_gal','m_lars','lam_0_tk']
TARGET_COLUMNS = ['has_detected_yso','presence_null_reason','N_possible_yso_unresolved','N_conflict_entities','N_ukidss_only_entities','N_bright_orphan_ukidss_ks12','N_I','N_II','N_YSO','mean_class','binary_class','has_detected_yso_s0_strict_ukidss','has_detected_yso_s1_ks12','has_detected_yso_s3_no_conflict_exclusion','N_YSO_held_native']


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def read_inputs(elia_path=ELIA, parent_path=PARENT, label_dir=LABEL_DIR):
    elia=pd.read_csv(elia_path)
    parent=pd.read_csv(parent_path)
    labels={c:pd.read_csv(Path(label_dir)/f'cell_{c}_presence_labels.csv') for c in 'ABCD'}
    return elia,parent,labels


def align_label_frame(parent_ids, frame: pd.DataFrame) -> pd.DataFrame:
    if frame.clump_id.isna().any() or frame.clump_id.duplicated().any(): raise ValueError('label clump_id must be non-null and unique')
    if set(frame.clump_id) != set(parent_ids) or len(frame) != len(parent_ids): raise ValueError('label IDs do not exactly match accepted parent universe')
    return frame.set_index('clump_id').loc[list(parent_ids)].reset_index()


def validate_and_assemble(elia: pd.DataFrame, parent: pd.DataFrame, labels: Dict[str,pd.DataFrame], expected_rows=17596):
    required_elia={'id',*CORE,*PHOTOMETRY,*ERRORS,*UPPER_LIMITS,*QUALITY,*META}
    required_parent={'elia_id','clump_id','pmw_rowid','match_method'}
    if not required_elia.issubset(elia.columns): raise ValueError(f'Elia missing columns: {sorted(required_elia-set(elia.columns))}')
    if not required_parent.issubset(parent.columns): raise ValueError(f'parent table missing columns: {sorted(required_parent-set(parent.columns))}')
    if elia.id.isna().any() or elia.id.duplicated().any(): raise ValueError('Elia id must be non-null and unique')
    if parent.clump_id.isna().any() or parent.clump_id.duplicated().any(): raise ValueError('parent clump_id must be non-null and unique')
    if not parent.clump_id.astype(str).reset_index(drop=True).equals(parent.elia_id.astype(str).reset_index(drop=True)): raise ValueError('parent clump_id and elia_id differ or row order is inconsistent')
    parent_ids=set(parent.elia_id)
    if not parent_ids.issubset(set(elia.id)): raise ValueError(f'parent IDs missing from Elia: {len(parent_ids-set(elia.id))}')
    if expected_rows is not None and len(parent)!=expected_rows: raise ValueError(f'accepted parent universe changed: {len(parent)}')
    if parent.pmw_rowid.isna().any() or parent.pmw_rowid.duplicated().any(): raise ValueError('pmw_rowid must be non-null and unique')
    for cell,df in labels.items():
        if df.clump_id.isna().any() or df.clump_id.duplicated().any(): raise ValueError(f'{cell}: label clump_id must be non-null and unique')
        if set(df.clump_id)!=parent_ids: raise ValueError(f'{cell}: label IDs do not exactly match accepted parent universe')
        if len(df)!=len(parent): raise ValueError(f'{cell}: expected {len(parent)} labels, got {len(df)}')
        if not set(TARGET_COLUMNS).issubset(df.columns): raise ValueError(f'{cell}: unexpected/incomplete label schema')

    indexed=elia.set_index('id',drop=False)
    raw=indexed.loc[parent.elia_id].reset_index(drop=True).copy()
    raw.insert(0,'parent_order',np.arange(len(parent),dtype='int64'))
    raw.insert(1,'clump_id',parent.clump_id.to_numpy())
    # Sanitized scientific numeric fields. Original values stay in raw_elia_parent.csv.
    values=raw[CORE].copy()
    for c in ['mass','temp','l_bol','t_bol','lratio','surf_dens','diam']:
        n=pd.to_numeric(values[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        values[c]=n.where(n>0)
    values['evol_flag']=pd.to_numeric(values['evol_flag'],errors='coerce').where(lambda s:s.isin([0,1,2])).astype('Int64')
    # Distance-independent L/M is accepted only for the same explicit 1 kpc fiducial convention
    # (both catalog quantities negative) when no measured distance is available.
    mass=pd.to_numeric(raw.mass,errors='coerce').replace([np.inf,-np.inf],np.nan); lum=pd.to_numeric(raw.l_bol,errors='coerce').replace([np.inf,-np.inf],np.nan); dist=pd.to_numeric(raw.dist,errors='coerce').replace([np.inf,-np.inf],np.nan)
    valid_dist=np.isfinite(dist)&(dist>0)
    same_fiducial=(mass<0)&(lum<0)&(~valid_dist)
    both_physical=(mass>0)&(lum>0)
    valid=(same_fiducial|both_physical)&mass.ne(0)&lum.ne(0)&np.isfinite(mass)&np.isfinite(lum)
    values['l_bol_over_mass']=np.nan
    values.loc[valid,'l_bol_over_mass']=(lum[valid].abs()/mass[valid].abs()).to_numpy()
    X=values[CORE+['l_bol_over_mass']].reset_index(drop=True)

    phot=raw[PHOTOMETRY].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    # Elia catalogue reports zero flux as a non-detection/missing measurement.
    phot=phot.where(phot>0)
    err=raw[ERRORS].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    err=err.where(err>=0)
    upper=raw[UPPER_LIMITS].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    upper=upper.where(upper>=0)
    qual=raw[QUALITY].copy()
    # Keep explicit identifier-independent morphology candidate values/flags outside X.
    morph_cols=[c for c in ['FWHMA','FWHMB','Constr','fitst'] if c in parent.columns]
    morph=parent[morph_cols].reset_index(drop=True).copy()
    for c in ['FWHMA','FWHMB']:
        if c in morph: morph[c]=pd.to_numeric(morph[c],errors='coerce').replace([np.inf,-np.inf],np.nan).where(lambda x:x>0)
    return raw,X,phot,err,upper,qual,values,morph


def column_missingness(df: pd.DataFrame, raw: pd.DataFrame=None):
    result=[]
    for c in df.columns:
        s=df[c]
        result.append({'column':c,'rows':len(s),'null_count':int(s.isna().sum()),'non_null_count':int(s.notna().sum()),'null_fraction':float(s.isna().mean())})
    return result


def build(out_dir=OUT, elia_path=ELIA, parent_path=PARENT, label_dir=LABEL_DIR):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    elia,parent,labels=read_inputs(elia_path,parent_path,label_dir)
    raw,X,phot,err,upper,qual,clean,morph=validate_and_assemble(elia,parent,labels)
    X_eligible=pd.concat([X,phot],axis=1)
    if np.isinf(X_eligible.select_dtypes(include=[np.number]).to_numpy(dtype=float)).any(): raise AssertionError('nonfinite infinity found in predictor matrix')
    # Preserve source tables' row/field content and label files byte-for-byte.
    raw.to_csv(out_dir/'raw_elia_parent.csv',index=False,na_rep='')
    parent.to_csv(out_dir/'parent_table.csv',index=False,na_rep='')
    pd.DataFrame({'parent_order':np.arange(len(parent)),'clump_id':parent.clump_id}).to_csv(out_dir/'row_index.csv',index=False)
    meta_cols=['clump_id','elia_id','pmw_rowid','match_method','match_type','match_separation_arcsec','designation_350','pmw_name','id','designation','glon','glat','ra','dec','dist','vlsr','r_gal','m_lars','lam_0_tk','dfwhm250']
    metadata=parent.copy()
    metadata['id']=raw['id'].to_numpy()
    for c in ['designation','glon','glat','ra','dec','dist','vlsr','r_gal','m_lars','lam_0_tk','dfwhm250']:
        metadata[c]=raw[c].to_numpy()
    metadata_out=metadata[[c for c in meta_cols if c in metadata]].copy()
    metadata_out.to_csv(out_dir/'metadata.csv',index=False,na_rep='')
    X.to_csv(out_dir/'X_core.csv',index=False,na_rep='')
    X_eligible.to_csv(out_dir/'X_eligible.csv',index=False,na_rep='')
    phot.to_csv(out_dir/'candidate_observational_photometry.csv',index=False,na_rep='')
    err.to_csv(out_dir/'measurement_errors.csv',index=False,na_rep='')
    upper.to_csv(out_dir/'upper_limits.csv',index=False,na_rep='')
    qual.to_csv(out_dir/'candidate_quality_flags.csv',index=False,na_rep='')
    morph.to_csv(out_dir/'candidate_molinari_morphology.csv',index=False,na_rep='')
    aligned_labels={}
    for cell in 'ABCD':
        source=Path(label_dir)/f'cell_{cell}_presence_labels.csv'
        shutil.copyfile(source,out_dir/f'cell_{cell}_presence_labels.csv')
        lab=align_label_frame(parent.clump_id.tolist(),labels[cell])
        lab.insert(0,'parent_order',np.arange(len(parent),dtype='int64'))
        aligned_labels[cell]=lab
        lab.to_csv(out_dir/f'y_cell_{cell}.csv',index=False,na_rep='')
    # Original labels and parent IDs match, but this readback assertion also detects accidental byte-copy drift.
    for cell in 'ABCD':
        if sha256(out_dir/f'cell_{cell}_presence_labels.csv')!=sha256(Path(label_dir)/f'cell_{cell}_presence_labels.csv'): raise AssertionError(f'{cell}: label copy hash mismatch')

    source_missing={c:int(elia[c].isna().sum()) for c in elia.columns}
    sentinel={c:{'zero_count':int((pd.to_numeric(elia[c],errors='coerce')==0).sum())} for c in PHOTOMETRY+CORE if c in elia.columns}
    neg_counts={c:int((pd.to_numeric(elia[c],errors='coerce')<0).sum()) for c in ['mass','l_bol','diam','lratio']}
    ratio_valid=int(X.l_bol_over_mass.notna().sum())
    mismatch=(pd.to_numeric(raw.mass,errors='coerce').lt(0)&pd.to_numeric(raw.l_bol,errors='coerce').lt(0)&pd.to_numeric(raw.dist,errors='coerce').notna())
    manifest={
      'dataset_id':'ml_dataset_v1','build_date':'2026-11-15','parent_rows':len(parent),'parent_order':'parent_table.csv order; same order in row_index.csv, X_core.csv and raw_elia_parent.csv',
      'source_input_rows':{'elia_catalogue':len(elia),'accepted_parent_table':len(parent),'labels':{c:len(df) for c,df in labels.items()}},
      'source_inputs':{str(Path(p).relative_to(ROOT)):{'sha256':sha256(Path(p)),'bytes':Path(p).stat().st_size} for p in [elia_path,parent_path]+[Path(label_dir)/f'cell_{c}_presence_labels.csv' for c in 'ABCD']},
      'outputs':{},
      'parent_population':{'exact_name':int((parent.match_method=='exact_name').sum()),'positional_strong':int((parent.match_method=='positional_strong').sum()),'g3_context':'G3 validation reports 677 retained exact + 16,919 retained positional = this existing 17,596 parent universe. Its 5,228 ambiguous/distant rows are outside this accepted universe; no new exclusions applied.'},
      'label_summaries':{},
      'feature_groups':{
        'X_eligible':{'columns':list(X_eligible.columns),'role':'explicit initial baseline predictor allowlist: Elia physical parameters plus point photometry; no IDs or target-derived fields','rules':'positive physical quantities and positive fluxes only; evol_flag is categorical 0/1/2; l_bol_over_mass derived only for finite positive-positive physical values or finite both-negative 1 kpc fiducial values without a valid positive distance','units':{'mass':'Msun','temp':'K','l_bol':'Lsun','t_bol':'K','lratio':'dimensionless','surf_dens':'g cm^-2','diam':'pc','evol_flag':'category','l_bol_over_mass':'Lsun/Msun',**{c:'Jy' for c in PHOTOMETRY}}},
        'X_core':{'columns':list(X.columns),'role':'physical-parameter subset of X_eligible','rules':'same cleaning as X_eligible'},
        'candidate_observational_photometry':{'columns':list(phot.columns),'role':'optional observational feature family; not merged into X_core','rules':'positive flux values only; zeros become missing because Elia zero convention denotes nondetection'},
        'measurement_errors':{'columns':list(err.columns),'role':'uncertainties/measurement errors kept separate from point measurements'},
        'upper_limits':{'columns':list(upper.columns),'role':'upper-limit measurements kept separate; not treated as detections'},
        'candidate_quality_flags':{'columns':list(qual.columns),'role':'preserved quality/fit fields; optional use requires separate scientific decision','categorical':{'fit_type':'catalogue SED fit category','d_flag':'catalogue distance quality category'}},
        'candidate_molinari_morphology':{'columns':list(morph.columns),'role':'separately indexed cross-catalogue morphology/flags; not X_eligible','units':{'FWHMA':'arcsec; PMW fitted ellipse axis','FWHMB':'arcsec; PMW fitted ellipse axis'},'pending':'positional parent association does not prove same extraction; PA omitted from features because orientation convention unresolved','categorical':{'Constr':'Molinari constraint flag','fitst':'Molinari fit status'}},
        'metadata':{'columns':list(metadata_out.columns),'file':'metadata.csv','role':'IDs, associations, coordinates, distance/velocity/radius descriptors, and remaining metadata are retained but not in initial X_eligible; dfwhm250 documentation discrepancy remains unresolved'}},
      'excluded_from_X':{'target_and_label_columns':TARGET_COLUMNS,'other_excluded':'all YSO-classification-derived counts/fractions/selected-YSO summaries, label diagnostics, eligibility/conflict flags, source IDs, coordinates, matching IDs, errors, upper limits, quality flags; no hidden label join'},
      'categorical_observed_values':{'fit_type':{str(k):int(v) for k,v in raw.fit_type.value_counts(dropna=False).items()},'d_flag':{str(k):int(v) for k,v in raw.d_flag.value_counts(dropna=False).items()},'Constr':{str(k):int(v) for k,v in parent.Constr.value_counts(dropna=False).items()},'fitst':{str(k):int(v) for k,v in parent.fitst.value_counts(dropna=False).items()}},
      'missingness':{'source_nulls_by_column':source_missing,'source_zero_counts_for_candidate_numeric_fields':sentinel,'source_negative_counts':neg_counts,'X_core_nulls_by_column':{c:int(X[c].isna().sum()) for c in X.columns},'derived_ratio_valid_rows':ratio_valid,'negative_mass_and_luminosity_with_nonmissing_distance_masked_count':int(mismatch.sum()),'negative_mass_and_luminosity_with_nonmissing_distance_masked_clump_ids':raw.loc[mismatch,'clump_id'].astype(int).tolist()},
      'cells':{},
      'categorical_fields':{'evol_flag':{'codes':{'0':'unbound starless','1':'prestellar','2':'protostellar'},'meaning':'Elia 70um plus mass-radius evolutionary flag; not YSO-derived target'},'fit_type':'categorical, not continuous','d_flag':'categorical, not continuous','Constr':'categorical, not continuous','fitst':'categorical, not continuous'},
      'planned_not_built':['Gini features','CNN image manifest/preprocessing','spatial split assignments','trained models','imputation/scaling/learned feature selection']
    }
    for c,df in labels.items():
        counts=df['has_detected_yso'].value_counts(dropna=False)
        manifest['label_summaries'][c]={'0':int(counts.get(0,0)),'1':int(counts.get(1,0)),'null':int(df['has_detected_yso'].isna().sum())}
        manifest['cells'][c]={'input_sha256':sha256(Path(label_dir)/f'cell_{c}_presence_labels.csv'),'rows':len(df),'labels_byte_preserved':True,'null_diagnostics_column':'presence_null_reason'}
    # Per-column null profile across source catalogue and emitted model/candidate groups.
    (out_dir/'column_missingness.json').write_text(json.dumps({'raw_elia_parent':column_missingness(raw),'X_core':column_missingness(X),'X_eligible':column_missingness(X_eligible),'candidate_observational_photometry':column_missingness(phot),'measurement_errors':column_missingness(err),'upper_limits':column_missingness(upper)},indent=2)+'\n')
    output_names=['raw_elia_parent.csv','parent_table.csv','row_index.csv','metadata.csv','X_core.csv','X_eligible.csv','candidate_observational_photometry.csv','measurement_errors.csv','upper_limits.csv','candidate_quality_flags.csv','candidate_molinari_morphology.csv','column_missingness.json']+[f'cell_{c}_presence_labels.csv' for c in 'ABCD']+[f'y_cell_{c}.csv' for c in 'ABCD']
    manifest['outputs']={name:{'sha256':sha256(out_dir/name),'bytes':(out_dir/name).stat().st_size} for name in output_names}
    (out_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    provenance={'source_inputs':manifest['source_inputs'],'builder_sha256':sha256(Path(__file__)),'test_sha256':sha256(Path(__file__).resolve().parents[1]/'tests/test_build_dataset.py'),'outputs':manifest['outputs']}
    (out_dir/'provenance_hashes.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--elia-csv',type=Path,default=ELIA)
    ap.add_argument('--parent-csv',type=Path,default=PARENT)
    ap.add_argument('--label-dir',type=Path,default=LABEL_DIR)
    a=ap.parse_args()
    m=build(a.output_dir,a.elia_csv,a.parent_csv,a.label_dir)
    print(json.dumps({'dataset_id':m['dataset_id'],'parent_rows':m['parent_rows'],'output_dir':str(a.output_dir)},indent=2))
