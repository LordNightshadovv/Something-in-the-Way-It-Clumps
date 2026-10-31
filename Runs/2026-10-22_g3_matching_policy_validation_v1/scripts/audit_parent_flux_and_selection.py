#!/usr/bin/env python3
"""Audit Elia f350 vs PMW Fint and retained/excluded parent populations."""
from pathlib import Path
import json,numpy as np,pandas as pd
from astropy.io import fits
RUN=Path(__file__).resolve().parents[1]; ROOT=RUN.parents[1]; OUT=RUN/'outputs'; OUT.mkdir(exist_ok=True)
base=ROOT/'Maps & Catalog'; pp=base/'Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv'; ep=base/'Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv'; mp=base/'Catalogs/HI-GAL CSC (Molinari 2016)/J_A+A_591_A149_higalpmw.fits'; dp=base/'Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/outputs/unmatched_nearest_neighbor_diagnostics.csv'
parent=pd.read_csv(pp); elia=pd.read_csv(ep); diag=pd.read_csv(dp)
with fits.open(mp,memmap=True) as h:
 pmw=pd.DataFrame({c:np.array(h[1].data[c]).astype(np.array(h[1].data[c]).dtype.newbyteorder('=')) for c in ['rowid','Name','Fint','Fpeak','FWHMA','FWHMB','PA']})
 pmw['Name']=pmw.Name.astype(str)
# F350 is the published Hi-GAL 360 degree catalog flux density; PMW Fint is Jy (Fpeak is surface brightness and not compared).
flux=parent.merge(elia[['id','f350','df350','l_bol','mass','temp','surf_dens','dist','glon','evol_flag']],left_on='elia_id',right_on='id',how='left',validate='one_to_one').merge(pmw[['rowid','Fint','Fpeak']],left_on='pmw_rowid',right_on='rowid',how='left',validate='many_to_one')
flux['R_f350_Fint']=pd.to_numeric(flux.f350,errors='coerce')/pd.to_numeric(flux.Fint,errors='coerce')
flux['log10_R']=np.log10(flux.R_f350_Fint.where(flux.R_f350_Fint>0))
flux.to_csv(OUT/'parent_f350_vs_pmw_Fint.csv',index=False)
flux_rows=[]
for group,d in flux.groupby('match_method',dropna=False):
 x=d.log10_R.dropna();flux_rows.append({'group':group,'n':len(d),'n_flux_valid':len(x),'median_ratio':d.loc[x.index,'R_f350_Fint'].median() if len(x) else np.nan,'median_log10_ratio':x.median() if len(x) else np.nan,'q10_log10_ratio':x.quantile(.1) if len(x) else np.nan,'q90_log10_ratio':x.quantile(.9) if len(x) else np.nan,'within_factor_1p5':int((x.abs()<=np.log10(1.5)).sum()),'within_factor_2':int((x.abs()<=np.log10(2)).sum())})
pd.DataFrame(flux_rows).to_csv(OUT/'parent_flux_group_summary.csv',index=False)
# Selected positional sample vs all 5,228 excluded unmatched rows; exact controls are not in this contrast.
accepted=parent[parent.match_method.eq('positional_strong')].merge(elia,left_on='elia_id',right_on='id',how='left',validate='one_to_one').assign(sample='retained_positional')
excluded=diag[diag.provisional_category.ne('very_strong_candidate')].merge(elia,left_on='elia_id',right_on='id',how='left',validate='one_to_one').assign(sample='excluded_ambiguous_or_distant')
# Confirm expected row identity and no duplicate IDs before summaries.
if len(accepted)!=16919 or accepted.elia_id.nunique()!=16919:raise RuntimeError(f'positional retained IDs mismatch {len(accepted)}')
if len(excluded)!=5228 or excluded.elia_id.nunique()!=5228:raise RuntimeError(f'excluded IDs mismatch {len(excluded)}')
vars=['evol_flag','l_bol','mass','temp','surf_dens','dist','glon']
allx=pd.concat([accepted[['elia_id','sample']+vars],excluded[['elia_id','sample']+vars]],ignore_index=True)
for c in ['l_bol','mass','temp','surf_dens','dist']:
 allx[c]=pd.to_numeric(allx[c],errors='coerce').where(pd.to_numeric(allx[c],errors='coerce')>0)
allx['L_over_M']=allx.l_bol/allx.mass
allx.to_csv(OUT/'parent_retained_vs_excluded.csv',index=False)
summary=[]
for variable in vars+['L_over_M']:
 for sample,part in allx.groupby('sample'):
  x=pd.to_numeric(part[variable],errors='coerce');summary.append({'variable':variable,'sample':sample,'n':len(part),'n_valid':int(x.notna().sum()),'missing_fraction':float(x.isna().mean()),'median':x.median(),'q10':x.quantile(.1),'q90':x.quantile(.9),'mean':x.mean(),'std':x.std()})
pd.DataFrame(summary).to_csv(OUT/'parent_retained_vs_excluded_summary.csv',index=False)
# Flux discrepancy by positional match distance bins; descriptive only.
pos=flux[flux.match_method.eq('positional_strong')].copy();pos['d1_bin']=pd.cut(pos.match_separation_arcsec,[0,1,2,3,4,5],labels=['0-1','1-2','2-3','3-4','4-5'],include_lowest=True)
pos.groupby('d1_bin',observed=False).log10_R.agg(n='count',median='median',q10=lambda x:x.quantile(.1),q90=lambda x:x.quantile(.9)).reset_index().to_csv(OUT/'parent_flux_by_d1.csv',index=False)
summary={'retained_exact':int(parent.match_method.eq('exact_name').sum()),'retained_positional':len(accepted),'excluded_ambiguous_or_distant':len(excluded),'parent_flux_comparison':pd.DataFrame(flux_rows).to_dict(orient='records'),'interpretation':'Same-band flux agreement is an identity consistency check, not proof of same extraction or ellipse correctness. Fint is the PMW integrated flux in Jy; Fpeak is not used because it has surface-brightness units. Positional and exact comparisons are not paired extraction experiments.'}
(OUT/'parent_sample_audit_summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n');print(json.dumps(summary,indent=2,default=str))
