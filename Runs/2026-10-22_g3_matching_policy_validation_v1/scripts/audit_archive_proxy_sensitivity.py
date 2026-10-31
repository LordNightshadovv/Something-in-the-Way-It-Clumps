#!/usr/bin/env python3
"""Summarize flux validity, SQF screening sensitivity, and Catalog/Archive agreement."""
from pathlib import Path
import json,numpy as np,pandas as pd
RUN=Path(__file__).resolve().parents[1];A=RUN/'archive';O=RUN/'outputs';df=pd.read_parquet(A/'proxy_assessments.parquet')
rows=[]
for b in ['36','45']:
 valid=pd.to_numeric(df[f'share{b}'],errors='coerce').dropna();err=pd.to_numeric(df[f'share_error_independent{b}'],errors='coerce').dropna();ratio=pd.to_numeric(df[f'anchor_catalog_archive_flux_ratio{b}'],errors='coerce').dropna()
 rows.append({'quantity':f'share{b}_unscreened','n':len(valid),'median':valid.median(),'q10':valid.quantile(.1),'q90':valid.quantile(.9),'p05_error_independent':err.quantile(.05),'median_error_independent':err.median(),'p95_error_independent':err.quantile(.95)})
 rows.append({'quantity':f'catalog_over_archive_anchor_flux_ratio{b}','n':len(ratio),'median':ratio.median(),'q10':ratio.quantile(.1),'q90':ratio.quantile(.9),'exactly_equal_fraction':float(np.isclose(ratio,1,rtol=0,atol=1e-12).mean()),'outside_1percent_fraction':float((np.abs(np.log10(ratio))>np.log10(1.01)).mean()),'outside_10percent_fraction':float((np.abs(np.log10(ratio))>np.log10(1.1)).mean()),'min':ratio.min(),'max':ratio.max()})
# Status counts for both-band unscreened and strict SQF=0 conditional alternatives.
strict_both=np.isfinite(pd.to_numeric(df.strict_sqf0_share_conditional36,errors='coerce'))&np.isfinite(pd.to_numeric(df.strict_sqf0_share_conditional45,errors='coerce'))
def bins(a,b,valid):
 out={'assessed_both':int(valid.sum()),'unassessed':int((~valid).sum()),'clean_ge80_both':int((valid&(a>=.8)&(b>=.8)).sum()),'fail_lt50_either':int((valid&((a<.5)|(b<.5))).sum()),'intermediate':int((valid&~((a>=.8)&(b>=.8))&~((a<.5)|(b<.5))).sum())};return out
s36=pd.to_numeric(df.strict_sqf0_share_conditional36,errors='coerce').to_numpy(float);s45=pd.to_numeric(df.strict_sqf0_share_conditional45,errors='coerce').to_numpy(float);a36=pd.to_numeric(df.share36,errors='coerce').to_numpy(float);a45=pd.to_numeric(df.share45,errors='coerce').to_numpy(float);v=np.isfinite(a36)&np.isfinite(a45)
summary={'candidate_pair_count':len(df),'source_correspondence':df.anchor_archive_status.value_counts(dropna=False).to_dict(),'primary_assessed_both_bands':int(v.sum()),'primary_unassessed':int((~v).sum()),'complete_archive_flux_sums':{b:int(df[f'archive_all_flux_complete{b}'].fillna(False).sum()) for b in ['36','45']},'unscreened_proxy_bins':bins(a36,a45,v),'strict_sqf0_conditional_bins':bins(s36,s45,strict_both.to_numpy()),'invalid_or_saturated_neighbor_records':{b:int(pd.to_numeric(df[f'archive_invalid_flux_count{b}'],errors='coerce').fillna(0).sum()) for b in ['36','45']},'interpretation':'Strict SQF=0 shares are a conditional sensitivity only: excluded flagged flux is unknown, not zero, and this screened denominator is not the primary unscreened share. The independent-error share formula omits covariance, calibration, background, variability, and image-response effects.'}
pd.DataFrame(rows).to_csv(O/'archive_proxy_quantiles.csv',index=False);(O/'archive_proxy_sensitivity_summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n');print(json.dumps(summary,indent=2,default=str))
