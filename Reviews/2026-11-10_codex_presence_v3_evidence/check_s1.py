from pathlib import Path
import pandas as pd
import numpy as np
import json
R=Path.cwd();U=R/'Runs/2026-10-25_yso_classification_v2/outputs';V=R/'Runs/2026-11-10_presence_label_v3/outputs'
phot=pd.read_parquet(R/'Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/unique_survey_detections/ukidss.parquet',columns=['sourceID','K_1AperMag3','K_2AperMag3']).set_index('sourceID')
k=phot.apply(pd.to_numeric,errors='coerce'); k=k.where(np.isfinite(k)&(k>-99)).min(axis=1)
report={}
for cell in 'ABCD':
 d=pd.read_parquet(U/f'cell_{cell}_detection_labels.parquet',columns=['survey','source_id','entity_id','GU_candidate_count_within_radius'],filters=[('survey','==','UKIDSS GPS DR8')])
 d=d[d.entity_id.str.startswith('UKIDSS GPS DR8:')].copy();d['ks']=pd.to_numeric(d.source_id).map(k)
 bright=d[d.ks<12]
 l=pd.read_parquet(U/f'cell_{cell}_entity_clump_links.parquet'); l.clump_id=l.clump_id.astype(int)
 z=l.merge(bright[['entity_id','GU_candidate_count_within_radius']],on='entity_id',validate='many_to_one')
 t=pd.read_csv(V/f'cell_{cell}_presence_labels.csv').set_index('clump_id')
 allcount=z.groupby('clump_id').size().reindex(t.index,fill_value=0)
 strict=z[z.GU_candidate_count_within_radius==0].groupby('clump_id').size().reindex(t.index,fill_value=0)
 assert np.array_equal(strict,t.N_bright_orphan_ukidss_ks12)
 base=t.has_detected_yso.eq(0)
 report[cell]={'implemented_s1_zeros_removed':int((base&(strict>0)).sum()),'literal_policy_bright_ukidss_only_zeros_removed':int((base&(allcount>0)).sum()),'extra_removed_without_gu_zero_condition':int((base&(allcount>0)&(strict==0)).sum())}
 print(cell,report[cell],flush=True)
(R/'Reviews/2026-11-10_codex_presence_v3_evidence/s1_results.json').write_text(json.dumps(report,indent=2)+'\n')
