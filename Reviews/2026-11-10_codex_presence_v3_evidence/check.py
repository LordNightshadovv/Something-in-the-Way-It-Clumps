from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
ROOT=Path.cwd(); RUN=ROOT/'Runs/2026-11-10_presence_label_v3'; UP=ROOT/'Runs/2026-10-25_yso_classification_v2/outputs'
ysos={'Class I','Class I*','Class I recovered','Class II','Class II TD'}
conf={'branch_disagreement','classification_conflict_class','classification_conflict_yso_vs_contaminant','discordant_selection'}
report={'cells':{},'hash_checks':{}}
for cell in 'ABCD':
 t=pd.read_csv(RUN/f'outputs/cell_{cell}_presence_labels.csv').set_index('clump_id').sort_index()
 e=pd.read_parquet(UP/f'cell_{cell}_entities.parquet',columns=['entity_id','label','count_eligible'])
 l=pd.read_parquet(UP/f'cell_{cell}_entity_clump_links.parquet')
 assert not l.duplicated(['entity_id','clump_id']).any()
 z=l.merge(e,on='entity_id',validate='many_to_one'); z.clump_id=z.clump_id.astype(int)
 def counts(mask):return z.loc[mask].groupby('clump_id').size().reindex(t.index,fill_value=0)
 p=counts(z.label.isin(ysos)&z.count_eligible); h=counts(z.label.isin(ysos)); c=counts(z.label.isin(conf))
 expected=np.where(p>0,1,np.where((h==0)&(c==0),0,np.nan))
 assert np.allclose(t.has_detected_yso,expected,equal_nan=True)
 assert np.array_equal(p,t.N_YSO) and np.array_equal(c,t.N_conflict_entities)
 assert np.array_equal(h-p,t.N_possible_yso_unresolved)
 ref=pd.read_csv(UP/f'cell_{cell}_primary_clumps.csv').set_index('clump_id').sort_index()
 for col in ['N_I','N_II','N_YSO','mean_class','binary_class']:
  assert np.allclose(t[col],ref[col],equal_nan=True)
 assert t.loc[p==0,['mean_class','binary_class']].isna().all().all()
 for field,expected2 in [('has_detected_yso_s0_strict_ukidss',np.where((expected==0)&(t.N_ukidss_only_entities>0),np.nan,expected)),('has_detected_yso_s1_ks12',np.where((expected==0)&(t.N_bright_orphan_ukidss_ks12>0),np.nan,expected)),('has_detected_yso_s3_no_conflict_exclusion',np.where(p>0,1,np.where(h==0,0,np.nan)))]:
  assert np.allclose(t[field],expected2,equal_nan=True)
 report['cells'][cell]={'parents':len(t),'one':int((expected==1).sum()),'zero':int((expected==0).sum()),'null':int(np.isnan(expected).sum()),'raw_accepted_zero':int((p==0).sum()),'checks':'entity/link primary counts, held counts, conflicts, saved presence and sensitivity transformations, v2 target preservation passed'}
 print(cell,report['cells'][cell],flush=True)
 del e,l,z
prov=json.loads((RUN/'outputs/provenance.json').read_text())
for group in ['input_hashes_sha256','output_hashes_sha256']:
 mismatches=[]
 for rel,expected_hash in prov[group].items():
  h=hashlib.sha256()
  with (ROOT/rel).open('rb') as f:
   for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
  if h.hexdigest()!=expected_hash:mismatches.append({'path':rel,'recorded':expected_hash,'current':h.hexdigest()})
 report['hash_checks'][group]={'checked':len(prov[group]),'mismatches':mismatches}
 print(group,report['hash_checks'][group],flush=True)
(ROOT/'Reviews/2026-11-10_codex_presence_v3_evidence/results.json').write_text(json.dumps(report,indent=2)+'\n')
