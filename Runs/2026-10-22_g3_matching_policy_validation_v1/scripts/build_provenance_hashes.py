from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[3]; run=root/'Runs/2026-10-22_g3_matching_policy_validation_v1'
paths=[
'Policies/positional_crossmatch_policies_v2.md','Reviews/2026-10-22_codex_positional_crossmatch_policies_v2.md','Reviews/2026-10-22_codex_claude_matching_debate.md','Reviews/2026-10-22_claude_matching_debate_conclusions.md','Reviews/2026-10-22_claude_matching_code_walkthrough.md','Reviews/2026-10-22_codex_matching_and_exception_policy_review.md','Runs/2026-10-20_g3_v1/matching_config_g3.yaml','Runs/2026-10-20_g3_v1/RESULTS.md','Runs/2026-10-20_g3_v1/DECISION.md','Runs/2026-10-20_g3_v1/crossmatch/unique_survey_detections/glimpse.parquet','Runs/2026-10-20_g3_v1/crossmatch/unique_survey_detections/allwise.parquet','Runs/2026-10-20_g3_v1/crossmatch/unique_survey_detections/ukidss.parquet',
'Runs/2026-10-22_g3_matching_policy_validation_v1/matching_config_g3.yaml','Runs/2026-10-22_g3_matching_policy_validation_v1/run_config.json','Runs/2026-10-22_g3_matching_policy_validation_v1/experimental_definitions.json','Runs/2026-10-22_g3_matching_policy_validation_v1/README.md','Runs/2026-10-22_g3_matching_policy_validation_v1/VALIDATION_STATUS.md','Runs/2026-10-22_g3_matching_policy_validation_v1/FINAL_REPORT.md','Runs/2026-10-22_g3_matching_policy_validation_v1/archive/archive_retrieval_summary.json','Runs/2026-10-22_g3_matching_policy_validation_v1/archive/anchor_archive_retrieval_summary.json','Runs/2026-10-22_g3_matching_policy_validation_v1/archive/allwise_glimpse_archive_neighbors.parquet','Runs/2026-10-22_g3_matching_policy_validation_v1/archive/glimpse_anchor_archive_neighbors.parquet']
paths += [str(x.relative_to(root)) for x in sorted((run/'scripts').glob('*.py'))]
paths += [str(x.relative_to(root)) for folder in ['anchor_response_chunks','response_chunks'] for x in sorted((run/'archive'/folder).glob('*.tbl'))]
entries=[]
for rel in paths:
 p=root/rel
 if not p.exists(): continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 entries.append({'path':rel,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
out={'created_date':'2026-10-23','algorithm':'SHA-256','files':entries,'policy_master_review_copy_identical':(root/'Policies/positional_crossmatch_policies_v2.md').read_bytes()==(root/'Reviews/2026-10-22_codex_positional_crossmatch_policies_v2.md').read_bytes(),'archive_endpoint':'IRSA Gator catalog glimpse_s07_ar','retrieval_radii_arcsec':{'WISE_centered':5.0,'GLIMPSE_anchor_centered':5.0}}
(run/'provenance_hashes.json').write_text(json.dumps(out,indent=2)+'\n')
print(f"hashed {len(entries)} files; policy copies identical={out['policy_master_review_copy_identical']}")
