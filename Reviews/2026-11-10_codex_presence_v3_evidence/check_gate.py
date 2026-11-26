from pathlib import Path
import json,importlib.util,copy
R=Path.cwd();run=R/'Runs/2026-11-10_presence_label_v3'
spec=importlib.util.spec_from_file_location('presence',run/'scripts/presence_label.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
results=copy.deepcopy(json.loads((run/'outputs/run_summary.json').read_text())['cells'])
results['A']['carried_columns_vs_v2_primary_clumps']={'status':'mismatch','rows':17596,'mismatching_rows_by_column':{'mean_class':1}}
v=m.verify_against_expected(json.loads((run/'config.json').read_text()),results)
o={'injected':'A mean_class preservation check mismatch (synthetic, no data changed)','reproduction_status':v['reproduction_status'],'run_exit_condition':'run raises only when reproduction_status != all_match','carried_check':v['per_cell_integrity']['A']['carried_columns_vs_v2_primary_clumps']}
(R/'Reviews/2026-11-10_codex_presence_v3_evidence/gate_result.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o))
