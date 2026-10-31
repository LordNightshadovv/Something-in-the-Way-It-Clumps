"""Exact comparisons with historical matching functions before checkpoint resume."""
from pathlib import Path
import importlib.util, sys, json, ast, unittest
import numpy as np
import pandas as pd
RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossmatch_surveys_g3 as new
spec = importlib.util.spec_from_file_location("historical_matcher", ROOT / "crossmatch_surveys.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
specification = {"id":"source_id","ra":"ra","dec":"dec","clump":"clump_id"}
checked = 0
for seed in range(5):
    rng = np.random.default_rng(seed)
    l = pd.DataFrame({"source_id":[f"L{i}" for i in range(70)],
                     "ra":(359.999+rng.normal(0,.0005,70)) % 360,
                     "dec":rng.normal(0,.0005,70)})
    r = pd.DataFrame({"source_id":[f"R{i}" for i in range(150)],
                     "ra":(359.999+rng.normal(0,.0005,150)) % 360,
                     "dec":rng.normal(0,.0005,150)})
    l.loc[1,["ra","dec"]] = l.loc[0,["ra","dec"]].to_numpy()
    r.loc[[0,1],["ra","dec"]] = l.loc[0,["ra","dec"]].to_numpy()
    l.loc[2,"ra"] = np.nan
    for radius in [.05, 1., 5.]:
        a=old.search_candidates(l,r,specification,specification,radius)
        b=new.search_candidates(l,r,specification,specification,radius)
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        pd.testing.assert_frame_equal(old.refresh_candidate_relationships(a),
                                      new.refresh_candidate_relationships(b),check_exact=True)
        checked+=1
sys.modules["crossmatch_surveys"] = new
spec = importlib.util.spec_from_file_location("existing_tests", ROOT / "tests/validation/test_crossmatch_validation.py")
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(tests.CandidateSearchTests),
                           tests.ThreeSurveyConsistencyTests("test_chunked_multiwavelength_writer_preserves_ids_and_survey_columns")])
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
a={n.name:ast.dump(n) for n in ast.parse((ROOT/"crossmatch_surveys.py").read_text()).body if isinstance(n,ast.FunctionDef)}
b={n.name:ast.dump(n) for n in ast.parse((RUN/"scripts/crossmatch_surveys_g3.py").read_text()).body if isinstance(n,ast.FunctionDef)}
changed=[k for k in a if a[k]!=b.get(k)]
assert set(changed)=={"main","report","pa_sensitivity","search_candidates","refresh_candidate_relationships"}
(RUN/"crossmatch_code_scope.json").write_text(json.dumps({
    "unchanged_functions":[k for k in a if a[k]==b.get(k)],"changed_functions":changed,
    "exact_equivalence_cases":checked,"function_tests_passed":result.testsRun,
    "performance_change":"Use existing rank==2 to extract second-nearest distance instead of groupwise Python callbacks. Exact DataFrame equality verified against historical functions for ties, dense/isolated candidates, invalid coordinates, asymmetric lists and RA wrap.",
    "resume":"Completed G3 raw-65 candidate pools reused; all pairwise/control diagnostics recomputed."},indent=2))
print("PASS:",checked,"exact search and refresh equivalence cases.")
