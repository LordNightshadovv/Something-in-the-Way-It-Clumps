"""LightGBM-dependent tests: run on pt10 (LightGBM 4.6.0 CUDA build), NOT on the Mac and NOT counted in the Mac suite.

LightGBM is not installed on the Mac, so `tests/` only checks the parameter dictionaries and the fit plumbing through a stub
(`tests/test_lgbm_params.py`).  These tests fit the real library.  `import lightgbm` is deliberately a plain import: on a
machine without it, collection FAILS loudly instead of skipping.

Run on pt10, from the run directory (the bundle `outputs/inputs/` and `frozen/model.py` copied next to `scripts/`):

    OMP_NUM_THREADS=4 python -B -m pytest -p no:cacheprovider tests_gpu -q                 # CPU + CUDA
    OMP_NUM_THREADS=4 python -B -m pytest -p no:cacheprovider tests_gpu -q -k "not cuda"   # a box without a CUDA build

What they establish
  * CPU: `deterministic=True, force_col_wise=True`, fixed threads -> two fits are bit-identical, and the three seeds give
    the same model (no bagging / feature sub-sampling in these parameter sets), so the 3-seed mean equals seed 42.
  * `model.predict` equals the strict `p > 0.5` rule.
  * The CPU path reproduces the week-9 saved validation log loss of the `shallow` (to 5e-3) and `original` (to 2e-2) settings
    on the original week-9 cohort (CUDA vs CPU differ slightly; the original 800-round model is the noisy one).
  * CUDA: the repeat rule is enforced, and the per-row spread over three fits is recorded (audit M6: up to 0.124).
"""
import sys
from pathlib import Path

import lightgbm                                                     # noqa: F401  (plain import on purpose)
import numpy as np
import pandas as pd
import pytest

RUN = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(RUN / "scripts"))

import tfc_cohort as K                                              # noqa: E402
import tfc_common as C                                              # noqa: E402
import tfc_metrics as T                                             # noqa: E402
import tfc_models as M                                              # noqa: E402
from tfc_features import BASE_FEATURES                              # noqa: E402


def cohort(task="presence", sample="B"):
    tr = K.shared_frame(sample, task, "train")
    va = K.shared_frame(sample, task, "validation")
    return tr, va


@pytest.mark.parametrize("setting", ["shallow", "original"])
def test_cpu_fit_is_bit_reproducible_and_seed_invariant(setting):
    tr, va = cohort()
    probs = []
    for seed in (42, 42, 17, 103):
        model, meta = M.fit_lightgbm(tr[list(BASE_FEATURES)], tr.y.to_numpy(), tr.component, setting, seed, "cpu", jobs=4)
        probs.append(model.predict_proba(va[list(BASE_FEATURES)])[:, 1])
        assert meta["parameters"]["deterministic"] is True and meta["parameters"]["force_col_wise"] is True
    assert np.array_equal(probs[0], probs[1]), "two identical CPU fits differ"
    assert np.array_equal(probs[0], probs[2]) and np.array_equal(probs[0], probs[3]), "seed changes the CPU model"


def test_predict_equals_the_strict_rule():
    tr, va = cohort()
    model, _ = M.fit_lightgbm(tr[list(BASE_FEATURES)], tr.y.to_numpy(), tr.component, "original", 42, "cpu", jobs=4)
    p, yhat = M.predict_both(model, va[list(BASE_FEATURES)])
    np.testing.assert_array_equal(yhat, T.hard_labels(p))


@pytest.mark.parametrize("setting,tolerance", [("shallow", 5e-3), ("original", 2e-2)])
def test_cpu_path_reproduces_the_week9_saved_validation_log_loss(setting, tolerance):
    """Original week-9 cohort (all eligible clumps, not the shared one): train 10,284 rows, validation 1,815 rows."""
    tr, va = K.load_bundle_frame("presence", "train"), K.load_bundle_frame("presence", "validation")
    model, _ = M.fit_lightgbm(tr[list(BASE_FEATURES)], tr.y.to_numpy(), tr.component, setting, 42, "cpu", jobs=4)
    p = model.predict_proba(va[list(BASE_FEATURES)])[:, 1]
    audit_csv = C.OUT / "audit" / "week9_sweep_validation_metrics.csv"
    if audit_csv.exists():
        saved = pd.read_csv(audit_csv)
        saved = saved[saved.task == "presence"]
    else:
        import tfc_week9 as W
        saved = W.sweep_metrics("presence")
    ref = saved[(saved.family == "lightgbm") & (saved.setting == setting) & (saved.seed == 42)].iloc[0]
    assert len(va) == ref["n"] == 1815
    assert T.log_loss(va.y.to_numpy(), p) == pytest.approx(ref["log_loss"], abs=tolerance)


def test_cuda_needs_three_repeats_and_records_the_spread():
    with pytest.raises(ValueError, match="n_repeats >= 3"):
        M.require_cuda_repeats("cuda", 2)
    n = M.require_cuda_repeats("cuda", 3)
    tr, va = cohort()
    mats = []
    for _ in range(n):
        model, meta = M.fit_lightgbm(tr[list(BASE_FEATURES)], tr.y.to_numpy(), tr.component, "original", 42, "cuda", jobs=4)
        assert meta["parameters"]["device_type"] == "cuda" and "deterministic" not in meta["parameters"]
        mats.append(model.predict_proba(va[list(BASE_FEATURES)])[:, 1])
    spread = M.probability_spread(np.vstack(mats))
    print("CUDA per-row probability spread over", n, "fits:", spread)          # recorded in the pt10 log
    assert spread["n_repeats"] == 3 and 0 <= spread["max_spread"] < 0.5


def test_driver_cuda_mode_refuses_fewer_than_three_repeats():
    import subprocess
    r = subprocess.run([sys.executable, "-B", str(RUN / "scripts" / "02_fit_tabular.py"), "--device", "cuda",
                        "--cuda-repeats", "2", "--comparators", "lgbm_frozen", "--dry-run"], capture_output=True, text=True)
    assert r.returncode != 0 and "n_repeats >= 3" in r.stderr
