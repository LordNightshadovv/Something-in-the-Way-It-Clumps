"""The numpy stand-in follows real PyTorch (golden file written by real torch, `real_torch/make_golden.py`): same Adam (L2 weight decay) / BCE / MSE trajectory."""
import numpy as np
import pytest

import golden_steps as G
import standin_torch as S
from conftest import HERE

GOLDEN = HERE / "golden" / "mlp_trajectory.npz"


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN, allow_pickle=False)


@pytest.mark.parametrize("task", ["binary", "mean"])
def test_standin_trajectory_equals_the_real_torch_golden_file(golden, task):
    # the spec the golden trajectory was run on is read back from the golden file itself (rebuilding it from its seed can differ by 1 float32 ulp across numpy versions)
    spec = {k[len("spec_"):]: golden[k] for k in golden.files if k.startswith("spec_")}
    for k in ("n_steps", "batch"):
        spec[k] = int(spec[k])
    for k in ("lr", "weight_decay"):
        spec[k] = float(spec[k])
    rebuilt = G.make_spec()
    for k in ("x", "orders", "w1", "b1", "w2", "b2", "y_binary", "y_mean_centred"):
        np.testing.assert_allclose(rebuilt[k], spec[k], rtol=0, atol=1e-6)
    torch = S.install()
    try:
        got = G.run(torch, spec, task)
    finally:
        S.uninstall()
    for k, v in got.items():
        np.testing.assert_allclose(v, golden[f"{task}_{k}"], rtol=0, atol=2e-6, err_msg=f"{task} {k}")
    assert str(golden["torch_version"]).startswith("2.")
