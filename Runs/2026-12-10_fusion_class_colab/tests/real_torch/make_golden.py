"""Write tests/golden/mlp_trajectory.npz with REAL PyTorch (run in an environment that has torch and numpy only):

    /Users/vold/opt/anaconda3/envs/logos/bin/python tests/real_torch/make_golden.py

The file holds the spec (`golden_steps.make_spec`) and the trajectory of the Adam / BCE / MSE steps; `tests/test_standin_matches_golden.py` checks the numpy stand-in against it.
Synthetic numbers only; no project data.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import golden_steps as G  # noqa: E402

spec = G.make_spec()
arrays = {f"spec_{k}": np.asarray(v) for k, v in spec.items()}
for task in ("binary", "mean"):
    for k, v in G.run(torch, spec, task).items():
        arrays[f"{task}_{k}"] = v
arrays["torch_version"] = np.asarray(torch.__version__)
out = HERE.parent / "golden" / "mlp_trajectory.npz"
np.savez(out, **arrays)
print("wrote", out, "torch", torch.__version__, "numpy", np.__version__)
print("binary losses", arrays["binary_losses"][:3], "...", arrays["binary_losses"][-1])
print("mean losses", arrays["mean_losses"][:3], "...", arrays["mean_losses"][-1])
