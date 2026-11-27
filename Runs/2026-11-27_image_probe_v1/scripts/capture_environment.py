#!/usr/bin/env python3
"""Record the pt10 environment (versions, GPU, driver, threads) into outputs/environment.json."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy
import pandas
import scipy
import sklearn
import threadpoolctl
import torch
import torchvision

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, timeout=60, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"unavailable: {e}"


env = {
    "captured": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    "python": sys.version, "executable": sys.executable, "prefix": sys.prefix, "platform": platform.platform(),
    "base_interpreter_source": "~/miniconda3/envs/comfyui/bin/python3.10 (venv created with --system-site-packages)",
    "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": numpy.__version__,
    "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
    "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__,
    "cuda_runtime_torch": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(0), "gpu_capability": list(torch.cuda.get_device_capability(0)),
    "nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
    "cpu_count": os.cpu_count(), "cpu_model": sh("grep -m1 'model name' /proc/cpuinfo"),
    "ram": sh("free -g | head -2 | tail -1"),
    "threadpools": threadpoolctl.threadpool_info(),
    "venv_local_packages": sh(f"{sys.executable} -m pip --disable-pip-version-check list --local --format=freeze"),
    "env_vars": {k: os.environ.get(k) for k in ("TORCH_HOME", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                "JOBLIB_TEMP_FOLDER", "PROBE_WORK")},
}
(WORK / "outputs").mkdir(exist_ok=True)
(WORK / "outputs" / "environment.json").write_text(json.dumps(env, indent=2))
print(json.dumps({k: v for k, v in env.items() if k not in ("threadpools",)}, indent=1))
