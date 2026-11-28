#!/usr/bin/env python3
"""PATCHED COPY (remediation S4, 2026-11-28) of Runs/2026-11-27_image_probe_v1/scripts/capture_environment.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * ``sh`` takes an argument LIST and runs it with ``shell=False``.  The original built shell strings, including
    ``f"{sys.executable} -m pip ..."``, which breaks (or is injectable) when the interpreter path contains spaces, ``&`` or quotes.
    A plain string is rejected with TypeError.
  * The two shell pipelines (``grep -m1 'model name' /proc/cpuinfo`` and ``free -g | head -2 | tail -1``) are done in Python
    on the output of list-argument commands / by reading /proc/cpuinfo.
  * The heavy imports (torch, ...) are inside ``main()``, so ``sh`` and the command builders are importable and testable anywhere.
  Everything recorded in environment.json is the same set of keys.

Original docstring:
Record the pt10 environment (versions, GPU, driver, threads) into outputs/environment.json.
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Sequence

sys.dont_write_bytecode = True

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))


def sh(cmd: Sequence[str], timeout: int = 60) -> str:
    """Run an argument list without a shell; return stripped stdout+stderr, or ``unavailable: ...``."""
    if isinstance(cmd, (str, bytes)):
        raise TypeError("sh() takes an argument list; shell strings are not accepted (shell=False)")
    try:
        return subprocess.check_output(list(cmd), shell=False, text=True, timeout=timeout, stderr=subprocess.STDOUT).strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def pip_list_cmd(python: str = None) -> List[str]:
    return [python or sys.executable, "-m", "pip", "--disable-pip-version-check", "list", "--local", "--format=freeze"]


def nvidia_smi_cmd() -> List[str]:
    return ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]


def cpu_model(cpuinfo: str = "/proc/cpuinfo") -> str:
    """First ``model name`` line of /proc/cpuinfo (what ``grep -m1 'model name'`` returned)."""
    try:
        for line in Path(cpuinfo).read_text().splitlines():
            if "model name" in line:
                return line.strip()
    except OSError as e:
        return f"unavailable: {e}"
    return "unavailable: no 'model name' line"


def ram_line() -> str:
    """Second line of ``free -g`` (what ``free -g | head -2 | tail -1`` returned)."""
    out = sh(["free", "-g"])
    lines = out.splitlines()
    return lines[1] if len(lines) >= 2 and not out.startswith("unavailable") else out


def main() -> None:
    import joblib
    import numpy
    import pandas
    import scipy
    import sklearn
    import threadpoolctl
    import torch
    import torchvision

    env = {
        "captured": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "executable": sys.executable, "prefix": sys.prefix, "platform": platform.platform(),
        "base_interpreter_source": "~/miniconda3/envs/comfyui/bin/python3.10 (venv created with --system-site-packages)",
        "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
        "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__,
        "cuda_runtime_torch": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "nvidia_smi": sh(nvidia_smi_cmd()),
        "cpu_count": os.cpu_count(), "cpu_model": cpu_model(),
        "ram": ram_line(),
        "threadpools": threadpoolctl.threadpool_info(),
        "venv_local_packages": sh(pip_list_cmd()),
        "env_vars": {k: os.environ.get(k) for k in ("TORCH_HOME", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "JOBLIB_TEMP_FOLDER", "PROBE_WORK")},
    }
    (WORK / "outputs").mkdir(exist_ok=True)
    (WORK / "outputs" / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps({k: v for k, v in env.items() if k not in ("threadpools",)}, indent=1))


if __name__ == "__main__":
    main()
