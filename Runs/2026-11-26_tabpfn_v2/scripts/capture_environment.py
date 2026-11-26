"""Write outputs/environment.txt: interpreter, GPU, torch/CUDA, tabpfn, pip freeze, package source.

Run with the venv interpreter on the GPU server. `pip freeze` is recorded twice: everything the
interpreter can import (the venv was created with --system-site-packages from an existing
conda env so its CUDA torch could be reused) and only what was installed into the venv itself.

    python Runs/2026-11-26_tabpfn_v2/scripts/capture_environment.py
"""

from __future__ import annotations

import datetime as dt
import importlib.metadata as metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def run(*cmd: str) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    return (done.stdout + done.stderr).strip()


def section(title: str, body: str) -> str:
    return f"\n===== {title} =====\n{body}\n"


def main() -> None:
    import torch

    out = common.RUN_DIR / "outputs" / "environment.txt"
    py = sys.executable
    text = f"Captured {dt.datetime.now().astimezone().isoformat(timespec='seconds')}\n"
    text += section("host", f"{platform.node()}\n{platform.platform()}")
    text += section("python", f"{sys.version}\nexecutable: {py}\nprefix: {sys.prefix}\n"
                    f"venv pyvenv.cfg:\n{Path(sys.prefix, 'pyvenv.cfg').read_text()}")
    text += section("gpu", run("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv"))
    text += section("torch", "\n".join([
        f"torch {torch.__version__} (file {torch.__file__})",
        f"torch.version.cuda {torch.version.cuda}",
        f"cudnn {torch.backends.cudnn.version()}",
        f"cuda available {torch.cuda.is_available()}",
        f"device 0 {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}",
        f"capability {torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}",
    ]))
    dist = metadata.distribution("tabpfn")
    text += section("tabpfn", "\n".join([
        f"version {dist.version}",
        f"location {dist.locate_file('')}",
        f"installer {(dist.read_text('INSTALLER') or '').strip()}",
        f"direct_url.json {dist.read_text('direct_url.json')}",
        "source: PyPI wheel tabpfn-10.2.0-py3-none-any.whl (pip install tabpfn; see pip_install log)",
    ]))
    text += section("env vars", "\n".join(
        f"{k}={os.environ.get(k)}" for k in
        ("TABPFN_V2_CKPT_DIR", "HF_ENDPOINT", "HF_HOME", "CUDA_VISIBLE_DEVICES", "TABPFN_MODEL_CACHE_DIR")))
    text += section("pip freeze (all importable, incl. system-site-packages of the base conda env)",
                    run(py, "-m", "pip", "freeze"))
    text += section("pip freeze --local (installed into this venv only)",
                    run(py, "-m", "pip", "freeze", "--local"))
    text += section("pip show tabpfn", run(py, "-m", "pip", "show", "tabpfn"))
    out.write_text(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
