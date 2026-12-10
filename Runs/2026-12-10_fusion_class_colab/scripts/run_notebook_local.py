#!/usr/bin/env python3
"""Run the fusion notebook's code cells top to bottom in a plain Python process (no Jupyter kernel) on SYNTHETIC inputs only.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), 2026-12-10; see README.md.
Revision 2026-12-10 (editor: a second Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort not verified): the notebook no longer uses Google
Drive, so the Drive mock is gone and `google.colab.files.upload` / `files.download` are mocked instead (see below).

What it does: mocks `google.colab.files` (`upload()` hands back the bytes of the given SYNTHETIC embedding like the browser file picker; `download()` records the file and
copies it to `<workdir>/downloads`), redirects every `/content/...` path of the notebook (the embedded-bundle restore, the uploaded embedding, the run folder, the output zip)
into a temporary directory, and executes the code cells in one namespace.  Cells' printed output is captured.  Where `torch` is not installed it installs the numpy stand-in
`tests/standin_torch.py` (plumbing only).  The mock is also left in the namespace as `ns["_colab_files_mock"]` (its `upload_calls` and `downloads`).
`embedding_source="path"` runs the notebook's non-Colab option instead: the runner rewrites the `EMBEDDING_SOURCE` / `EMBEDDING_PATH` lines of the upload cell to read the
synthetic embedding where it is.  There is no `google.colab.drive` mock: a notebook that tried to mount Drive would fail here.

HARD GUARD (the notebook fits models; real-data fits are Colab-only): the runner refuses (RealDataRefused, exit code 2), before executing any cell, unless BOTH
  * the bundle embedded in the notebook has `"synthetic": true` in its receipt.json, and
  * every embedding file it may hand to the notebook (the one pointed at, and any extra file the mock picker is told to upload) is a npz carrying `synthetic = True` and is not a
    real project file (not below the repository's `Runs/` or `Models/`).
So the real notebook (real bundle) and the real frozen embedding can never be executed by this script.

Usage:  python3 scripts/run_notebook_local.py --notebook NB.ipynb --embedding SYNTHETIC_EMBEDDING.npz --workdir DIR [--embedding-source upload|path] [--standin-torch]
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import re
import shutil
import sys
import time
import traceback
import types
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]


class RealDataRefused(RuntimeError):
    pass


def embedded_bundle_receipt(nb: dict) -> dict:
    """The receipt.json of the bundle embedded in the notebook's form cell (only that string is evaluated, no other cell)."""
    for cell in nb["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if cell["cell_type"] == "code" and "embedded_bundle" in src:
            head = src.split("\narchive = ")[0]
            ns: dict = {}
            exec(compile(head, "<embedded-bundle>", "exec"), ns)                 # imports and one parenthesised string literal
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["embedded_bundle"]))) as z:
                return json.loads(z.read("receipt.json"))
    raise RealDataRefused("the notebook has no embedded bundle; refusing")


def embedding_is_synthetic(path: Path) -> bool:
    path = Path(path).resolve()
    for forbidden in (ROOT / "Runs", ROOT / "Models"):
        try:
            path.relative_to(forbidden.resolve())
            return False
        except ValueError:
            pass
    try:
        with np.load(path, allow_pickle=False) as z:
            return "synthetic" in z.files and bool(z["synthetic"])
    except Exception:                                                              # noqa: BLE001 (an unreadable file is not synthetic)
        return False


def check_guard(nb: dict, embedding: Path) -> None:
    receipt = embedded_bundle_receipt(nb)
    if receipt.get("synthetic") is not True:
        raise RealDataRefused("the notebook's embedded bundle is not marked synthetic: real-data runs are Colab-only")
    if not embedding_is_synthetic(embedding):
        raise RealDataRefused(f"{embedding} is not a synthetic embedding (needs a `synthetic` flag and must not be a project file): real-data runs are Colab-only")


class ColabFilesMock:
    """`google.colab.files` stand-in: `upload()` returns {file name: bytes} like the browser picker; `download(path)` records the call and keeps a copy."""

    def __init__(self, uploads, download_dir: Path):
        self.uploads = [Path(u) for u in uploads]
        self.download_dir = Path(download_dir)
        self.upload_calls = 0
        self.printed_before_upload: list = []              # the cell's output so far, each time the picker "opens"
        self.downloads: list = []

    def upload(self, *args, **kwargs):
        self.upload_calls += 1
        self.printed_before_upload.append(sys.stdout.getvalue() if hasattr(sys.stdout, "getvalue") else "")
        return {u.name: u.read_bytes() for u in self.uploads}

    def download(self, filename):
        path = Path(filename)
        assert path.is_file(), f"files.download of a missing file: {filename}"
        self.download_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, self.download_dir / path.name)
        self.downloads.append(path)


def install_colab_mock(mock: ColabFilesMock) -> None:
    """Install a minimal `google.colab` whose `files` is ``mock``.  There is deliberately no `drive` attribute."""
    colab = types.ModuleType("google.colab")
    colab.files = mock
    google = types.ModuleType("google")
    google.colab = colab
    sys.modules.update({"google": google, "google.colab": colab})


def set_option(src: str, name: str, value) -> str:
    """Rewrite the single top-level line `NAME = ...` of a cell (the notebook's own option lines) to `NAME = <json value>`."""
    pattern = re.compile(rf"^{name} = .*$", re.MULTILINE)
    assert len(pattern.findall(src)) == 1, f"option {name} not found exactly once"
    return pattern.sub(lambda m: f"{name} = {json.dumps(value)}", src, count=1)


def cell_source(cell) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def run_cell_source(src: str, index: int, ns: dict, content: Path) -> str:
    """Execute one cell's source in ``ns`` with `/content/` redirected into ``content``; returns what it printed (re-raises its exception)."""
    src = src.replace("/content/", f"{content}/")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(compile(src, f"<cell {index}>", "exec"), ns)
        except BaseException:                                                      # noqa: BLE001
            buf.write(traceback.format_exc())
            raise
        finally:
            ns["_runner_last_output"] = buf.getvalue()
    return buf.getvalue()


def run_notebook(nb: dict, embedding: Path, workdir: Path, standin_torch: bool = False, max_cell: int | None = None, quiet: bool = True,
                 embedding_source: str = "upload", uploads=None, mock_colab: bool = True):
    """Execute the notebook's code cells in order.  Returns (namespace, captured outputs per cell index, content_root).

    ``embedding_source``: "upload" (the notebook's default; the mock picker uploads ``uploads``, by default just ``embedding``) or "path" (the notebook reads ``embedding`` in place).
    ``mock_colab=False`` installs nothing (the caller controls `sys.modules`, e.g. to test a run outside Colab).  Every file that may reach the notebook must be synthetic."""
    uploads = [embedding] if uploads is None else list(uploads)
    check_guard(nb, Path(embedding))
    for extra in uploads:
        if not embedding_is_synthetic(Path(extra)):
            raise RealDataRefused(f"{extra} is not a synthetic embedding: real-data runs are Colab-only")
    assert embedding_source in ("upload", "path")
    workdir = Path(workdir)
    content = workdir / "content"
    content.mkdir(parents=True, exist_ok=True)
    mock = ColabFilesMock(uploads, workdir / "downloads")
    if mock_colab:
        install_colab_mock(mock)
    try:
        if standin_torch:
            raise ImportError("stand-in requested")
        import torch  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(RUN / "tests"))
        import standin_torch as S

        S.install()
    ns: dict = {"__name__": "__main__", "_colab_files_mock": mock}
    outputs = {}
    n_redirected = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        if max_cell is not None and i > max_cell:
            break
        src = cell_source(cell)
        if embedding_source == "path" and "EMBEDDING_SOURCE = " in src:
            src = set_option(set_option(src, "EMBEDDING_SOURCE", "path"), "EMBEDDING_PATH", str(Path(embedding).resolve()))
        n_redirected += src.count("/content/")
        t0 = time.time()
        try:
            outputs[i] = run_cell_source(src, i, ns, content)
        except BaseException:                                                      # noqa: BLE001
            outputs[i] = ns.get("_runner_last_output", "")
            if not quiet:
                print(f"--- cell {i} FAILED\n{outputs[i][-3000:]}")
            raise
        if not quiet:
            print(f"--- cell {i}: {time.time() - t0:.1f}s\n{outputs[i][-1500:]}")
    assert n_redirected > 0, "no /content path was redirected: the notebook's paths changed"
    return ns, outputs, content


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, required=True)
    ap.add_argument("--embedding", type=Path, required=True, help="a SYNTHETIC embedding npz (refused otherwise)")
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--embedding-source", choices=("upload", "path"), default="upload", help="upload: the mock file picker hands over --embedding; path: the notebook reads it in place")
    ap.add_argument("--standin-torch", action="store_true")
    ap.add_argument("--max-cell", type=int, default=None)
    a = ap.parse_args(argv)
    nb = json.loads(a.notebook.read_text())
    try:
        ns, outputs, content = run_notebook(nb, a.embedding, a.workdir, a.standin_torch, a.max_cell, quiet=False, embedding_source=a.embedding_source)
    except RealDataRefused as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        sys.exit(2)
    print("notebook finished; outputs under", ns.get("run_dir"), "| zip downloaded to", [str(d) for d in ns["_colab_files_mock"].downloads])


if __name__ == "__main__":
    main()
