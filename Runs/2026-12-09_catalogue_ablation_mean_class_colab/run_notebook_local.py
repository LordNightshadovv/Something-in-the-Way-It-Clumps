#!/usr/bin/env python3
"""Run `Catalogue_MeanClass_Ablation.ipynb` top to bottom in a plain Python process (no Jupyter kernel) and save an executed copy.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

Why: to exercise the notebook's plumbing locally on a SYNTHETIC input zip (invented rows, built by `tests/synth.py`; the receipt says `"synthetic": true`),
with a stand-in `lightgbm` module where LightGBM is not installed.  This runner executes the notebook's code cells in order in ONE namespace (exactly the
code Colab would run), captures what each cell prints, replaces `IPython.display` by a small stand-in so that `Markdown` and `Image` outputs appear as
text, and writes an executed notebook whose cell outputs are those captured streams.  Not a replacement for running the notebook in Colab: `google.colab`
calls (upload, Drive, download) are not exercised (`ZIP_SOURCE = "path"` through `ABL_INPUT_ZIP`).

HARD GUARD: the notebook fits models.  On a REAL input zip (its receipt does not say `"synthetic": true`) this runner refuses to execute any cell from the
first one that fits (the early compatibility check, which fits on real rows) onwards; only the verification cells may be run there (`--max-cell` below
the first fitting cell).  The real zip is meant to be run on Colab only.

Usage:  ABL_INPUT_ZIP=... ABL_WORKDIR=... [ABL_SMOKE=1] [ABL_ALLOW_NO_LGBM=1] python3 run_notebook_local.py --out executed.ipynb [--max-cell N] [--notebook NB]
        [--standin-lightgbm]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
import types
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
FIT_MARKER = "P.compat_smoke("          # the first cell that fits anything


def install_display_standin():
    class Markdown:
        def __init__(self, data):
            self.data = data

    class Image:
        def __init__(self, filename=None, **kw):
            self.filename = filename

    def display(*objs, **kw):
        for o in objs:
            if isinstance(o, Markdown):
                print(o.data)
            elif isinstance(o, Image):
                print(f"[image {o.filename}]")
            else:
                print(o)

    mod = types.ModuleType("IPython.display")
    mod.Markdown, mod.Image, mod.display = Markdown, Image, display
    pkg = types.ModuleType("IPython")
    pkg.display = mod
    pkg.get_ipython = lambda: None                      # matplotlib asks for it when "IPython" is in sys.modules
    sys.modules["IPython"] = pkg
    sys.modules["IPython.display"] = mod


def zip_is_synthetic(path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("receipt.json")).get("synthetic") is True
    except Exception:                                   # noqa: BLE001 (an unreadable zip is not synthetic)
        return False


def first_fit_cell(nb) -> int:
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and FIT_MARKER in ("".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]):
            return i
    raise RuntimeError("the notebook has no cell that fits; the guard cannot be applied")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, default=HERE / "Catalogue_MeanClass_Ablation.ipynb")
    ap.add_argument("--out", type=Path, required=True, help="executed notebook to write")
    ap.add_argument("--max-cell", type=int, default=None, help="stop after this cell index (partial run)")
    ap.add_argument("--standin-lightgbm", action="store_true", help="put the tests' stand-in `lightgbm` module in sys.modules (plumbing only)")
    a = ap.parse_args(argv)

    nb = json.loads(a.notebook.read_text())
    zip_env = os.environ.get("ABL_INPUT_ZIP")
    limit = first_fit_cell(nb)
    if not (zip_env and zip_is_synthetic(zip_env)):
        if a.max_cell is None or a.max_cell >= limit:
            print(f"REFUSING: the input zip ({zip_env!r}) is not marked synthetic. The notebook fits models (from cell {limit} on), and real-data fits are "
                  f"not allowed locally. Run the real zip on Colab, or pass --max-cell < {limit} to run the verification cells only.", file=sys.stderr)
            sys.exit(2)
    if a.standin_lightgbm:
        sys.path.insert(0, str(HERE / "tests"))
        import standin_lightgbm
        standin_lightgbm.install()
    install_display_standin()
    ns = {"__name__": "__main__"}
    status = 0
    t_all = time.time()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        if a.max_cell is not None and i > a.max_cell:
            break
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        buf = io.StringIO()
        t0 = time.time()
        err = None
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(compile(src, f"<cell {i}>", "exec"), ns)
            except BaseException as e:                              # noqa: BLE001 (reported, then the run stops)
                err = e
                traceback.print_exc(file=buf)
        text = buf.getvalue()
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": text.splitlines(True)}] if text else []
        cell["execution_count"] = i
        print(f"--- cell {i}: {time.time() - t0:.1f}s{'  ERROR ' + type(err).__name__ if err else ''}", flush=True)
        print(text if len(text) < 4000 else text[:2000] + "\n[...]\n" + text[-2000:], flush=True)
        if err is not None:
            status = 1
            break
    nb["metadata"]["executed_with"] = (f"run_notebook_local.py (plain Python {sys.version.split()[0]}, no Jupyter kernel), {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                                       f"input zip synthetic: {bool(zip_env and zip_is_synthetic(zip_env))}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"executed notebook written to {a.out}; total {time.time() - t_all:.0f}s; status {'FAILED' if status else 'ok'}")
    sys.exit(status)


if __name__ == "__main__":
    main()
