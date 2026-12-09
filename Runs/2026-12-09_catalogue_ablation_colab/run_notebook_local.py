#!/usr/bin/env python3
"""Run `Catalogue_Ablation.ipynb` top to bottom in a plain Python process (no Jupyter kernel) and save an executed copy.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

Why: the local check of this run was done where a Jupyter kernel could not be started (the sandbox refused its sockets).  This runner executes
the notebook's code cells in order in ONE namespace (exactly the code Colab would run), captures what each cell prints, replaces
`IPython.display` by a small stand-in so that `Markdown` and `Image` outputs appear as text, and writes an executed notebook whose cell
outputs are those captured streams.  Standard library only (so it also runs in a bare runtime).  Not a replacement for running the notebook in
Colab: `google.colab` calls (upload, Drive, download) are not exercised (`ZIP_SOURCE = "path"` through `ABL_INPUT_ZIP`).

Usage:  ABL_INPUT_ZIP=... ABL_WORKDIR=... [ABL_SMOKE=1] [ABL_ALLOW_NO_LGBM=1] python3 run_notebook_local.py --out executed.ipynb [--max-cell N]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, default=HERE / "Catalogue_Ablation.ipynb")
    ap.add_argument("--out", type=Path, required=True, help="executed notebook to write")
    ap.add_argument("--max-cell", type=int, default=None, help="stop after this cell index (partial run; used by the tests)")
    a = ap.parse_args(argv)

    nb = json.loads(a.notebook.read_text())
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
    nb["metadata"]["executed_with"] = f"run_notebook_local.py (plain Python {sys.version.split()[0]}, no Jupyter kernel), {time.strftime('%Y-%m-%d %H:%M:%S')}"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"executed notebook written to {a.out}; total {time.time() - t_all:.0f}s; status {'FAILED' if status else 'ok'}")
    sys.exit(status)


if __name__ == "__main__":
    main()
