"""Option-B check, step 8 -- SEPARATE, CLEARLY LABELLED EXCEPTION TO INDEPENDENCE.

The coordinator asked: compare my own nearest-valid fill with the run's fill function in model_input.py ONLY IF the run exports
filled arrays; it does not (cutouts keep NaN; README: filling never changes a file).  Per the coordinator's instruction, as a
separate step, the run's model_input.py is therefore IMPORTED here, once, and compared with my own fill (own_fill.py) on the
81 recovered clumps.  Its source was not opened or printed by me; only its public names, signatures and docstrings are
introspected.  Python bytecode writing is disabled so nothing is created in the run's scripts/ directory.
Run: python -B -I b08_IMPORT_STEP_model_input_fill.py
Writes check4_import_step.json
"""
import importlib.util
import inspect
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402
from own_fill import fill_nearest  # noqa: E402

SCRIPTS = X.P + "/Runs/2026-11-25_image_cutout_option_b_v1/scripts"
R = {"label": "IMPORT STEP: run's model_input.py imported once; source not read by me"}
sys.path.insert(0, SCRIPTS)
spec = importlib.util.spec_from_file_location("model_input", SCRIPTS + "/model_input.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["model_input"] = mod
spec.loader.exec_module(mod)
api = {}
for n in dir(mod):
    if n.startswith("_"):
        continue
    o = getattr(mod, n)
    if callable(o) and getattr(o, "__module__", None) == "model_input":
        try:
            sig = str(inspect.signature(o))
        except Exception:
            sig = "?"
        doc = (inspect.getdoc(o) or "").split("\n")[0][:160]
        api[n] = dict(signature=sig, doc=doc)
R["public_api_signatures"] = api
print(json.dumps(api, indent=1))

M = pd.read_csv(X.EVID + "/b03_my_rule_table.csv").set_index("clump_id")
rec = [int(c) for c in M[(M.recovered_B) & (M.pmw_glon_deg < 47)].index]
fill_names = [n for n in api if re.search("fill", n, re.I)]
R["fill_function_names_found"] = fill_names
R["attempts"] = []
matched = None
for n in fill_names:
    fn = getattr(mod, n)
    for label, builder in (("f(img)", lambda im, v: ((im,), {})), ("f(img, valid)", lambda im, v: ((im, v), {})),
                           ("f(img, ~valid)", lambda im, v: ((im, ~v), {}))):
        okc = 0
        tot = 0
        err = None
        for cid in rec[:6]:
            with fits.open("%s/cutouts/clump_%05d.fits" % (X.OPTB_OUT, cid)) as f:
                for b in X.BANDS:
                    B = np.array(f["B%d" % b].data).astype(np.float32)
                    v = np.isfinite(B)
                    if v.all():
                        continue
                    a, k = builder(B.copy(), v.copy())
                    try:
                        res = fn(*a, **k)
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)[:120]
                        break
                    cand = [res] if isinstance(res, np.ndarray) else (list(res) if isinstance(res, (tuple, list)) else [])
                    mine = fill_nearest(B, v)
                    hit = any(isinstance(c, np.ndarray) and c.shape == (50, 50) and np.array_equal(c.astype(np.float32), mine, equal_nan=True) for c in cand)
                    tot += 1
                    okc += int(hit)
            if err:
                break
        R["attempts"].append(dict(function=n, call=label, images_tried=tot, images_equal=okc, error=err))
        if tot and okc == tot and matched is None:
            matched = (n, label, builder)
R["matched_call"] = None if matched is None else dict(function=matched[0], call=matched[1])
if matched is not None:
    fn = getattr(mod, matched[0])
    n_img = 0
    n_eq = 0
    n_px_diff = 0
    mism = []
    for cid in rec:
        with fits.open("%s/cutouts/clump_%05d.fits" % (X.OPTB_OUT, cid)) as f:
            for b in X.BANDS:
                B = np.array(f["B%d" % b].data).astype(np.float32)
                v = np.isfinite(B)
                a, k = matched[2](B.copy(), v.copy())
                res = fn(*a, **k)
                cand = [res] if isinstance(res, np.ndarray) else list(res)
                theirs = [c for c in cand if isinstance(c, np.ndarray) and c.shape == (50, 50) and c.dtype.kind == "f"][0]
                mine = fill_nearest(B, v)
                n_img += 1
                same = np.array_equal(theirs.astype(np.float32), mine, equal_nan=True)
                n_eq += int(same)
                if not same:
                    n_px_diff += int((theirs.astype(np.float32) != mine).sum())
                    mism.append((cid, b))
    R["comparison_recovered_clumps"] = dict(n_band_images=n_img, n_identical=n_eq, n_pixels_different=n_px_diff, mismatches=mism[:30])
json.dump(R, open(X.EVID + "/check4_import_step.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "public_api_signatures"}, indent=1, default=str))
