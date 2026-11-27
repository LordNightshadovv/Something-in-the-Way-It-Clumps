"""v2 check, step 10 (item 5) -- SEPARATE, CLEARLY LABELLED EXCEPTION TO INDEPENDENCE.

As authorised by the coordinator, this step imports Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py ONCE (one process) only to call
load_inputs on training/validation, and compares its output with my own construction (own_input.py: own nearest-valid fill, my recomputed
normalization constants from v09).  The source of model_input_v2.py was not opened by me; only signatures and attribute names are introspected.
Bytecode writing is disabled.  load_inputs is NEVER called with the test partition and allow_test is never passed; no test y_ file is read.
Run: python -B -I v10_IMPORT_STEP_loader.py       Writes v10_loader_check.json
"""
import importlib.util, inspect, json, os, sys, time
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xlib as X
import own_input as O

os.chdir(X.P)
SCRIPTS = X.V2OUT.replace("/outputs", "/scripts")
sys.path.insert(0, SCRIPTS)
spec = importlib.util.spec_from_file_location("model_input_v2", SCRIPTS + "/model_input_v2.py")
mod = importlib.util.module_from_spec(spec); sys.modules["model_input_v2"] = mod
spec.loader.exec_module(mod)
LI = mod.load_inputs
R = {"label": "IMPORT STEP: run's model_input_v2.load_inputs called on train/validation only; source not read by me"}
sig = inspect.signature(LI)
R["load_inputs_signature"] = str(sig)
R["public_functions"] = [n for n in dir(mod) if not n.startswith("_") and callable(getattr(mod, n)) and getattr(getattr(mod, n), "__module__", "") == "model_input_v2"]
par = pd.read_csv(X.PARENTS); allids = par.clump_id.values
M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv"); SP = pd.read_csv(X.EVID + "/v07_my_split_table.csv")
CAT = X.V2OUT + "/catalogue_inputs"
t0 = time.time()
rng = np.random.default_rng(20261130)
tv_B = {p: pd.read_csv("%s/B/ids_%s_buffer_0arcmin.csv" % (CAT, p)).clump_id.values for p in ("train", "validation")}
filled = set(int(c) for c in M[M.B_pass & ~M.strict_coverage].clump_id)
samp = {"train": sorted(set(rng.choice(tv_B["train"], 200, replace=False).tolist())), "validation": sorted(set(rng.choice(tv_B["validation"], 100, replace=False).tolist()))}
R["sample_sizes"] = {p: len(v) for p, v in samp.items()}
R["filled_under_B_clumps_in_partition"] = {p: int(np.isin(tv_B[p], list(filled)).sum()) for p in tv_B}
R["filled_clumps_in_random_sample"] = {p: int(sum(c in filled for c in samp[p])) for p in samp}
LAB = {"presence": ("cell_D__has_detected_yso", "cell_D__eligible_presence"), "binary_class": ("cell_D__binary_class", "cell_D__eligible_binary_class"),
       "mean_class": ("cell_D__mean_class", "cell_D__eligible_mean_class_regression")}
attrs_logged = {}


def attr(o, *names):
    for n in names:
        if hasattr(o, n):
            return getattr(o, n)
    return None


def run(sample, buffer, partition, task, drop_e=False, drop_v=False, tag=""):
    key = "%s/%d/%s/%s/dropE=%s/dropV=%s" % (sample, buffer, partition, task, drop_e, drop_v)
    d = {}
    try:
        kw = dict(sample=sample, buffer=buffer, partition=partition, task=task)
        if "drop_ellipse" in sig.parameters: kw["drop_ellipse"] = drop_e
        if "drop_validity" in sig.parameters: kw["drop_validity"] = drop_v
        li = LI(**kw)
    except Exception as ex:  # noqa: BLE001
        R.setdefault("errors", {})[key] = repr(ex)[:300]
        return
    if not attrs_logged:
        attrs_logged["attrs"] = {n: type(getattr(li, n)).__name__ + (str(getattr(getattr(li, n), "shape", "")) if hasattr(getattr(li, n), "shape") else "") for n in dir(li) if not n.startswith("_") and not callable(getattr(li, n))}
        R["load_inputs_return_attributes"] = attrs_logged["attrs"]
    Xl = np.asarray(attr(li, "X")); ids = np.asarray(attr(li, "ids")).astype(np.int64); y = attr(li, "y"); ch = list(attr(li, "channels"))
    ids_f = pd.read_csv("%s/%s/ids_%s_buffer_%darcmin.csv" % (CAT, sample, partition, buffer)).clump_id.values
    yf = pd.read_csv("%s/%s/y_%s_buffer_%darcmin.csv" % (CAT, sample, partition, buffer), float_precision="round_trip")
    if task is None:
        exp_ids = ids_f; exp_y = None
    else:
        col, el = LAB[task]
        m = yf[el].values.astype(bool); exp_ids = ids_f[m]; exp_y = yf[col].values[m].astype(float)
    d["n_loader"] = int(len(ids)); d["n_expected"] = int(len(exp_ids))
    d["ids_equal_expected_order"] = bool(np.array_equal(ids, exp_ids))
    if exp_y is not None and y is not None:
        d["labels_equal"] = bool(np.array_equal(np.asarray(y).astype(float), exp_y)); d["labels_no_null"] = bool(not np.isnan(np.asarray(y).astype(float)).any())
    d["y_is_none_for_task_None"] = bool(y is None) if task is None else None
    d["n_null_labels_dropped"] = int(len(ids_f) - len(exp_ids))
    d["shape"] = list(Xl.shape); d["dtype"] = str(Xl.dtype); d["all_finite"] = bool(np.isfinite(Xl).all()); d["channels"] = ch
    rows = np.searchsorted(allids, exp_ids)
    mine, mch, nfill = O.build(sample, buffer, rows, drop_ellipse=drop_e, drop_validity=drop_v)
    d["my_channels"] = mch; d["channels_equal"] = bool(ch == mch)
    d["shape_equal"] = bool(Xl.shape == mine.shape)
    if d["shape_equal"] and d["ids_equal_expected_order"]:
        diff = np.abs(Xl.astype(np.float64) - mine.astype(np.float64))
        tol = 1e-5 * (1 + np.abs(mine.astype(np.float64)))
        d["max_abs_diff_all_rows"] = float(diff.max()); d["n_cells_over_tol_all_rows"] = int((diff > tol).sum())
        per_layer = diff.reshape(diff.shape[0], diff.shape[1], -1).max(axis=(0, 2)); d["max_abs_diff_by_layer"] = [float(v) for v in per_layer]
        in_s = np.isin(exp_ids, samp[partition]) if partition in samp else np.zeros(len(exp_ids), bool)
        d["n_sample_clumps_compared"] = int(in_s.sum()); d["sample_max_abs_diff"] = float(diff[in_s].max()) if in_s.any() else None
        d["sample_clumps_over_tol"] = [int(c) for c in exp_ids[in_s][(diff[in_s] > tol[in_s]).any(axis=(1, 2, 3))]]
        fl = np.where(nfill.sum(1) > 0)[0]
        d["n_clumps_with_fill_in_comparison"] = int(len(fl)); d["max_abs_diff_filled_clumps"] = float(diff[fl].max()) if len(fl) else None
        d["clumps_over_tol_any"] = [int(c) for c in exp_ids[(diff > tol).any(axis=(1, 2, 3))]][:20]
        # layer-level checks
        if "ELLIPSE" in ch:
            e = Xl[:, ch.index("ELLIPSE")]; d["ellipse_layer_binary"] = bool(np.isin(e, [0, 1]).all())
        if "VALIDITY" in ch:
            v = Xl[:, ch.index("VALIDITY")]; d["validity_layer_binary"] = bool(np.isin(v, [0, 1]).all())
            d["validity_zero_pixels_total_loader"] = int((v == 0).sum()); d["validity_zero_pixels_total_mine"] = int((mine[:, mch.index("VALIDITY")] == 0).sum())
            d["validity_all_ones_for_clumps_without_fill"] = bool((v[nfill.sum(1) == 0] == 1).all())
        fc = attr(li, "n_filled", "fill_counts", "filled_counts", "n_fill", "fill_count")
        if fc is not None:
            try:
                fcn = np.asarray(fc)
                d["fill_counts_attr_shape"] = list(fcn.shape)
                if fcn.shape == nfill.shape:
                    d["fill_counts_equal_mine"] = bool(np.array_equal(fcn, nfill))
                elif fcn.ndim == 1 and fcn.shape[0] == nfill.shape[0]:
                    d["fill_counts_equal_mine_sum"] = bool(np.array_equal(fcn, nfill.sum(1)))
            except Exception as ex:  # noqa: BLE001
                d["fill_counts_attr_error"] = repr(ex)[:100]
    R.setdefault("calls", {})[key] = d
    print(key, round(time.time() - t0), "s", flush=True)
    del li, Xl, mine


run("B", 0, "validation", "presence")
run("A", 0, "validation", "presence")
run("B", 0, "train", "presence")
run("A", 0, "train", "presence")
run("B", 0, "validation", "binary_class")
run("B", 0, "validation", "mean_class")
run("A", 0, "validation", "binary_class")
run("B", 0, "train", "binary_class")
run("B", 0, "validation", "presence", drop_v=True)
run("B", 0, "validation", "presence", drop_e=True)
run("B", 0, "validation", "presence", drop_e=True, drop_v=True)
run("A", 0, "validation", "presence", drop_e=True)
run("A", 0, "validation", "presence", drop_v=True)
run("B", 0, "validation", None)
run("B", 5, "train", "presence")
R["elapsed_s"] = round(time.time() - t0)
json.dump(R, open(X.EVID + "/v10_loader_check.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: v for k, v in R.items() if k != "calls"}, indent=1, default=str)[:3000])
