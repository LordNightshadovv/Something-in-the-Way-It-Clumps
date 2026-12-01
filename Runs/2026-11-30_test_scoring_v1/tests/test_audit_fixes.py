#!/usr/bin/env python3
"""Regression tests of the 2026-12-01 audit fixes (run on the Mac: python -B tests/test_audit_fixes.py).  No partition file is opened: the checks use
synthetic frames, stub models, synthetic freeze records and the frozen VALIDATION-era files of the repository (model and freeze records, hashed only).

  1. 04 ``predict_one`` writes the ``component`` column (string dtype, equal to the input) for every family / round; 05 reads it back and
     ``labels_for`` falls back to it for clumps outside the export index; ``compare_stored`` still merges on ``clump_id`` only.
  2. 03 ``score_r2`` builds ``R2Data`` with the plan's ``buffer_arcmin`` (as ``R3Data`` does).
  3. 04 round-2 random forest classification writes ``predicted = (p > 0.5)`` (int8; the plan's hard_label_rule).
  4. ``ts_common.verify_round2_freeze`` flags a missing ``code_sha256`` file (never skips it); the three pinned originals resolve to existing, hash-equal files;
     05 hashes ``--validation-results`` into the input hashes; 05 takes one seed per scheme from the plan and fails closed without ``scheme_seeds``.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
SCRIPTS = RUN / "scripts"
sys.path.insert(0, str(SCRIPTS))
import numpy as np
import pandas as pd
import ts_common as ts


def _load(alias: str, fname: str):
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_M = {}


def m04():
    if "04" not in _M:
        _M["04"] = _load("ts_m04", "04_score_catalogue.py")
    return _M["04"]


def m05():
    if "05" not in _M:
        _M["05"] = _load("ts_m05", "05_metrics_bootstrap.py")
    return _M["05"]


# ---- stubs --------------------------------------------------------------------------------------------------------------------
class _Clf:
    def __init__(self, p):
        self.p = np.asarray(p, float)

    def predict_proba(self, X):
        return np.column_stack([1.0 - self.p, self.p])

    def predict(self, X):
        return (self.p > 0.5).astype(int)

    def predict_raw(self, X):
        return 1.0 + 0.5 * self.p + 0.9 * (self.p > 0.9)          # one value above 2 (must be clipped in ``pred``, kept in raw_prediction)


class _MIO:
    """Stand-in for tfc_modelio: returns the stub model whatever the file is."""
    def __init__(self, model):
        self.model = model

    def load_linear(self, path, sha):
        return self.model

    def load_tree(self, path, sha):
        return self.model

    def apply_transform_params(self, params, X):
        return X


def _frame(n=40):
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.lognormal(size=(n, len(m04().FEATURES))), columns=m04().FEATURES)
    f.insert(0, "component", pd.Series([str(5000 + i // 3) for i in range(n)], dtype=object))      # shared components
    f.insert(0, "y", (np.arange(n) % 2).astype(float))
    f.insert(0, "clump_id", pd.Series([str(7000 + i) for i in range(n)], dtype=object))
    return f


def _p(n=40):
    p = np.linspace(0.02, 0.98, n)
    p[n // 2] = 0.5                                              # the tie: p > 0.5 is False
    return p


def _model_dict(tmp: Path, family, rnd, task, transform=None):
    mf = tmp / f"{family}_{rnd}_{task}.bin"
    mf.write_bytes(b"stub")
    sc = tmp / f"{family}_{rnd}_{task}.json"
    sc.write_text(json.dumps({"transform": transform or {}}))
    return {"family": family, "round": rnd, "model_file": mf, "sidecar": sc}, hashlib.sha256(b"stub").hexdigest()


# ---- 1 + 3: 04 predict_one ------------------------------------------------------------------------------------------------------
def test_predict_one_component_and_hard_labels():
    M = m04()
    n, frame, p = 40, _frame(), _p()
    import joblib
    real_joblib_load, real_frozen = joblib.load, M._frozen_model_module
    fake_lgb = type(sys)("lightgbm")
    fake_lgb.Booster = lambda model_file: type("B", (), {"predict": lambda self, X: p * 2.5 if "mean_class" in str(model_file) else p})()
    old_lgb = sys.modules.get("lightgbm")
    sys.modules["lightgbm"] = fake_lgb
    try:
        joblib.load = lambda path: _Clf(p)
        M._frozen_model_module = lambda: None
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            cases = [("linear", "r3", "presence"), ("random_forest", "r3", "presence"), ("random_forest", "r2", "presence"),
                     ("random_forest", "r2", "binary_class"), ("random_forest", "r2", "mean_class"), ("lightgbm", "r3", "presence"),
                     ("lightgbm", "r2", "mean_class"), ("lightgbm", "r2", "binary_class")]
            for fam, rnd, task in cases:
                tr = {"usable_features": [], "scaler_mean": [], "scaler_scale": [], "features_": []} if rnd == "r2" else {}
                md, sha = _model_dict(tmp, fam, rnd, task, tr)
                out = M.predict_one(md, frame, task, sha, _MIO(_Clf(p)))
                tag = f"{fam}/{rnd}/{task}"
                assert "component" in out.columns, f"{tag}: no component column"
                assert out["component"].tolist() == frame["component"].tolist() and all(isinstance(v, str) for v in out["component"]), tag
                assert out["clump_id"].tolist() == frame["clump_id"].tolist() and np.array_equal(out["y"].to_numpy(), frame["y"].to_numpy()), tag
                if task != "mean_class":
                    assert "predicted" in out.columns, f"{tag}: no hard label"
                    assert np.array_equal(out["predicted"].to_numpy(), (p > 0.5).astype(np.int8)), f"{tag}: predicted != (p > 0.5)"
                    assert out["predicted"].dtype == np.int8, (tag, out["predicted"].dtype)
                else:
                    assert (out["pred"].to_numpy() <= 2.0).all() and (out["pred"].to_numpy() >= 1.0).all()
                    assert out["raw_prediction"].max() > 2.0, "raw_prediction must stay unclipped"
    finally:
        joblib.load, M._frozen_model_module = real_joblib_load, real_frozen
        if old_lgb is None:
            sys.modules.pop("lightgbm", None)
        else:
            sys.modules["lightgbm"] = old_lgb


def test_component_downstream_05_and_compare_stored():
    """CSV round trip as written by 04 (``%.17g``, no dtype) -> 05.read_pred keeps the component as a string; labels_for uses it for clumps outside
    the export index and the index's cluster_id otherwise; compare_stored (merge on clump_id only) is unaffected by the extra column."""
    M4, M5 = m04(), m05()
    frame, p = _frame(), _p()
    with tempfile.TemporaryDirectory() as t:
        md, sha = _model_dict(Path(t), "random_forest", "r2", "binary_class")
        import joblib
        old = (joblib.load, M4._frozen_model_module)
        joblib.load, M4._frozen_model_module = (lambda path: _Clf(p)), (lambda: None)
        try:
            pred = M4.predict_one(md, frame, "binary_class", sha, _MIO(_Clf(p)))
        finally:
            joblib.load, M4._frozen_model_module = old
        f = Path(t) / "pred.csv"
        pred.to_csv(f, index=False, float_format="%.17g")
        d = M5.read_pred(f, "binary_class")
        assert d["component"].tolist() == frame["component"].tolist() and d["component"].map(type).eq(str).all()
        ids = d.clump_id.to_numpy()
        # outside the index (empty lookups): the component is the cluster label; inside: the index's cluster_id wins
        lab = M5.labels_for(ids, "A", {}, d["component"].to_numpy())
        assert lab["cluster"] is not None and lab["cluster"].tolist() == frame["component"].tolist()
        assert M5.labels_for(ids, "A", {}, None)["cluster"] is None                         # the old behaviour: no component, no cluster scheme
        look = {"A": (pd.Series(np.arange(len(ids)) % 4, index=ids), pd.Series(np.zeros(len(ids), int), index=ids))}
        assert M5.labels_for(ids, "A", look, d["component"].to_numpy())["cluster"].tolist() == (np.arange(len(ids)) % 4).tolist()
        # compare_stored against a real stored (validation-era) reference file, merged on clump_id only; the component column must not matter
        refp = ts.R2SAVE / "outputs/cat_preds_refit/shared_A__binary_class__random_forest.csv"
        ref = pd.read_csv(refp, dtype={"clump_id": str}, float_precision="round_trip")
        mine = pd.DataFrame({"clump_id": ref.clump_id, "y": ref.y, "component": ["c" + str(i % 7) for i in range(len(ref))],
                             "pred": ref.probability_class_1, "probability_class_1": ref.probability_class_1,
                             "predicted": (ref.probability_class_1 > 0.5).astype(np.int8)})
        rec = M4.compare_stored(mine, {"ref": refp, "ref_col": "probability_class_1"})
        assert rec["status"] == "compared" and rec["max_abs_diff"] == 0.0 and rec["n_reference_ids_missing_from_prediction"] == 0 and rec["y_equal"], rec


# ---- 2: 03 buffer ---------------------------------------------------------------------------------------------------------------
def test_score_r2_passes_plan_buffer():
    M3 = _load("ts_m03", "03_score_image.py")
    seen = {}

    class _Rec:
        def __init__(self, *args, **kw):
            seen["args"], seen["kw"] = args, kw
            self.files = {}

    M3.R2Data = _Rec
    ctx = type("C", (), {"partition": "validation", "plan": {"buffer_arcmin": 7}})()
    a = argparse.Namespace(r2_layout="v2", export_dir_r2="E2", export_dir="E", features_dir_r2=None, features_dir="F")
    out, files = M3.score_r2([], a, ctx, lambda p: "h", {})
    assert out == [] and seen["args"][:4] == ("E2", "F", "v2", "validation"), seen
    assert seen["args"][5:] == (7,) and not seen["kw"], seen                     # the sixth positional argument is the plan's buffer
    src = (SCRIPTS / "03_score_image.py").read_text()
    assert re.search(r"R3Data\([^\n]*ctx\.plan\[\"buffer_arcmin\"\]\)", src) and re.search(r"R2Data\([^\n]*ctx\.plan\[\"buffer_arcmin\"\]\)", src)


# ---- 4a: round-2 freeze ---------------------------------------------------------------------------------------------------------
def _with_patched(attrs: dict, fn):
    old = {k: getattr(ts, k) for k in attrs}
    for k, v in attrs.items():
        setattr(ts, k, v)
    try:
        return fn()
    finally:
        for k, v in old.items():
            setattr(ts, k, v)


def test_round2_freeze_flags_missing_code_files():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "save/scripts").mkdir(parents=True)
        (root / "save/scripts/present.py").write_text("x = 1\n")
        sha = ts.sha256_file(root / "save/scripts/present.py")
        rec = root / "FROZEN.json"
        rec.write_text(json.dumps({"models": {}, "code_sha256": {"present.py": sha}}))
        ok = _with_patched({"R2_FROZEN": rec, "R2SAVE": root / "save", "ROOT": root}, ts.verify_round2_freeze)
        assert ok["n_hashes"] == 1
        # (a) a plain listed file that is absent
        rec.write_text(json.dumps({"models": {}, "code_sha256": {"present.py": sha, "gone.py": "0" * 64}}))
        # (b) a pinned original that is absent (would have been skipped before the fix)
        for extra in ("gone.py", "frozen_model.py"):
            rec.write_text(json.dumps({"models": {}, "code_sha256": {"present.py": sha, extra: "0" * 64}}))
            try:
                _with_patched({"R2_FROZEN": rec, "R2SAVE": root / "save", "ROOT": root}, ts.verify_round2_freeze)
            except ts.FreezeError as e:
                assert "missing" in str(e) and "code" in str(e), str(e)
            else:
                raise AssertionError(f"a missing code_sha256 file ({extra}) was not flagged")
        # a differing hash is still flagged
        rec.write_text(json.dumps({"models": {}, "code_sha256": {"present.py": "1" * 64}}))
        try:
            _with_patched({"R2_FROZEN": rec, "R2SAVE": root / "save", "ROOT": root}, ts.verify_round2_freeze)
        except ts.FreezeError as e:
            assert "differs" in str(e)
        else:
            raise AssertionError("a differing code hash was not flagged")


def test_round2_freeze_real_record_all_code_resolved():
    d = json.loads(ts.R2_FROZEN.read_text())
    assert len(d["code_sha256"]) == 6
    for name, h in d["code_sha256"].items():
        p = ts.round2_code_path(name)
        assert p.is_file(), f"{name}: expected at {p}"
        assert ts.sha256_file(p) == h, f"{name}: hash differs"
    r = ts.verify_round2_freeze()
    n_models = sum(len(m["files"]) for m in d["models"].values())
    assert r["n_hashes"] == n_models + 6, (r, n_models)                  # every code entry is hashed (none skipped)


# ---- 4b / 4c: 05 ----------------------------------------------------------------------------------------------------------------
def test_05_hashes_validation_results():
    src = (SCRIPTS / "05_metrics_bootstrap.py").read_text()
    assert re.search(r"if a\.validation_results:\s*\n\s*ctx\.hash_input\(\"validation_results\", a\.validation_results\)", src)


def test_05_scheme_seeds_from_plan():
    M5 = m05()
    plan, _ = ts.load_plan()
    bs = plan["bootstrap"]
    assert bs["scheme_seeds"] == {"cluster": 20261201, "iid": 20261202}
    s = M5.scheme_seeds_from_plan(bs, ["cluster", "iid"])
    assert s["cluster"] == 20261201 and s["iid"] == 20261202 and s["cluster"] != s["iid"]
    assert s["tile"] == int(bs["seed"]) + 2 == 20261203                      # tile (unused by the plan) = plan seed + 2
    assert M5.scheme_seeds_from_plan(bs, ["cluster", "iid", "tile"])["tile"] == 20261203
    # taken from the plan, not hard-coded
    other = dict(bs, scheme_seeds={"cluster": 11, "iid": 22}, seed=100)
    s2 = M5.scheme_seeds_from_plan(other, ["cluster", "iid"])
    assert (s2["cluster"], s2["iid"], s2["tile"]) == (11, 22, 102)
    # fail closed
    for bad in (dict(bs, scheme_seeds=None), {k: v for k, v in bs.items() if k != "scheme_seeds"}, dict(bs, scheme_seeds={})):
        try:
            M5.scheme_seeds_from_plan(bad, ["cluster", "iid"])
        except SystemExit as e:
            assert "scheme_seeds" in str(e)
        else:
            raise AssertionError("a plan without scheme_seeds was accepted")
    try:
        M5.scheme_seeds_from_plan(dict(bs, scheme_seeds={"cluster": 1}), ["cluster", "iid"])
    except SystemExit as e:
        assert "iid" in str(e)
    else:
        raise AssertionError("a scheme without a seed was accepted")


def test_05_seeds_reach_the_outputs():
    """The per-scheme seeds reach the bootstrap draws (different resamples per scheme) and the ``seed_<scheme>`` columns of the pair rows."""
    M5 = m05()
    plan, _ = ts.load_plan()
    seeds = M5.scheme_seeds_from_plan(plan["bootstrap"], ["cluster", "iid"])
    rng = np.random.default_rng(1)
    n = 60
    y = (rng.random(n) < 0.4).astype(float)
    models = {"a": [[np.clip(y * 0.5 + rng.random(n) * 0.5, 0.01, 0.99)]], "b": [[np.clip(rng.random(n), 0.01, 0.99)]]}
    labels = {"cluster": np.repeat(np.arange(n // 3), 3), "iid": None}
    res = M5.evaluate_group("presence", y, models, labels, 50, seeds, ["cluster", "iid"])
    rows = M5.pair_rows(res, "presence", [("x", "secondary", "a", "b")], {}, 50, seeds)
    assert {r["seed_cluster"] for r in rows} == {20261201} and {r["seed_iid"] for r in rows} == {20261202}
    W = M5.make_weights(n, labels, 5, seeds, ["cluster", "iid"])
    W_same = M5.make_weights(n, labels, 5, {"cluster": 20261201, "iid": 20261201}, ["cluster", "iid"])
    assert not np.array_equal(W["iid"], W_same["iid"]) and np.array_equal(W["cluster"], W_same["cluster"])


if __name__ == "__main__":
    for f in (test_predict_one_component_and_hard_labels, test_component_downstream_05_and_compare_stored, test_score_r2_passes_plan_buffer,
              test_round2_freeze_flags_missing_code_files, test_round2_freeze_real_record_all_code_resolved, test_05_hashes_validation_results,
              test_05_scheme_seeds_from_plan, test_05_seeds_reach_the_outputs):
        f()
        print("ok", f.__name__)
