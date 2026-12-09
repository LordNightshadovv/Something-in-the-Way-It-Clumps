"""Plan revision 4: the linear model's inner-CV folds are pinned to the round-3 split.

Everything here uses SYNTHETIC data except (a) the tests of the shipped fold files, which read the train rows' components and compute
`GroupKFold` (no model is fitted), and (b) `test_real_full_set_linear_reference_with_pinned_folds`, the one real-data fit this session may run: the
full-feature-set linear model on both tasks.  See the pre-registration rule in `conftest.py`.
"""
import hashlib
import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

import abl_features as F
import abl_linear as AL
import abl_models as M
import abl_pipeline as P
import tfc_linear
from conftest import RUN, ROOT, HAVE_REPO, allow_full_set_linear_reference
from tfc_features import BASE_FEATURES, POSITIVE_SCALE_COLUMNS
from tfc_metrics import score_binary

PLAN = json.loads((RUN / "plan.json").read_text())
needs_repo = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")


# ---------------------------------------------------------------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------------------------------------------------------------
def make_rows(n_groups, seed, prefix, part):
    """Synthetic rows with the schema of the zip's data files: many groups of equal size (ties), non-padded numeric group labels."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 1, 1, 2, 2, 3, 4], size=n_groups)
    comp = np.repeat([f"{prefix}{i + 1}" for i in range(n_groups)], sizes)
    n = len(comp)
    d = {}
    for c in BASE_FEATURES:
        d[c] = np.exp(rng.normal(1.0, 1.0, n)) if c in POSITIVE_SCALE_COLUMNS else rng.normal(0.0, 1.0, n)
    miss = rng.random(n) < 0.6
    d["f70_1kpc"] = np.where(miss, np.nan, d["f70_1kpc"])
    d["color_70_250"] = np.where(miss, np.nan, d["color_70_250"])
    z = 0.8 * np.log(d["mass"]) - 0.6 * miss + rng.normal(0, 1, n) - 0.8
    y = (z > np.quantile(z, 0.7)).astype(int)
    frame = pd.DataFrame({"clump_id": [f"{prefix}x{i}" for i in range(n)], "partition": part, "y": y, "component": comp, **d,
                          "pmw_glon_deg": rng.uniform(0, 10, n), "pmw_glat_deg": rng.uniform(-1, 1, n)})
    order = rng.permutation(n)                                         # rows are not sorted by group
    return frame.iloc[order].reset_index(drop=True)


def feature_frame(frame, fs="full"):
    return F.build_frame(frame, fs)


@pytest.fixture(scope="module")
def synth():
    tr = make_rows(120, 1, "T", "train")
    return tr, feature_frame(tr), tr["y"].to_numpy().astype(int), tr["component"].to_numpy()


def synthetic_inputs(tmp_path, n_groups_presence=560, n_groups_binary=130):
    frames, folds = {}, {}
    for k, (task, ng) in enumerate((("presence", n_groups_presence), ("binary_class", n_groups_binary))):
        tr = make_rows(ng, 10 + k, f"T{task[0]}", "train")
        va = make_rows(40, 20 + k, f"V{task[0]}", "validation")
        frames[(task, "train")], frames[(task, "validation")] = tr, va
        fold = AL.groupkfold_fold_ids(feature_frame(tr), tr["y"].to_numpy().astype(int), tr["component"].to_numpy())
        folds[task] = pd.DataFrame({"clump_id": tr["clump_id"], "cv_fold": fold})
    receipt = {"cv_folds": {"computed_with": {"scikit-learn": "synthetic"}, "tasks": {}}, "files": {}}
    return P.Inputs(root=tmp_path, plan=PLAN, receipt=receipt, reference={}, ref_preds=pd.DataFrame(), frames=frames,
                    plan_sha256="0" * 64, receipt_sha256="1" * 64, cv_folds=folds)


# ---------------------------------------------------------------------------------------------------------------------------------
# what the fold split depends on
# ---------------------------------------------------------------------------------------------------------------------------------
def test_groupkfold_split_depends_only_on_the_groups_not_on_x_values_or_y():
    rng = np.random.default_rng(0)
    sizes = rng.choice([1, 1, 1, 2, 2, 3], size=150)
    groups = np.repeat([f"G{i + 1}" for i in range(150)], sizes)
    n = len(groups)
    base = AL.groupkfold_fold_ids(np.zeros((n, 1)), np.zeros(n), groups)
    for X, y in ((rng.normal(size=(n, 14)), rng.integers(0, 2, n)), (pd.DataFrame(rng.normal(size=(n, 3))), np.ones(n)),
                 (np.full((n, 2), np.nan), rng.integers(0, 2, n))):
        assert np.array_equal(AL.groupkfold_fold_ids(X, y, groups), base)
    # and the splitter itself, without our wrapper: y may even be None
    a = [te for _, te in GroupKFold(5).split(np.zeros((n, 1)), None, groups)]
    b = [te for _, te in GroupKFold(5).split(rng.normal(size=(n, 9)), rng.integers(0, 2, n), groups)]
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_the_fold_of_a_group_does_not_depend_on_the_row_order():
    rng = np.random.default_rng(1)
    sizes = rng.choice([1, 1, 2, 2, 3], size=100)
    groups = np.repeat([f"G{i + 1}" for i in range(100)], sizes)
    n = len(groups)
    fold = AL.groupkfold_fold_ids(np.zeros((n, 1)), np.zeros(n), groups)
    want = dict(zip(groups, fold))
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(n)
        got = AL.groupkfold_fold_ids(np.zeros((n, 1)), np.zeros(n), groups[perm])
        assert dict(zip(groups[perm], got)) == want


def test_the_split_does_depend_on_the_label_dtype_which_is_the_fragility_that_pinning_removes():
    """Same groups, labels read as int instead of str: the tie-break among equal-sized groups follows the sort order of the labels, so the folds differ.
    (On Colab the folds differed from this Mac's for a similar reason: a different tie-break among equal-sized groups.)"""
    g_int = np.repeat(np.arange(1, 13), 2)
    a = AL.groupkfold_fold_ids(np.zeros((24, 1)), np.zeros(24), g_int)
    b = AL.groupkfold_fold_ids(np.zeros((24, 1)), np.zeros(24), g_int.astype(str))
    assert not np.array_equal(a, b)
    for f in (a, b):                                                  # both are valid group folds
        AL.validate_fold_ids(f, 5, groups=g_int)


# ---------------------------------------------------------------------------------------------------------------------------------
# the pinned fit equals tfc_linear.fit_linear
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("add_indicators", [True, False])
def test_pinned_fit_equals_fit_linear_bit_for_bit_given_the_groupkfold_folds(synth, add_indicators):
    tr, X, y, groups = synth
    folds = AL.groupkfold_fold_ids(X, y, groups)
    with M._blas_limit():
        ref = tfc_linear.fit_linear(X, y, groups, add_indicators=add_indicators)
        got = AL.fit_linear_pinned(X, y, folds, add_indicators=add_indicators, groups=groups)
        p_ref, p_got = ref.predict_proba(X), got.predict_proba(X)
    assert got.cv_table.equals(ref.cv_table) and list(got.cv_table.columns) == ["C", "cv_log_loss"]
    assert got.c == ref.c
    assert np.array_equal(got.clf.coef_, ref.clf.coef_) and np.array_equal(got.clf.intercept_, ref.clf.intercept_)
    assert np.array_equal(p_got, p_ref)
    assert got.pre.indicator_cols_ == ref.pre.indicator_cols_ and got.c in tfc_linear.C_GRID


def test_pinned_fit_equals_fit_linear_on_a_feature_subset_and_with_a_tie_in_the_c_grid(synth):
    tr, _, y, groups = synth
    X = feature_frame(tr, "drop_group_G2_luminosity")
    folds = AL.groupkfold_fold_ids(X, y, groups)
    grid = (0.01, 0.01, 1.0)                                         # a duplicated C: the (cv_log_loss, C) tie-break must act identically
    with M._blas_limit():
        ref = tfc_linear.fit_linear(X, y, groups, True, c_grid=grid)
        got = AL.fit_linear_pinned(X, y, folds, True, c_grid=grid)
    assert got.cv_table.equals(ref.cv_table) and got.c == ref.c and np.array_equal(got.clf.coef_, ref.clf.coef_)


def test_pinned_fit_does_not_change_with_the_group_label_dtype_or_order_but_the_unpinned_fit_can(synth):
    tr, X, y, groups = synth
    folds = AL.groupkfold_fold_ids(X, y, groups)
    labels = sorted(set(groups))
    new_ids = dict(zip(labels, np.random.default_rng(5).permutation(len(labels))))            # the same groups under shuffled integer labels
    relabelled = {"str": groups, "int": np.array([int(g[1:]) for g in groups]), "reversed_int": -np.array([int(g[1:]) for g in groups]),
                  "shuffled_labels": np.array([new_ids[g] for g in groups])}
    results = {}
    with M._blas_limit():
        for name, g in relabelled.items():
            m = AL.fit_linear_pinned(X, y, folds, True, groups=g)
            results[name] = (m.cv_table, m.c, m.clf.coef_.copy(), m.predict_proba(X))
        base = results["str"]
        for name, r in results.items():
            assert r[0].equals(base[0]) and r[1] == base[1] and np.array_equal(r[2], base[2]) and np.array_equal(r[3], base[3]), name
    # the unpinned splitter DOES react to the dtype of the labels (different folds)
    assert not np.array_equal(AL.groupkfold_fold_ids(X, y, relabelled["int"]), AL.groupkfold_fold_ids(X, y, relabelled["str"]))


def test_pinned_fit_with_other_pinned_folds_changes_the_cv_table_so_the_folds_are_really_used(synth):
    tr, X, y, groups = synth
    folds = AL.groupkfold_fold_ids(X, y, groups)
    other = AL.groupkfold_fold_ids(X, y, np.array([int(g[1:]) for g in groups]))          # int labels: other folds
    assert not np.array_equal(folds, other)
    with M._blas_limit():
        a = AL.fit_linear_pinned(X, y, folds, True)
        b = AL.fit_linear_pinned(X, y, other, True)
    assert not a.cv_table.equals(b.cv_table)


# ---------------------------------------------------------------------------------------------------------------------------------
# no silent fallback; validation of the folds
# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_linear_model_has_no_fallback_to_groupkfold(synth):
    tr, X, y, groups = synth
    with pytest.raises(ValueError, match="needs the pinned inner-CV folds"):
        M.fit_model("linear_l2_missing_ind", X, y, groups, None, 2)
    with pytest.raises(ValueError, match="needs the pinned inner-CV folds"):
        M.fit_model("linear_l2_missing_ind", X, y, groups, None, 2, folds=None)
    with pytest.raises(ValueError, match="needs the pinned inner-CV folds"):
        M.fit_linear_model(X, y, groups, None)


def test_bad_folds_are_refused(synth):
    tr, X, y, groups = synth
    good = AL.groupkfold_fold_ids(X, y, groups)
    cases = {
        "missing fold": (np.where(good == 4, 3, good), "no row"),
        "out of range": (good + 1, "must lie in"),
        "negative": (good - 1, "must lie in"),
        "float dtype": (good.astype(float), "integers"),
        "2-D": (good[:, None], "1-D"),
        "wrong length": (good[:-1], "pinned fold ids"),
    }
    for name, (folds, msg) in cases.items():
        with pytest.raises(ValueError, match=msg):
            AL.fit_linear_pinned(X, y, folds, True, groups=groups)
    split_group = good.copy()
    first = np.flatnonzero(pd.Series(groups).duplicated(keep=False))[0]
    mate = np.flatnonzero(groups == groups[first])
    split_group[mate[0]] = (good[mate[0]] + 1) % 5
    with pytest.raises(ValueError, match="split over more than one pinned CV fold"):
        AL.fit_linear_pinned(X, y, split_group, True, groups=groups)


def test_folds_by_clump_looks_up_by_clump_id_in_any_row_order_and_raises_for_a_missing_clump():
    table = pd.DataFrame({"clump_id": ["a", "b", "c", "d", "e"], "cv_fold": [0, 1, 2, 3, 4]})
    assert AL.folds_by_clump(table, ["c", "a", "e"]).tolist() == [2, 0, 4]
    assert AL.folds_by_clump(table, np.array(["e", "d", "c", "b", "a"], dtype=object)).tolist() == [4, 3, 2, 1, 0]
    with pytest.raises(ValueError, match="no pinned CV fold"):
        AL.folds_by_clump(table, ["a", "zzz"])
    with pytest.raises(ValueError, match="duplicate"):
        AL.folds_by_clump(pd.concat([table, table.iloc[:1]]), ["a"])
    with pytest.raises(ValueError, match="columns"):
        AL.folds_by_clump(table.rename(columns={"cv_fold": "fold"}), ["a"])


def test_a_row_subset_takes_the_pinned_folds_of_its_own_rows_by_clump_id_and_needs_all_five_folds(synth):
    tr, X, y, groups = synth
    folds = AL.groupkfold_fold_ids(X, y, groups)
    table = pd.DataFrame({"clump_id": tr["clump_id"], "cv_fold": folds})
    pick = np.sort(np.random.default_rng(3).choice(len(tr), size=int(0.8 * len(tr)), replace=False))
    sub = tr.iloc[pick]
    got_folds = AL.folds_by_clump(table, sub["clump_id"])
    assert np.array_equal(got_folds, folds[pick])
    with M._blas_limit():
        a = AL.fit_linear_pinned(X.iloc[pick], y[pick], got_folds, True, groups=groups[pick])
        b = AL.fit_linear_pinned(X.iloc[pick], y[pick], folds[pick], True)
    assert a.cv_table.equals(b.cv_table) and a.c == b.c
    only_some = np.flatnonzero(folds != 2)                                   # a subset that lacks fold 2 entirely: an error, not a re-split
    with pytest.raises(ValueError, match=r"fold\(s\) \[2\] have no row"):
        AL.fit_linear_pinned(X.iloc[only_some], y[only_some], folds[only_some], True)


def test_fit_model_records_the_pinned_folds_in_its_metadata(synth):
    tr, X, y, groups = synth
    folds = AL.groupkfold_fold_ids(X, y, groups)
    model, meta = M.fit_model("linear_l2_missing_ind", X, y, groups, None, 2, folds=folds)
    assert meta["cv_folds"] == "pinned" and meta["cv_fold_rows"] == [int((folds == f).sum()) for f in range(5)] and meta["blas_threads"] == 2
    assert meta["selected_C"] == model.c and set(meta["cv_log_loss_by_C"]) == {f"{c:.6g}" for c in tfc_linear.C_GRID}
    p = M.predict_pos(model, X)
    assert p.shape == (len(X),) and np.isfinite(p).all()


# ---------------------------------------------------------------------------------------------------------------------------------
# the pipeline (synthetic Inputs): every linear fit path looks its folds up by clump_id
# ---------------------------------------------------------------------------------------------------------------------------------
def test_fit_predict_equals_the_harness_fit_given_the_groupkfold_folds_and_raises_without_a_fold(tmp_path):
    inp = synthetic_inputs(tmp_path)
    tr, va = inp.split("binary_class")
    p, meta = P.fit_predict(inp, "binary_class", "full", "linear_l2_missing_ind", None, 1)
    Xtr, Xva = feature_frame(tr), feature_frame(va)
    with M._blas_limit():
        ref = tfc_linear.fit_linear(Xtr, tr["y"].to_numpy().astype(int), tr["component"].to_numpy(), True)
        pref = ref.predict_proba(Xva)[:, 1]
    assert meta["selected_C"] == ref.c and np.array_equal(p, pref) and meta["cv_folds"] == "pinned"
    # a train row without a fold: the fit raises, it does not fall back
    inp.cv_folds["binary_class"] = inp.cv_folds["binary_class"].iloc[1:]
    with pytest.raises(ValueError, match="no pinned CV fold"):
        P.fit_predict(inp, "binary_class", "full", "linear_l2_missing_ind", None, 1)
    del inp.cv_folds["binary_class"]
    with pytest.raises(P.InputError, match="no pinned CV folds"):
        P.fit_predict(inp, "binary_class", "full", "linear_l2_missing_ind", None, 1)


def test_ablated_feature_sets_use_the_same_pinned_folds_of_the_task(tmp_path):
    """The folds depend on the train rows only, so every feature set of a task is cross-validated on the same split (check on synthetic data)."""
    inp = synthetic_inputs(tmp_path)
    tr, _ = inp.split("binary_class")
    seen = []
    orig = AL.fit_linear_pinned

    def spy(X, y, folds, *a, **k):
        seen.append(np.asarray(folds).copy())
        return orig(X, y, folds, *a, **k)
    M.fit_linear_pinned = spy
    try:
        for fs in ("full", "det70_only", "drop_group_G3_70um"):
            P.fit_predict(inp, "binary_class", fs, "linear_l2_missing_ind", None, 1)
    finally:
        M.fit_linear_pinned = orig
    assert len(seen) == 3 and all(np.array_equal(s, seen[0]) for s in seen) and np.array_equal(seen[0], inp.folds_for("binary_class", tr))


def test_permutation_importance_refit_uses_the_pinned_folds_and_equals_the_cached_fit(tmp_path):
    inp = synthetic_inputs(tmp_path)
    cfg = P.Config(tasks=("binary_class",), feature_sets=("full",), models=("linear_l2_missing_ind",), n_boot=10, repeats=2, n_jobs=1)
    cache = P.FitCache(tmp_path / "c", {"plan_sha256": inp.plan_sha256, "receipt_sha256": inp.receipt_sha256, "versions": P.versions()})
    preds = P.run_fits(inp, cfg, cache, progress=lambda *a: None)
    perm = P.permutation_importance(inp, cfg, preds, progress=lambda *a: None)
    assert (perm["refit_vs_cached_max_abs_prob_diff"] == 0.0).all() and len(perm) == len(F.permutation_units())
    del inp.cv_folds["binary_class"]
    with pytest.raises(P.InputError, match="no pinned CV folds"):
        P.permutation_importance(inp, cfg, preds, progress=lambda *a: None)


def test_compat_smoke_fits_a_row_subset_with_the_pinned_folds_of_those_rows(tmp_path):
    inp = synthetic_inputs(tmp_path)
    tr, _ = inp.split("presence")
    assert len(tr) > 900                                                   # a real subset (900 random rows), as in the notebook
    cfg = P.Config(tasks=("presence",), feature_sets=("full",), models=("linear_l2_missing_ind",), n_jobs=1)
    seen = []
    orig = AL.fit_linear_pinned
    M.fit_linear_pinned = lambda X, y, folds, *a, **k: (seen.append((len(X), np.asarray(folds).copy())), orig(X, y, folds, *a, **k))[1]
    try:
        P.compat_smoke(inp, cfg, progress=lambda *a: None)
    finally:
        M.fit_linear_pinned = orig
    assert len(seen) == 1 and seen[0][0] == 900 and set(seen[0][1]) == set(range(5))
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(tr), size=900, replace=False))
    assert np.array_equal(seen[0][1], inp.folds_for("presence", tr.iloc[pick]))        # by clump_id, equal to the full-table folds of those rows
    assert np.array_equal(seen[0][1], inp.cv_folds["presence"]["cv_fold"].to_numpy()[pick])


def test_cv_folds_record_reports_whether_this_environments_groupkfold_agrees(tmp_path):
    inp = synthetic_inputs(tmp_path)
    inp.receipt["cv_folds"]["computed_with"] = {"scikit-learn": "1.3.0"}
    rec = P.cv_folds_record(inp)
    for task in P.TASKS:
        r = rec["this_environment_groupkfold_vs_pinned"][task]
        assert r["identical_fold_ids"] and r["same_partition_up_to_relabelling"] and r["rows_in_a_different_fold"] == 0
    # a relabelled copy of the same partition is the same partition but not the same ids; a different partition is detected
    t = inp.cv_folds["presence"]
    inp.cv_folds["presence"] = t.assign(cv_fold=(t["cv_fold"] + 1) % 5)
    r = P.cv_folds_record(inp)["this_environment_groupkfold_vs_pinned"]["presence"]
    assert not r["identical_fold_ids"] and r["same_partition_up_to_relabelling"]
    tr = inp.frames[("presence", "train")]
    other = AL.groupkfold_fold_ids(feature_frame(tr), tr["y"].to_numpy().astype(int), np.array([int(c[2:]) for c in tr["component"]]))
    inp.cv_folds["presence"] = pd.DataFrame({"clump_id": tr["clump_id"], "cv_fold": other})
    r = P.cv_folds_record(inp)["this_environment_groupkfold_vs_pinned"]["presence"]
    assert not r["identical_fold_ids"] and not r["same_partition_up_to_relabelling"] and r["rows_in_a_different_fold"] > 0


# ---------------------------------------------------------------------------------------------------------------------------------
# load_cv_folds: validation of the shipped files (synthetic directory)
# ---------------------------------------------------------------------------------------------------------------------------------
def write_fold_dir(d, inp, mutate=None):
    (d / "data").mkdir(parents=True, exist_ok=True)
    receipt = {"files": {}, "cv_folds": {"tasks": {}}}
    for task in P.TASKS:
        df = inp.cv_folds[task].copy()
        if mutate:
            df = mutate(task, df, inp)
        name = f"data/{task}_train_cv_folds.csv"
        df.to_csv(d / name, index=False)
        h = hashlib.sha256((d / name).read_bytes()).hexdigest()
        receipt["files"][name] = {"sha256": h, "bytes": (d / name).stat().st_size}
        receipt["cv_folds"]["tasks"][task] = {"file": name, "sha256": h, "rows": len(df)}
    return receipt


def test_load_cv_folds_accepts_valid_files_and_checks_every_property(tmp_path):
    inp = synthetic_inputs(tmp_path)
    receipt = write_fold_dir(tmp_path, inp)
    got = P.load_cv_folds(tmp_path, receipt, inp.frames)
    for task in P.TASKS:
        assert got[task].equals(inp.cv_folds[task]) and got[task]["clump_id"].dtype == object


@pytest.mark.parametrize("name,mutate,match", [
    ("a train row is missing", lambda t, df, i: df.iloc[1:] if t == "presence" else df, "exactly once"),
    ("an extra clump", lambda t, df, i: pd.concat([df, pd.DataFrame({"clump_id": ["nope"], "cv_fold": [0]})]) if t == "presence" else df, "exactly once"),
    ("a duplicated clump", lambda t, df, i: pd.concat([df, df.iloc[:1]]) if t == "presence" else df, "duplicate"),
    ("only 4 folds", lambda t, df, i: df.assign(cv_fold=np.where(df["cv_fold"] == 4, 3, df["cv_fold"])) if t == "presence" else df, "expected exactly"),
    ("6 folds", lambda t, df, i: df.assign(cv_fold=np.where(np.arange(len(df)) == 0, 5, df["cv_fold"])) if t == "presence" else df, "expected exactly"),
    ("wrong columns", lambda t, df, i: df.rename(columns={"cv_fold": "fold"}) if t == "presence" else df, "columns"),
    ("a non-integer fold", lambda t, df, i: df.assign(cv_fold=df["cv_fold"].astype(float) + 0.5) if t == "presence" else df, "cannot read"),
    ("a component split over two folds", lambda t, df, i: _split_one_component(t, df, i) if t == "presence" else df, "more than one pinned CV fold"),
])
def test_load_cv_folds_refuses_a_bad_file(tmp_path, name, mutate, match):
    inp = synthetic_inputs(tmp_path)
    receipt = write_fold_dir(tmp_path, inp, mutate)
    with pytest.raises(P.InputError, match=match):
        P.load_cv_folds(tmp_path, receipt, inp.frames)


def _split_one_component(task, df, inp):
    tr = inp.frames[(task, "train")]
    comp = tr["component"].to_numpy()
    idx = np.flatnonzero(pd.Series(comp).duplicated(keep=False))[0]
    j = np.flatnonzero(comp == comp[idx])[0]
    df = df.copy()
    df.loc[df["clump_id"] == tr["clump_id"].iloc[j], "cv_fold"] = (df.loc[df["clump_id"] == tr["clump_id"].iloc[j], "cv_fold"] + 1) % 5
    return df


def test_load_cv_folds_refuses_a_file_that_the_receipt_does_not_hash_or_list(tmp_path):
    inp = synthetic_inputs(tmp_path)
    receipt = write_fold_dir(tmp_path, inp)
    bad = json.loads(json.dumps(receipt))
    bad["cv_folds"]["tasks"]["presence"]["sha256"] = "0" * 64
    with pytest.raises(P.InputError, match="receipt's cv_folds section disagrees"):
        P.load_cv_folds(tmp_path, bad, inp.frames)
    bad = json.loads(json.dumps(receipt))
    del bad["files"]["data/presence_train_cv_folds.csv"]
    with pytest.raises(P.InputError, match="missing from the inputs"):
        P.load_cv_folds(tmp_path, bad, inp.frames)
    bad = json.loads(json.dumps(receipt))
    del bad["cv_folds"]
    with pytest.raises(P.InputError, match="no `cv_folds` section"):
        P.load_cv_folds(tmp_path, bad, inp.frames)
    (tmp_path / "data" / "binary_class_train_cv_folds.csv").unlink()
    with pytest.raises(P.InputError, match="missing from the inputs"):
        P.load_cv_folds(tmp_path, receipt, inp.frames)


# ---------------------------------------------------------------------------------------------------------------------------------
# the gate message names the selected and the round-3 C
# ---------------------------------------------------------------------------------------------------------------------------------
def _gate_table(selected, ref, failing=True):
    rows = []
    for model in M.MODEL_NAMES:
        lin = model == "linear_l2_missing_ind"
        rows.append({"task": "binary_class", "model": model, "passed": not (lin and failing), "log_loss_mean3": 0.563914, "round3_mean3": 0.562823,
                     "abs_diff": 1.09e-3, "tolerance": 5e-4, "matched_environment": False,
                     "selected_C": selected if lin else None, "round3_selected_C": ref if lin else None})
    return pd.DataFrame(rows)


def test_a_linear_gate_failure_names_the_selected_c_and_round3s_c():
    with pytest.raises(P.GateFailure) as e:
        P.raise_if_gate_failed(_gate_table(0.0316227766, 0.1))
    text = str(e.value)
    line = next(l for l in text.splitlines() if "binary_class/linear_l2_missing_ind" in l)
    assert "selected C 0.0316228 vs round-3 C 0.1" in line and "|diff| 1.09e-03 > tolerance 5e-04" in line
    with pytest.raises(P.GateFailure) as e:
        P.raise_if_gate_failed(_gate_table(10.0, None))
    assert "selected C 10" in str(e.value) and "round-3 C" not in str(e.value)
    with pytest.raises(P.GateFailure) as e:                                   # tables without the C columns (older callers) still work
        P.raise_if_gate_failed(_gate_table(0.1, 0.1).drop(columns=["selected_C", "round3_selected_C"]))
    assert "selected C" not in str(e.value)


# ---------------------------------------------------------------------------------------------------------------------------------
# the shipped fold files (real train components; no model is fitted)
# ---------------------------------------------------------------------------------------------------------------------------------
@needs_repo
@pytest.mark.parametrize("task", P.TASKS)
def test_fold_file_covers_every_train_row_once_5_folds_components_whole_and_equals_groupkfold_here(inputs, extracted, task):
    tr = inputs.frames[(task, "train")]
    df = pd.read_csv(extracted / "data" / f"{task}_train_cv_folds.csv", dtype={"clump_id": str})
    assert list(df.columns) == ["clump_id", "cv_fold"] and df["cv_fold"].dtype.kind == "i"
    assert len(df) == len(tr) == PLAN["scope"]["cohort_rows"][task]["train"]
    assert df["clump_id"].is_unique and set(df["clump_id"]) == set(tr["clump_id"])
    assert df["clump_id"].tolist() == tr["clump_id"].tolist()                  # the file lists the train rows in file order
    assert sorted(df["cv_fold"].unique()) == [0, 1, 2, 3, 4]
    fold = AL.folds_by_clump(df, tr["clump_id"])
    assert (pd.Series(fold).groupby(tr["component"].to_numpy()).nunique() == 1).all()           # each component entirely in one fold
    # equal to GroupKFold(5) in THIS (the matched) environment, called as fit_linear calls it, by a path independent of our wrapper
    X, y, groups = F.build_frame(tr, "full"), tr["y"].to_numpy().astype(int), tr["component"].to_numpy()
    want = np.full(len(tr), -1)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        want[te] = f
    assert (want >= 0).all() and np.array_equal(fold, want)
    assert np.array_equal(fold, AL.groupkfold_fold_ids(X, y, groups))
    # and equal to what the pipeline's loader hands to the fits
    assert np.array_equal(inputs.folds_for(task, tr), fold)


@needs_repo
@pytest.mark.parametrize("task", P.TASKS)
def test_on_the_real_groups_the_split_ignores_x_and_y_and_row_order(inputs, task):
    tr = inputs.frames[(task, "train")]
    groups = tr["component"].to_numpy()
    n = len(tr)
    base = AL.groupkfold_fold_ids(F.build_frame(tr, "full"), tr["y"].to_numpy().astype(int), groups)
    rng = np.random.default_rng(0)
    assert np.array_equal(AL.groupkfold_fold_ids(np.zeros((n, 1)), np.zeros(n), groups), base)
    assert np.array_equal(AL.groupkfold_fold_ids(rng.normal(size=(n, 14)), rng.integers(0, 2, n), groups), base)
    perm = rng.permutation(n)
    got = AL.groupkfold_fold_ids(np.zeros((n, 1)), np.zeros(n), groups[perm])
    assert np.array_equal(got, base[perm])                                       # the same group -> fold map under any row order


@needs_repo
def test_receipt_lists_and_hashes_the_fold_files_and_records_how_they_were_made(built, extracted):
    zip_path, receipt = built
    sect = receipt["cv_folds"]
    assert sect["n_splits"] == 5 and "GroupKFold(n_splits=5)" in sect["method"] and "clump_id" in sect["lookup"]
    assert sect["computed_with"]["scikit-learn"] == "1.3.0" and sect["computed_with"]["numpy"] == "1.26.3"
    for task in P.TASKS:
        name = f"data/{task}_train_cv_folds.csv"
        rec = receipt["files"][name]
        assert rec["sha256"] == sect["tasks"][task]["sha256"] == hashlib.sha256((extracted / name).read_bytes()).hexdigest()
        assert sect["tasks"][task]["rows"] == PLAN["scope"]["cohort_rows"][task]["train"] and sum(sect["tasks"][task]["fold_rows"]) == sect["tasks"][task]["rows"]
    with zipfile.ZipFile(zip_path) as z:
        assert {f"data/{t}_train_cv_folds.csv" for t in P.TASKS} <= set(z.namelist())
        P.verify_zip_members(zip_path)


@needs_repo
def test_load_inputs_loads_the_folds_and_refuses_a_missing_or_altered_fold_file(extracted, tmp_path):
    import shutil
    ok = P.load_inputs(extracted)
    assert set(ok.cv_folds) == set(P.TASKS)
    d = tmp_path / "x"
    shutil.copytree(extracted, d)
    f = d / "data" / "presence_train_cv_folds.csv"
    df = pd.read_csv(f, dtype={"clump_id": str})
    df.loc[0, "cv_fold"] = (df.loc[0, "cv_fold"] + 1) % 5
    df.to_csv(f, index=False)
    with pytest.raises(P.InputError):                                          # receipt hash
        P.load_inputs(d)
    f.unlink()
    with pytest.raises(P.InputError, match="missing"):
        P.load_inputs(d)


def test_zip_allow_lists_accept_the_fold_files_and_nothing_similar():
    import ast
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "ALLOWED = re.compile" in "".join(c["source"]))
    node = next(n for n in ast.parse(cell).body if isinstance(n, ast.Assign) and n.targets[0].id == "ALLOWED")
    notebook_re = eval(compile(ast.Expression(node.value), "<ALLOWED>", "eval"), {"re": re})
    for rx in (P.ALLOWED_ZIP_NAMES, notebook_re):
        for good in ("data/presence_train_cv_folds.csv", "data/binary_class_train_cv_folds.csv", "data/presence_train.csv", "receipt.json"):
            assert rx.match(good), (rx.pattern, good)
        for bad in ("data/presence_validation_cv_folds.csv", "data/mean_class_train_cv_folds.csv", "data/presence_train_cv_folds.csv.bak",
                    "data/presence_train_cv_folds2.csv", "data/presence_cv_folds.csv", "data/x/presence_train_cv_folds.csv", "data/presence_train_cv_fold.csv"):
            assert not rx.match(bad), (rx.pattern, bad)
    assert not P.HELD_OUT_NAME.search("data/presence_train_cv_folds.csv")


# ---------------------------------------------------------------------------------------------------------------------------------
# the one real-data fit of this session: full feature set, linear model, both tasks, pinned folds
# ---------------------------------------------------------------------------------------------------------------------------------
@needs_repo
def test_real_full_set_linear_reference_with_pinned_folds(inputs, tmp_path):
    cfg = P.config_from_plan(inputs.plan, n_jobs=1, models=("linear_l2_missing_ind",))
    cache = P.FitCache(tmp_path / "cache", {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds, metas = {}, {}
    with allow_full_set_linear_reference():
        P.run_fits(inputs, cfg, cache, P.job_list(cfg, fs_names=("full",)), preds, metas=metas, progress=lambda *a: None)
    assert sorted(k[:3] for k in preds) == sorted((t, "full", "linear_l2_missing_ind") for t in P.TASKS)
    matched = P.matched_environment("linear_l2_missing_ind", inputs.plan, P.versions())
    for task, c_round3 in (("presence", 10.0), ("binary_class", 0.1)):
        p = preds[(task, "full", "linear_l2_missing_ind", None)]
        y = inputs.frames[(task, "validation")]["y"].to_numpy().astype(int)
        ll = score_binary(y, p)["log_loss"]
        ref = inputs.plan["reproduction_gate"]["reference"][task]["linear_l2_missing_ind"]["log_loss_mean3"]
        assert metas[(task, "full", "linear_l2_missing_ind", None)]["selected_C"] == c_round3 == inputs.reference["tasks"][task]["linear_l2_missing_ind"]["selected_C"]
        saved = inputs.ref_preds[inputs.ref_preds.task == task]["linear_l2_missing_ind__seedless"].to_numpy()
        tol = 1e-9 if matched else 5e-4
        assert abs(ll - ref) <= tol and float(np.max(np.abs(p - saved))) <= (1e-9 if matched else 1e-3), (task, ll, ref)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    assert gate["passed"].all() and (gate["selected_C"] == gate["round3_selected_C"]).all()
    P.raise_if_gate_failed(gate)


# ---------------------------------------------------------------------------------------------------------------------------------
# revision 4 is declared, and what it must not touch
# ---------------------------------------------------------------------------------------------------------------------------------
def test_revision_4_is_declared_in_plan_md_plan_json_readme_and_the_authorship_headers():
    rev = {r["revision"]: r for r in PLAN["revisions"]}[4]
    text = json.dumps(rev)
    for needle in ("0.563914", "0.562823", "5e-04", "0.0316", "GroupKFold", "clump_id", "no fallback", "Colab", "tolerance"):
        assert needle in text, needle
    assert "every gate tolerance" in rev["unchanged"] and "decision rule" in rev["unchanged"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("## 11. Revision 4 (2026-12-09)", "(4) 2026-12-09", "0.563914", "0.562823", "|diff| 1.09e-03 > tolerance 5e-04", "0.0316",
                   "before any Colab ablation result existed", "`data/presence_train_cv_folds.csv`", "`data/binary_class_train_cv_folds.csv`",
                   "Every tolerance", "is unaffected", "nothing falls back to `GroupKFold`"):
        assert needle in md, needle
    # what revision 4 must not touch (the tolerances and the gate scope of revisions 2 and 3)
    gate = PLAN["reproduction_gate"]
    assert gate["tolerance_abs"] == {"lgbm_logloss_optimal": 1e-3, "linear_l2_missing_ind": 5e-4, "rf_logloss_optimal": 3e-3}
    assert gate["tolerance_abs_matched_environment"] == {"lgbm_logloss_optimal": 1e-6, "linear_l2_missing_ind": 1e-4, "rf_logloss_optimal": 1e-6}
    assert gate["hard_stop_models"] == list(M.DECISION_MODELS) and PLAN["n_feature_sets"] == 25 and PLAN["bootstrap"]["n_boot"] == 2000
    assert PLAN["cv_folds"]["pinned"] is True and PLAN["cv_folds"]["n_splits"] == AL.N_SPLITS == 5
    # dated revision line in every authorship header of a file this revision touched
    for rel in ("code/abl_linear.py", "code/abl_models.py", "code/abl_pipeline.py", "build_inputs.py"):
        head = (RUN / rel).read_text()[:3000]
        assert "Revision 4 (2026-12-09)" in head and "claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified" in head, rel
        assert "claude-opus-5-5" in head, rel
    readme = (RUN / "README.md").read_text().split("\n")[9]
    assert readme.startswith("Revision history:") and "(3) 2026-12-09" in readme and "claude-opus-5-5" in readme
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    first = "".join(nb["cells"][0]["source"]).split("\n")[9]
    assert "(3) 2026-12-09" in first and "plan revision 4" in first and "claude-opus-5-5" in first


def test_the_vendored_harness_files_are_untouched_by_revision_4():
    import build_inputs as BI
    if not HAVE_REPO:
        pytest.skip("upstream runs not present")
    for name, rel in BI.VENDORED.items():
        assert (RUN / "code" / name).read_bytes() == (ROOT / rel).read_bytes(), name
