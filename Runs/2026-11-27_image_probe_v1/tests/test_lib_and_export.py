"""Tests of the numpy side (Mac): library functions, penalty mapping, metrics, bootstrap, and the train+validation export.

Export tests need the dataset and the export directory (env PROBE_EXPORT, default: the session scratch export); they only
touch train / validation clumps plus ``arrays/index.csv`` (ids, sections, longitudes) to prove that no test clump is in
the export.  Nothing here calls ``load_inputs`` for the test partition or opens a test y_ / diagnostics_ file.
"""
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pytest

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
DATA_RUN = ROOT / "Runs/2026-11-27_image_cutouts_v2"
sys.path.insert(0, str(RUN / "scripts"))
sys.path.insert(0, str(DATA_RUN / "scripts"))
import probe_lib as PL   # noqa: E402

DEFAULT_EXPORT = Path("/private/tmp/claude-502/-Users-vold-Documents-Learning-Learning-Center-Out-of-School-Academic-Research---Brainstormed-Topics-Astro-x-AI/"
                      "06e09333-8e5a-477a-97e5-57579d667411/scratchpad/probe/export")
EXPORT = Path(os.environ.get("PROBE_EXPORT", DEFAULT_EXPORT))
need_export = pytest.mark.skipif(not (EXPORT / "export_manifest.json").exists(), reason="export directory not present")


# ================================================================================================ penalty grid
def test_penalty_grid_is_13_values_1e4_to_1e2_even_in_log():
    g = PL.PENALTY_GRID
    assert len(g) == 13 and g[0] == pytest.approx(1e-4) and g[-1] == pytest.approx(1e2)
    assert np.allclose(np.diff(np.log10(g)), 0.5)


def test_sk_param_logistic_matches_explicit_objective():
    """mean log loss + (lam/2)||w||^2 (intercept free) has the same minimiser as sklearn with C = 1/(n lam)."""
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    n, p = 300, 6
    X = rng.normal(size=(n, p))
    y = (X @ rng.normal(size=p) + rng.normal(size=n) > 0).astype(int)
    for lam in (1e-3, 1e-1, 1.0):
        def obj(theta):
            z = X @ theta[:p] + theta[p]
            return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(theta[:p] ** 2)
        th = minimize(obj, np.zeros(p + 1), method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 5000}).x
        m = LogisticRegression(C=PL.sk_param("clf", lam, n), tol=1e-10, max_iter=5000).fit(X, y)
        assert np.allclose(m.coef_[0], th[:p], atol=2e-4) and abs(m.intercept_[0] - th[p]) < 2e-4


def test_sk_param_ridge_matches_explicit_objective():
    """0.5 * mean squared error + (lam/2)||w||^2 (intercept free) = sklearn Ridge with alpha = n lam."""
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(1)
    n, p = 200, 5
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) + 1.5 + rng.normal(size=n)
    for lam in (1e-3, 0.1, 10.0):
        Xc, yc = X - X.mean(0), y - y.mean()
        w = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(p), Xc.T @ yc / n)      # stationary point of the objective
        m = Ridge(alpha=PL.sk_param("reg", lam, n)).fit(X, y)
        assert np.allclose(m.coef_, w, atol=1e-9)


def test_standardize_uses_training_statistics_only():
    rng = np.random.default_rng(2)
    tr = rng.normal(5, 3, size=(500, 4))
    va = rng.normal(0, 1, size=(100, 4))
    ztr, zva = PL.standardize(tr, va)
    assert np.allclose(ztr.mean(0), 0, atol=1e-12) and np.allclose(ztr.std(0), 1, atol=1e-12)
    assert np.allclose(zva, (va - tr.mean(0)) / tr.std(0))
    tr2 = tr.copy()
    tr2[:, 1] = 7.0                                            # zero-variance column: finite output
    z, _ = PL.standardize(tr2, va)
    assert np.isfinite(z).all() and np.allclose(z[:, 1], 0)


# ================================================================================================ metrics
def test_metrics_match_scikit_learn_including_ties():
    from sklearn import metrics as skm
    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.3).astype(int)
    p = np.round(np.clip(0.3 + 0.2 * (y - 0.3) + 0.2 * rng.normal(size=400), 0.01, 0.99), 2)    # many ties
    assert PL.log_loss(y, p) == pytest.approx(skm.log_loss(y, p))
    assert PL.average_precision(y, p) == pytest.approx(skm.average_precision_score(y, p))
    assert PL.brier(y, p) == pytest.approx(skm.brier_score_loss(y, p))
    assert PL.accuracy(y, p) == pytest.approx(skm.accuracy_score(y, p >= 0.5))
    assert PL.balanced_accuracy(y, p) == pytest.approx(skm.balanced_accuracy_score(y, p >= 0.5))
    f = rng.normal(size=400)
    assert PL.rmse(y, f) == pytest.approx(np.sqrt(skm.mean_squared_error(y, f)))
    assert PL.mae(y, f) == pytest.approx(skm.mean_absolute_error(y, f))
    # constant score: AP = prevalence
    assert PL.average_precision(y, np.full(400, 0.3)) == pytest.approx(y.mean())


@pytest.mark.parametrize("task", PL.TASKS)
def test_weighted_metrics_equal_metrics_of_explicit_resample(task):
    rng = np.random.default_rng(4)
    n = 250
    if PL.TASK_KIND[task] == "clf":
        y = (rng.random(n) < 0.35).astype(float)
        pred = np.round(np.clip(0.35 + 0.25 * (y - 0.35) + 0.25 * rng.normal(size=n), 0.02, 0.98), 2)
    else:
        y = 1 + rng.random(n)
        pred = y + 0.3 * rng.normal(size=n)
    W = PL.bootstrap_counts(n, 5, seed=11)
    assert (W.sum(axis=1) == n).all()
    wm = PL.weighted_metrics(task, y, pred, W)
    for b in range(5):
        idx = np.repeat(np.arange(n), W[b].astype(int))
        ref = PL.all_metrics(task, y[idx], pred[idx])
        for k, v in ref.items():
            assert wm[k][b] == pytest.approx(v, rel=1e-9, abs=1e-12), (task, k, b)


def test_bootstrap_counts_are_multinomial_and_seeded():
    W1 = PL.bootstrap_counts(100, 2000, seed=5)
    W2 = PL.bootstrap_counts(100, 2000, seed=5)
    assert np.array_equal(W1, W2) and (W1.sum(1) == 100).all()
    assert abs(W1.mean() - 1.0) < 1e-12 and abs(W1.var(axis=0).mean() - 0.99) < 0.05    # Binomial(n, 1/n) variance
    lo, hi = PL.percentile_interval(np.arange(1001.0))
    assert (lo, hi) == pytest.approx((25.0, 975.0))


def test_signed_log_is_odd_monotone_and_sign_preserving():
    v = np.array([-1e5, -3.0, -1e-3, 0.0, 1e-3, 3.0, 1e5])
    s = PL.signed_log(v)
    assert np.all(np.sign(s) == np.sign(v)) and np.all(np.diff(s) > 0) and np.allclose(PL.signed_log(-v), -s)


# ================================================================================================ brightness
def test_brightness_features_against_brute_force():
    rng = np.random.default_rng(5)
    n = 6
    raw = rng.normal(5, 20, size=(n, 5, 50, 50))
    valid = (rng.random((n, 5, 50, 50)) > 0.05).astype(np.uint8)
    raw[valid == 0] = np.nan
    bkg = rng.normal(2, 1, size=(n, 5))
    ell = np.zeros((n, 50, 50), np.uint8)
    for i in range(n):
        yy, xx = np.mgrid[:50, :50]
        ell[i] = (((yy - 25) / (6 + i)) ** 2 + ((xx - 24) / 9.0) ** 2 <= 1)
        valid[i, :, 25, 24] = 1
        raw[i, :, 25, 24] = 7.0
    for sub in (PL.SUBTRACT_BANDS, PL.BANDS):
        F = PL.brightness_features(raw, valid, bkg, ell, subtract_bands=sub)
        assert F.shape == (n, 20)
        for i in range(n):
            k = 0
            for j, b in enumerate(PL.BANDS):
                x = raw[i, j] - (bkg[i, j] if b in sub else 0.0)
                v = valid[i, j] == 1
                e = ell[i] == 1
                for region in (e & v, v):
                    tot = x[region].sum()
                    peak = x[region].max()
                    assert F[i, k] == pytest.approx(np.sign(tot) * np.log1p(abs(tot)), rel=1e-12)
                    assert F[i, k + 1] == pytest.approx(np.sign(peak) * np.log1p(abs(peak)), rel=1e-12)
                    k += 2
    names = PL.brightness_feature_names()
    assert len(names) == 20 and names[0] == "70um_ellipse_total" and names[3] == "70um_field_peak"


def test_brightness_ignores_invalid_pixels():
    raw = np.full((1, 5, 50, 50), 1.0)
    valid = np.ones((1, 5, 50, 50), np.uint8)
    ell = np.zeros((1, 50, 50), np.uint8)
    ell[0, 10:20, 10:20] = 1
    base = PL.brightness_features(raw, valid, np.zeros((1, 5)), ell)
    raw2 = raw.copy()
    raw2[0, 2, 30, 30] = np.nan
    valid2 = valid.copy()
    valid2[0, 2, 30, 30] = 0
    out = PL.brightness_features(raw2, valid2, np.zeros((1, 5)), ell)
    # band 2 (250 um): field total drops by exactly one pixel of value 1; other entries unchanged
    k = 2 * 4 + 2
    assert out[0, k] == pytest.approx(np.log1p(2499.0)) and base[0, k] == pytest.approx(np.log1p(2500.0))
    assert np.allclose(np.delete(out, k), np.delete(base, k))


# ================================================================================================ static discipline
def test_scripts_do_not_unlock_or_open_test_files():
    for p in sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py")):
        t = p.read_text()
        assert re.search(r"allow_test\s*=\s*True", t) is None, p
        for frag in ("y_" + "test", "ids_" + "test", "test_" + "buffer"):      # built by concatenation: this file is scanned too
            assert frag not in t, (p, frag)
        assert re.search("diagnostics_" + "(train|validation|test)", t) is None, p
        assert re.search(r"load_inputs\([^)]*[\"']te" + "st[\"']", t) is None, p


# ================================================================================================ export
@pytest.fixture(scope="module")
def index_all():
    return pd.read_csv(DATA_RUN / "outputs/arrays/index.csv", usecols=["clump_id", "row", "section", "pmw_glon_deg"])


@need_export
@pytest.mark.parametrize("sample", ["B", "A"])
def test_export_contains_no_test_clump(sample, index_all):
    ix = pd.read_csv(EXPORT / f"{sample}_index.csv")
    test_ids = set(index_all.loc[index_all.section == "test", "clump_id"].astype(int))
    assert len(test_ids) == 3450
    assert not (set(ix.clump_id.astype(int)) & test_ids)
    assert set(ix.partition) == {"train", "validation"}
    assert (ix.pmw_glon_deg < 47.0).all()
    sec = index_all.set_index("clump_id").loc[ix.clump_id, "section"]
    assert set(sec) == {"train", "validation"} and (sec.to_numpy() == ix.partition.to_numpy()).all()
    for f in ("X", "ellipse", "filled", "brightness", "brightness_allsub"):
        assert np.load(EXPORT / f"{sample}_{f}.npy", mmap_mode="r").shape[0] == len(ix)


@need_export
def test_export_sizes_and_nesting():
    ixB = pd.read_csv(EXPORT / "B_index.csv")
    ixA = pd.read_csv(EXPORT / "A_index.csv")
    assert (ixB.partition == "train").sum() == 11201 and (ixB.partition == "validation").sum() == 2834
    assert (ixA.partition == "train").sum() == 11152 and (ixA.partition == "validation").sum() == 2802
    assert set(ixA.clump_id) <= set(ixB.clump_id)
    assert ixB.clump_id.is_unique and ixA.clump_id.is_unique
    # train rows first, then validation
    for ix in (ixA, ixB):
        part = (ix.partition == "validation").to_numpy()
        assert not (part[:-1] & ~part[1:]).any()


@need_export
@pytest.mark.parametrize("sample", ["B", "A"])
def test_export_labels_aligned_with_ids_and_equal_to_loader_labels(sample):
    from model_input_v2 import load_inputs
    ix = pd.read_csv(EXPORT / f"{sample}_index.csv")
    lab = pd.read_csv(EXPORT / f"{sample}_labels.csv")
    assert np.array_equal(lab.clump_id.to_numpy(), ix.clump_id.to_numpy())
    for part in ("train", "validation"):
        for task in PL.TASKS:
            li = load_inputs(sample, 0, part, task=task, drop_ellipse=True, drop_validity=True)
            sel = (ix.partition == part).to_numpy() & lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
            assert np.array_equal(lab.clump_id.to_numpy()[sel], li.ids), (sample, part, task)
            assert np.array_equal(lab[task].to_numpy()[sel], li.y), (sample, part, task)


@need_export
def test_export_eligible_counts_match_dataset_readme():
    lab = pd.read_csv(EXPORT / "B_labels.csv")
    ix = pd.read_csv(EXPORT / "B_index.csv")
    tr = (ix.partition == "train").to_numpy()
    va = ~tr
    e = lab["eligible_presence"].to_numpy(bool) & lab["presence"].notna().to_numpy()
    assert (tr & e).sum() == 10835 and (va & e).sum() == 2754
    assert lab.loc[tr & e, "presence"].sum() == 2300 and lab.loc[va & e, "presence"].sum() == 569
    eb = lab["eligible_binary_class"].to_numpy(bool) & lab["binary_class"].notna().to_numpy()
    assert (tr & eb).sum() == 2300 and (va & eb).sum() == 569
    assert set(np.unique(lab.loc[tr & e, "presence"])) == {0.0, 1.0}


def independent_normalise(raw, valid, bkg, consts, sample):
    """Loop implementation of the dataset's recipe, written from the JSON definition (fill, subtract, arcsinh, z)."""
    from model_input_v2 import nearest_valid_fill, band_constants
    c = band_constants(consts, sample, 0)
    out = np.empty(raw.shape, np.float32)
    for i in range(raw.shape[0]):
        for j, b in enumerate(PL.BANDS):
            img = raw[i, j].astype(np.float64)
            v = valid[i, j].astype(bool)
            if (~v).any():
                img, _ = nearest_valid_fill(img, v)
            if b in (70, 160):
                img = img - float(bkg[i, j])
            y = np.arcsinh(img / c["s_band"][j])
            out[i, j] = ((y - c["mu_band"][j]) / c["sigma_band"][j]).astype(np.float32)
    return out


@need_export
@pytest.mark.parametrize("sample", ["B", "A"])
def test_export_X_equals_independent_normalisation_from_raw_arrays(sample):
    from model_input_v2 import load_constants
    ix = pd.read_csv(EXPORT / f"{sample}_index.csv")
    X = np.load(EXPORT / f"{sample}_X.npy", mmap_mode="r")
    filled = np.load(EXPORT / f"{sample}_filled.npy", mmap_mode="r")
    has_fill = np.flatnonzero(np.asarray(filled.reshape(len(ix), -1).max(axis=1)))
    rng = np.random.default_rng(6)
    pick = np.unique(np.r_[rng.choice(len(ix), 150, replace=False), has_fill[:40]])
    arr = DATA_RUN / "outputs/arrays"
    rows = ix.array_row.to_numpy()[pick]
    raw = np.load(arr / "raw_bands.npy", mmap_mode="r")[rows]
    val = np.load(arr / "valid.npy", mmap_mode="r")[rows]
    bkg = np.load(arr / "background.npy")[rows]
    ref = independent_normalise(raw, val, bkg, load_constants_json(), sample)
    got = np.asarray(X[pick])
    assert np.abs(got - ref).max() < 1e-5, np.abs(got - ref).max()
    if sample == "B":
        assert len(has_fill) == 81 and filled.reshape(len(ix), -1).max() == 1


def load_constants_json():
    from model_input_v2 import load_constants
    return load_constants()


@need_export
def test_export_X_equals_load_inputs_directly():
    from model_input_v2 import load_inputs
    ix = pd.read_csv(EXPORT / "B_index.csv")
    X = np.load(EXPORT / "B_X.npy", mmap_mode="r")
    for part in ("validation", "train"):
        li = load_inputs("B", 0, part, task=None, drop_ellipse=True, drop_validity=True)
        sel = np.flatnonzero((ix.partition == part).to_numpy())
        assert np.array_equal(ix.clump_id.to_numpy()[sel], li.ids)
        assert np.array_equal(np.asarray(X[sel[0]:sel[-1] + 1]), li.X)
        break_after = part
    assert break_after


@need_export
@pytest.mark.parametrize("sample", ["B", "A"])
def test_export_masks_filled_validity_and_brightness(sample):
    ix = pd.read_csv(EXPORT / f"{sample}_index.csv")
    arr = DATA_RUN / "outputs/arrays"
    rng = np.random.default_rng(7)
    pick = np.sort(rng.choice(len(ix), 120, replace=False))
    rows = ix.array_row.to_numpy()[pick]
    ell = np.load(EXPORT / f"{sample}_ellipse.npy", mmap_mode="r")
    fil = np.load(EXPORT / f"{sample}_filled.npy", mmap_mode="r")
    assert np.array_equal(np.asarray(ell[pick]), np.load(arr / "ellipse.npy", mmap_mode="r")[rows])
    valid = np.load(arr / "valid.npy", mmap_mode="r")[rows]
    assert np.array_equal(np.asarray(fil[pick]), (valid == 0).astype(np.uint8))
    raw = np.load(arr / "raw_bands.npy", mmap_mode="r")[rows]
    assert np.array_equal(np.isnan(raw), valid == 0)                   # filled pixels are exactly the NaN pixels
    bkg = np.load(arr / "background.npy")[rows]
    b = np.load(EXPORT / f"{sample}_brightness.npy", mmap_mode="r")
    assert np.allclose(np.asarray(b[pick]), PL.brightness_features(raw, valid, bkg, np.load(arr / "ellipse.npy", mmap_mode="r")[rows]), rtol=0, atol=1e-12)
    if sample == "B":
        v = np.load(EXPORT / "B_validity.npy")
        assert np.allclose(v[pick], (valid == 0).reshape(len(pick), -1).mean(axis=1), atol=1e-15)
        assert v.min() == 0 and v.max() < 0.1 and (v > 0).sum() == 81
    else:
        assert not np.asarray(fil).any()
