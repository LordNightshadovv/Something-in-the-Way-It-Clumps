"""Normalization constants (training clumps only), the normalised loader, fill, layers, and the test-partition lock."""
import json

import numpy as np
import pandas as pd
import pytest

import cutouts_v2_lib as C
import fit_normalization as FN
import model_input_v2 as MI

BANDS = C.BANDS


# ---------------------------------------------------------------- synthetic: definitions
def synth_arrays(n=12, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.normal(5.0, 3.0, size=(n, 5, 50, 50)).astype(np.float32)
    raw[:, 2:] = np.abs(raw[:, 2:]) * 40
    valid = np.ones((n, 5, 50, 50), np.uint8)
    valid[1, 2, 10:14, 10:14] = 0
    raw[1, 2][valid[1, 2] == 0] = np.nan
    bkg = rng.normal(1.0, 0.3, size=(n, 5)).astype(np.float32)
    bkg[:, 2:] = np.nan                               # SPIRE background exists in the files; irrelevant for x
    bkg[3, 0] = np.nan                                # a clump whose 70 um background is withheld
    scat = rng.uniform(0.5, 2.0, size=(n, 5))
    return raw, valid, bkg, scat


def brute_fit(raw, valid, bkg, scat, rows):
    s = [float(np.median(scat[rows, j])) for j in range(5)]
    use = [r for r in rows if np.isfinite(bkg[r, 0]) and np.isfinite(bkg[r, 1])]
    out = {}
    for j, b in enumerate(BANDS):
        ys = []
        for r in use:
            for yy in range(50):
                for xx in range(50):
                    if valid[r, j, yy, xx]:
                        x = float(raw[r, j, yy, xx]) - (float(bkg[r, j]) if b in (70, 160) else 0.0)
                        ys.append(np.arcsinh(x / s[j]))
        ys = np.array(ys)
        out[b] = (s[j], ys.mean(), ys.std(), ys.size)
    return out


def test_fit_matches_brute_force_loop_and_ignores_other_rows():
    raw, valid, bkg, scat = synth_arrays()
    rows = np.array([0, 1, 3, 4, 7, 9])
    # make non-training rows absurd: they must not influence the fit
    raw2 = raw.copy()
    raw2[[2, 5, 6, 8, 10, 11]] = 1e6
    scat2 = scat.copy()
    scat2[[2, 5, 6, 8, 10, 11]] = 1e3
    res = FN.fit_one(raw2, valid, bkg, scat2, rows, chunk=3)
    ref = brute_fit(raw, valid, bkg, scat, rows)
    for b in BANDS:
        s, mu, sd, n = ref[b]
        assert res["s_band"][str(b)] == pytest.approx(s, rel=1e-13)
        assert res["mu_band"][str(b)] == pytest.approx(mu, rel=1e-10, abs=1e-12)
        assert res["sigma_band"][str(b)] == pytest.approx(sd, rel=1e-10)
        assert res["n_pixels"][str(b)] == n
    assert res["n_clumps_background_withheld_70_or_160"] == 1


def test_filled_pixels_are_excluded_from_the_fit():
    raw, valid, bkg, scat = synth_arrays()
    rows = np.array([0, 1, 4])
    a = FN.fit_one(raw, valid, bkg, scat, rows)
    raw_f = raw.copy()
    raw_f[1, 2][valid[1, 2] == 0] = 1e5            # whatever is stored under an invalid pixel never enters
    b = FN.fit_one(raw_f, valid, bkg, scat, rows)
    assert a == b
    assert a["n_pixels"]["250"] == 3 * 2500 - 16


def test_normalize_stack_formula_fill_and_background():
    raw, valid, bkg, scat = synth_arrays()
    bkg[:, :2] = np.abs(bkg[:, :2]) + 0.1
    const = {"s_band": np.array([1.0, 2.0, 30.0, 40.0, 50.0]), "mu_band": np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
             "sigma_band": np.array([1.5, 1.6, 1.7, 1.8, 1.9])}
    z, filled = MI.normalize_stack(raw[:3], valid[:3], bkg[:3], const)
    assert z.dtype == np.float32 and np.isfinite(z).all()
    assert filled[1, 2].sum() == 16 and filled.sum() == 16
    # independent formula for one valid pixel in each band
    for j, b in enumerate(BANDS):
        x = float(raw[0, j, 5, 7]) - (float(bkg[0, j]) if b in (70, 160) else 0.0)
        exp = (np.arcsinh(x / const["s_band"][j]) - const["mu_band"][j]) / const["sigma_band"][j]
        assert z[0, j, 5, 7] == pytest.approx(exp, rel=1e-5, abs=1e-6)
    # a filled pixel carries the normalised value of its nearest valid neighbour (tie: lowest row, then lowest column)
    f, _ = MI.nearest_valid_fill(raw[1, 2], valid[1, 2].astype(bool))
    x = f.astype(np.float64)
    exp = (np.arcsinh(x / 30.0) - 0.3) / 1.7
    assert np.allclose(z[1, 2], exp, rtol=1e-5, atol=1e-6)


def test_withheld_background_cannot_be_made_into_a_model_input():
    raw, valid, bkg, _ = synth_arrays()
    const = {k: np.ones(5) for k in ("s_band", "mu_band", "sigma_band")}
    with pytest.raises(ValueError):
        MI.normalize_stack(raw[3:4], valid[3:4], bkg[3:4], const)


def test_layer_names_per_sample_and_flags():
    assert MI.layer_names("A") == ["B70", "B160", "B250", "B350", "B500", "ELLIPSE"]
    assert MI.layer_names("B") == MI.layer_names("C") == ["B70", "B160", "B250", "B350", "B500", "ELLIPSE", "VALIDITY"]
    assert MI.layer_names("B", drop_ellipse=True) == ["B70", "B160", "B250", "B350", "B500", "VALIDITY"]
    assert MI.layer_names("B", drop_validity=True) == ["B70", "B160", "B250", "B350", "B500", "ELLIPSE"]
    assert MI.layer_names("A", drop_validity=True) == MI.layer_names("A")      # A has no validity layer
    assert MI.layer_names("B", True, True) == ["B70", "B160", "B250", "B350", "B500"]
    with pytest.raises(ValueError):
        MI.layer_names("D")


# ---------------------------------------------------------------- real outputs
def test_constants_json_structure_and_training_only(out_dir):
    c = json.loads((out_dir / "normalization_constants.json").read_text())
    assert set(c["samples"]) == {"A", "B", "C"}
    for S in "ABC":
        assert set(c["samples"][S]) == {"0", "1", "5"}
        for b in "015":
            e = c["samples"][S][b]
            tr = pd.read_csv(out_dir / "splits" / S / f"train_buffer_{b}arcmin.csv")
            assert e["n_clumps_in_training_set"] == len(tr)
            for k in ("s_band", "mu_band", "sigma_band"):
                assert set(e[k]) == {"70", "160", "250", "350", "500"} and all(np.isfinite(list(e[k].values())))
            assert all(v > 0 for v in e["s_band"].values()) and all(v > 0 for v in e["sigma_band"].values())
    assert c["partitions_used"] == "train only"


def test_constants_refit_independently_from_the_fits_files_for_a_subset(out_dir):
    """s_band refit from the manifest (float64) and mu / sigma for sample A buffer 5 from the arrays with an independent loop."""
    c = json.loads((out_dir / "normalization_constants.json").read_text())["samples"]["A"]["5"]
    man = pd.read_csv(out_dir / "cutout_manifest.csv", float_precision="round_trip").set_index("clump_id")
    tr = pd.read_csv(out_dir / "splits" / "A" / "train_buffer_5arcmin.csv")
    sub = man.loc[tr.clump_id]
    for b in BANDS:
        v = sub[f"bkg_sig_{b}"].to_numpy(float)
        assert c["s_band"][str(b)] == float(np.median(v[np.isfinite(v)]))
    raw = np.load(out_dir / "arrays" / "raw_bands.npy", mmap_mode="r")
    val = np.load(out_dir / "arrays" / "valid.npy", mmap_mode="r")
    bkg = np.load(out_dir / "arrays" / "background.npy")
    rows = sub.row.to_numpy()
    j = BANDS.index(350)
    tot = n = 0
    for r in rows:
        x = np.asarray(raw[r, j], dtype=np.float64)[np.asarray(val[r, j]).astype(bool)]
        tot += np.arcsinh(x / c["s_band"]["350"]).sum()
        n += x.size
    assert tot / n == pytest.approx(c["mu_band"]["350"], rel=1e-9, abs=1e-12)
    assert n == c["n_pixels"]["350"]


@pytest.mark.parametrize("S,chan", [("A", 6), ("B", 7), ("C", 7)])
def test_loader_shapes_labels_and_alignment_train(out_dir, S, chan):
    li = MI.load_inputs(S, 5, "train", task="presence")
    assert li.X.shape == (len(li.ids), chan, 50, 50) and li.X.dtype == np.float32 and np.isfinite(li.X).all()
    assert li.y is not None and set(np.unique(li.y)) <= {0.0, 1.0} and len(li.y) == len(li.ids)
    y = pd.read_csv(out_dir / "catalogue_inputs" / S / "y_train_buffer_5arcmin.csv",
                    usecols=["clump_id", "cell_D__has_detected_yso", "cell_D__eligible_presence"])
    y = y[y.cell_D__eligible_presence]
    assert y.clump_id.tolist() == li.ids.tolist() and np.array_equal(y.cell_D__has_detected_yso.to_numpy(float), li.y)
    # ellipse layer is the stored 0/1 mask; validity layer is 0/1
    assert set(np.unique(li.X[:, 5])) <= {0.0, 1.0}
    if chan == 7:
        assert set(np.unique(li.X[:, 6])) <= {0.0, 1.0}


def test_loader_tasks_and_layer_flags_validation(out_dir):
    pres = MI.load_inputs("B", 0, "validation", task="presence")
    binc = MI.load_inputs("B", 0, "validation", task="binary_class")
    allr = MI.load_inputs("B", 0, "validation", task=None)
    assert allr.y is None and len(allr.ids) == 2834 and len(pres.ids) <= 2834 and len(binc.ids) < len(pres.ids)
    assert set(np.unique(binc.y)) <= {0.0, 1.0}
    noell = MI.load_inputs("B", 0, "validation", task=None, drop_ellipse=True)
    assert noell.X.shape[1] == 6 and noell.channels[-1] == "VALIDITY"
    assert np.array_equal(noell.X[:, :5], allr.X[:, :5]) and np.array_equal(noell.X[:, 5], allr.X[:, 6])
    noval = MI.load_inputs("B", 0, "validation", task=None, drop_validity=True)
    assert noval.X.shape[1] == 6 and noval.channels[-1] == "ELLIPSE" and np.array_equal(noval.X[:, :6], allr.X[:, :6])
    a = MI.load_inputs("A", 0, "validation", task=None)
    assert a.X.shape[1] == 6 and a.n_filled_pixels == 0 and a.n_rows_with_fill == 0
    assert allr.n_rows_with_fill > 0 and (allr.X[:, 6].min(axis=(1, 2)) == 0).sum() == allr.n_rows_with_fill


def test_normalised_training_pixels_have_zero_mean_unit_std_per_band(out_dir):
    """Sample A buffer 0 has no filled pixels, so z of the loaded training images must have mean 0 and std 1 over valid pixels
    of the clumps used in the fit (all with usable backgrounds)."""
    li = MI.load_inputs("A", 0, "train", task=None)
    valid = np.load(out_dir / "arrays" / "valid.npy", mmap_mode="r")
    bkg = np.load(out_dir / "arrays" / "background.npy")
    ok = np.isfinite(bkg[li.rows][:, :2]).all(axis=1)
    for j in range(5):
        v = np.asarray(valid[li.rows[ok], j]).astype(bool)
        z = li.X[ok, j][v].astype(np.float64)
        assert abs(z.mean()) < 5e-5 and abs(z.std() - 1.0) < 5e-5


def test_test_partition_is_locked():
    with pytest.raises(MI.TestPartitionLocked):
        MI.load_inputs("B", 0, "test")
    with pytest.raises(MI.TestPartitionLocked):
        MI.load_inputs("A", 5, "test", task=None)
    with pytest.raises(ValueError):
        MI.load_inputs("B", 2, "train")
    with pytest.raises(ValueError):
        MI.load_inputs("B", 0, "train", task="nonsense")
