"""Synthetic end-to-end tests of 02_probe_save.py (sample B; plain-scikit-learn references built in synth.make_probe_world)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import r2s_common as C
import synth


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from conftest import load_script
    mod = load_script("02_probe_save")
    PL = mod.load_probe_lib()
    root = tmp_path_factory.mktemp("probe_world")
    w = synth.make_probe_world(root, PL, mod)
    synth.add_probe_refs(w, PL, mod)
    w["root"], w["mod"], w["PL"] = root, mod, PL
    return w


def run(w, out, *extra, monkeypatch=None, stack=True):
    mod = w["mod"]
    mod.round2_stack = lambda: stack
    args = ["--export-dir", str(w["exp"]), "--meta-dir", str(w["exp"]), "--features-dir", str(w["feat"]), "--fits-dir", str(w["fits"]),
            "--selected-configs", str(w["sel"]), "--cat-inputs", str(w["cat"]), "--ref-probe-preds", str(w["refs"]),
            "--out", str(out / "models"), "--manifest", str(out / "m.json"), "--samples", "B", "--skip-input-pins", *extra]
    return mod.main(args)


def test_all_three_groups_are_saved_and_match_the_references_exactly(world, tmp_path):
    rc = run(world, tmp_path)
    assert rc == 0
    m = json.loads((tmp_path / "m.json").read_text())
    groups = {}
    for v in m["models"].values():
        groups[v["group"]] = groups.get(v["group"], 0) + 1
    assert groups == {"v1": 30, "shared": 9, "combo": 12}
    assert m["any_check_failed"] is False and m["test_partition_opened"] is False and m["max_abs_diff_vs_round2_overall"] == 0.0
    for stem, v in m["models"].items():
        d = {"v1": "v1_selected", "shared": "catrerun_refit_shared", "combo": "catrerun_combos"}[v["group"]]
        npz, js = tmp_path / "models" / d / f"{stem}.npz", tmp_path / "models" / d / f"{stem}.json"
        assert C.sha256_file(npz) == v["file"]["sha256"]
        z = np.load(npz, allow_pickle=False)                                  # no pickles
        assert {"coef", "intercept", "mu", "sd", "penalty", "sk_param", "n_train", "val_pred", "is_logistic"} <= set(z.files)
        assert all(z[k].dtype.kind in "biuf" for k in z.files)
        side = json.loads(js.read_text())
        assert side["verification_vs_round2"]["status"] == "ok"
        assert side["verification_vs_round2"]["saved_arrays_vs_sklearn_max_abs_diff"] <= 1e-9
        assert side["penalty"] == float(z["penalty"]) and side["n_train"] == int(z["n_train"]) and side["labels_version"] == "v3.1"
        assert side["coef_shape" if False else "n_features"] == z["coef"].shape[0] == z["mu"].shape[0] == z["sd"].shape[0]
    # aliases of the catalogue re-run's refit_probe_own entries
    aliased = {a for v in m["models"].values() for a in v["also_registered_as"]}
    assert aliased == {f"refit_probe_own__B__{t}__{k}" for t in synth.TASKS for k in ("resnet18", "convnext_tiny", "brightness")}


def test_saved_arrays_alone_reproduce_the_validation_prediction(world, tmp_path):
    mod, S = world["mod"], world["S"]
    assert run(world, tmp_path) == 0
    key = "B__resnet18__field_target__none__presence"
    z = C.load_npz_nopickle(tmp_path / "models/v1_selected" / f"{key}.npz")
    F = S.feature_block("resnet18", "field_target", "none")
    tr, va = S.own_rows("presence")
    p = mod.predict_from_arrays(z, F[va])
    assert np.max(np.abs(p - z["val_pred"])) <= 1e-9
    assert z["n_train"] == len(tr) and z["is_logistic"] == 1
    # ridge
    z2 = C.load_npz_nopickle(tmp_path / "models/v1_selected/B__brightness__brightness__none__mean_class.npz")
    F2 = S.feature_block("brightness", "brightness", "none")
    tr2, va2 = S.own_rows("mean_class")
    assert z2["is_logistic"] == 0 and np.max(np.abs(mod.predict_from_arrays(z2, F2[va2]) - z2["val_pred"])) <= 1e-9
    # validity column is the last feature of the "+validity" configurations
    zv = C.load_npz_nopickle(tmp_path / "models/v1_selected/B__resnet18__field__validity__binary_class.npz")
    assert zv["coef"].shape[0] == S.feature_block("resnet18", "field", "validity").shape[1] == S.feature_block("resnet18", "field", "none").shape[1] + 1


def test_combo_recipe_from_raw_catalogue_rows(world, tmp_path):
    """Apply the documented combo recipe (non-finite -> NaN, signed log1p on the first 12 columns, NaN -> cat_median) to raw rows."""
    mod, S, PL = world["mod"], world["S"], world["PL"]
    assert run(world, tmp_path) == 0
    mid = "combo_catalogue+brightness__B__binary_class"
    z = C.load_npz_nopickle(tmp_path / "models/catrerun_combos" / f"{mid}.npz")
    members = pd.read_csv(world["cat"] / "membership.csv", dtype={"clump_id": str})
    _, sh_va = mod.shared_ids(members, "B", "binary_class")
    raw = pd.read_csv(world["cat"] / "catalogue_binary_class_validation.csv", dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id").loc[sh_va, mod.FEATURES].to_numpy(float)
    A = raw.copy()
    A[~np.isfinite(A)] = np.nan
    for j in range(12):
        A[:, j] = np.sign(A[:, j]) * np.log1p(np.abs(A[:, j]))
    bad = np.isnan(A)
    A[bad] = np.broadcast_to(z["cat_median"], A.shape)[bad]
    r_va = np.array([S.row_of[c] for c in sh_va])
    F = np.hstack([A, S.bright["brightness"][r_va]])
    assert np.max(np.abs(mod.predict_from_arrays(z, F) - z["val_pred"])) <= 1e-9


def test_other_scikit_learn_stack_is_reported_not_failed(world, tmp_path):
    """On a stack that is not the round-2 probe stack a difference is reported (status 'reported'), on the round-2 stack it is a failure."""
    refs2 = tmp_path / "refs"
    refs2.mkdir()
    for f in world["refs"].glob("refit_shared__B__binary_class__brightness.npz"):
        z = dict(np.load(f))
        z["val_pred"] = z["val_pred"] + 1e-3
        np.savez(refs2 / f.name, **z)
    w2 = dict(world)
    w2["refs"] = refs2
    for f in world["refs"].glob("*.npz"):
        if not (refs2 / f.name).exists():
            (refs2 / f.name).write_bytes(f.read_bytes())
    rc_other = run(w2, tmp_path / "a", "--groups", "shared", "--tasks", "binary_class", stack=False)
    rc_round2 = run(w2, tmp_path / "b", "--groups", "shared", "--tasks", "binary_class", stack=True)
    assert rc_other == 0 and rc_round2 == 3
    m = json.loads((tmp_path / "a/m.json").read_text())
    assert m["models"]["refit_shared__B__binary_class__brightness"]["verification_status"] == "reported"
    assert m["stack_matches_round2_probe_environment"] is False
    m2 = json.loads((tmp_path / "b/m.json").read_text())
    assert m2["failed"] == ["refit_shared__B__binary_class__brightness"]


def test_overwrite_is_refused_and_only_filter_works(world, tmp_path):
    assert run(world, tmp_path, "--only", "B__brightness__brightness__none__presence") == 0
    assert json.loads((tmp_path / "m.json").read_text())["n_models"] == 1
    with pytest.raises(FileExistsError):
        run(world, tmp_path, "--only", "B__brightness__brightness__none__presence")
    assert run(world, tmp_path, "--only", "B__brightness__brightness__none__presence", "--overwrite") == 0


def test_a_test_partition_in_the_index_is_rejected(world, tmp_path):
    exp2 = tmp_path / "exp"
    exp2.mkdir()
    for f in world["exp"].iterdir():
        (exp2 / f.name).write_bytes(f.read_bytes())
    ix = pd.read_csv(exp2 / "B_index.csv", dtype={"clump_id": str})
    ix.loc[0, "partition"] = "test"
    ix.to_csv(exp2 / "B_index.csv", index=False)
    w2 = dict(world)
    w2["exp"] = exp2
    with pytest.raises(AssertionError):
        run(w2, tmp_path / "o")
