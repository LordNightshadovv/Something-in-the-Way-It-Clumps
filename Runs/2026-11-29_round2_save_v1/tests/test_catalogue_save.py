"""Synthetic end-to-end tests of 01_catalogue_save.py (no project data).  Random forests run everywhere; LightGBM tests need lightgbm
and run on the CPU through --device-override (the frozen device is cuda)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import r2s_common as C
import synth


def run(cat_mod, tmp, inputs, name, *extra, families=("random_forest",), tasks=synth.TASKS, cohorts=("own", "shared_B", "shared_A"), ref=None):
    out = tmp / name
    args = ["--inputs", str(inputs), "--out", str(out / "models"), "--pred-dir", str(out / "preds"), "--manifest", str(out / "m.json"),
            "--families", *families, "--tasks", *tasks, "--cohorts", *cohorts, "--skip-input-pins"]
    if ref is not None:
        args += ["--ref-preds", str(ref)]
    rc = cat_mod.main(args + list(extra))
    return rc, out


def test_random_forest_models_are_saved_verified_and_reproducible(tmp_path, cat_mod):
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    rc, a = run(cat_mod, tmp_path, inputs, "a")
    assert rc == 0
    m = json.loads((a / "m.json").read_text())
    assert m["n_models"] == 9 and m["test_partition_opened"] is False and m["partitions_used"] == ["train", "validation"]
    for cohort in ("own", "shared_B", "shared_A"):
        for task in synth.TASKS:
            stem = f"{cohort}__{task}__random_forest"
            side = json.loads((a / "models" / f"{stem}.json").read_text())
            jl = a / "models" / f"{stem}.joblib"
            assert jl.is_file() and C.sha256_file(jl) == side["files"]["joblib"]["sha256"] == m["models"][f"r2_catalogue_{cohort}_{task}_random_forest"]["files"]["joblib"]["sha256"]
            assert side["labels_version"] == "v3.1" and side["config"]["seed"] == 42 and side["status"] == "validation_only"
            assert side["checks"]["joblib_reload_vs_in_memory"]["status"] == "ok"
            assert side["transform"]["features_"] == synth.FEATURES and len(side["transform"]["scaler_mean"]) == 14
    # shared cohorts are strict subsets of the own cohort (membership filter); sizes recorded
    own = json.loads((a / "models/own__presence__random_forest.json").read_text())
    shb = json.loads((a / "models/shared_B__presence__random_forest.json").read_text())
    assert own["n_train"] == 260 and 0 < shb["n_train"] < own["n_train"]
    # second run against the first run's predictions as the "round-2" reference: random forests must agree exactly (<= 1e-9)
    rc2, b = run(cat_mod, tmp_path, inputs, "b", ref=a / "preds")
    assert rc2 == 0
    m2 = json.loads((b / "m.json").read_text())
    assert all(v["verification_status"] == "ok" and v["max_abs_diff_vs_round2"] <= 1e-9 for v in m2["models"].values())


def test_a_wrong_reference_is_a_failure_and_overwrite_is_refused(tmp_path, cat_mod):
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    rc, a = run(cat_mod, tmp_path, inputs, "a", tasks=("binary_class",), cohorts=("own",))
    assert rc == 0
    ref = tmp_path / "ref"
    ref.mkdir()
    df = pd.read_csv(a / "preds/own__binary_class__random_forest.csv", dtype={"clump_id": str}, float_precision="round_trip")
    df.loc[0, "probability_class_1"] += 1e-3
    df.to_csv(ref / "own__binary_class__random_forest.csv", index=False, float_format="%.17g")
    rc2, b = run(cat_mod, tmp_path, inputs, "b", tasks=("binary_class",), cohorts=("own",), ref=ref)
    assert rc2 == 3                                                            # models saved, run flagged
    assert (b / "models/own__binary_class__random_forest.joblib").is_file()
    assert json.loads((b / "m.json").read_text())["any_check_failed"] is True
    # ids differing from the reference are a mismatch too
    df2 = df.copy()
    df2.loc[0, "clump_id"] = "999999"
    df2.to_csv(ref / "own__binary_class__random_forest.csv", index=False, float_format="%.17g")
    rc3, _ = run(cat_mod, tmp_path, inputs, "c", tasks=("binary_class",), cohorts=("own",), ref=ref)
    assert rc3 == 3
    # a second run into the same models dir does not overwrite
    with pytest.raises(FileExistsError):
        cat_mod.main(["--inputs", str(inputs), "--out", str(a / "models"), "--pred-dir", str(tmp_path / "p2"), "--manifest", str(tmp_path / "m2.json"),
                      "--families", "random_forest", "--tasks", "binary_class", "--cohorts", "own", "--skip-input-pins"])
    rc4 = cat_mod.main(["--inputs", str(inputs), "--out", str(a / "models"), "--pred-dir", str(tmp_path / "p2"), "--manifest", str(tmp_path / "m2.json"),
                        "--families", "random_forest", "--tasks", "binary_class", "--cohorts", "own", "--skip-input-pins", "--overwrite"])
    assert rc4 == 0


def test_saved_forest_predicts_like_the_in_memory_model(tmp_path, cat_mod):
    """Load the saved joblib (own output, hash checked) and predict a validation row with the documented recipe."""
    import joblib
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    rc, a = run(cat_mod, tmp_path, inputs, "a", tasks=("mean_class",), cohorts=("own",))
    assert rc == 0
    side = json.loads((a / "models/own__mean_class__random_forest.json").read_text())
    jl = a / "models/own__mean_class__random_forest.joblib"
    assert C.sha256_file(jl) == side["files"]["joblib"]["sha256"]
    model = joblib.load(jl)
    va = pd.read_csv(inputs / "catalogue_mean_class_validation.csv", dtype={"clump_id": str}, float_precision="round_trip")
    pred = model.predict(va[synth.FEATURES])
    saved = pd.read_csv(a / "preds/own__mean_class__random_forest.csv", float_precision="round_trip")
    assert np.max(np.abs(pred - saved["predicted"].to_numpy())) <= 1e-12
    assert pred.min() >= 1.0 and pred.max() <= 2.0                              # the frozen scoring clip [1, 2]


def test_input_pins_are_enforced_on_real_names(tmp_path, cat_mod):
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    with pytest.raises(ValueError, match="pinned"):
        cat_mod.main(["--inputs", str(inputs), "--out", str(tmp_path / "o"), "--pred-dir", str(tmp_path / "p"), "--manifest", str(tmp_path / "m.json"),
                      "--families", "random_forest", "--tasks", "binary_class", "--cohorts", "own"])


def test_tampered_frozen_model_is_rejected(tmp_path, monkeypatch):
    """A model.py whose SHA-256 is not the pinned one is never imported (only the tampered copy is searchable here)."""
    import shutil
    orig = tmp_path / "orig"
    orig.mkdir()
    shutil.copy(C.find_original("frozen_model.py"), orig / "model.py")
    C.find_original("frozen_model.py", [orig])                                  # the genuine copy is accepted
    (orig / "model.py").write_text((orig / "model.py").read_text() + "\n# tampered\n")
    monkeypatch.setattr(C, "ROOT", tmp_path / "no_repo")
    monkeypatch.setattr(C, "HERE", tmp_path / "no_scripts")
    with pytest.raises(FileNotFoundError, match="pinned"):
        C.find_original("frozen_model.py", [orig])


def test_lightgbm_models_native_text_and_cpu_override(tmp_path, cat_mod):
    lgb = pytest.importorskip("lightgbm", reason="LightGBM is installed on pt10 (round-2 venv), not on the Mac")
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    rc, a = run(cat_mod, tmp_path, inputs, "a", "--device-override", "cpu", families=("lightgbm",), cohorts=("own", "shared_A"))
    assert rc == 0
    m = json.loads((a / "m.json").read_text())
    assert m["device_override"] == "cpu" and m["n_models"] == 6
    for task in synth.TASKS:
        stem = f"own__{task}__lightgbm"
        side = json.loads((a / "models" / f"{stem}.json").read_text())
        txt = a / "models" / f"{stem}.lgbm.txt"
        assert side["device_overridden"] is True and side["frozen_config_device"] == "cuda" and side["config"]["device"] == "cpu"
        assert side["checks"]["native_text_vs_in_memory"]["status"] == "ok" and side["checks"]["joblib_reload_vs_in_memory"]["status"] == "ok"
        assert C.sha256_file(txt) == side["files"]["lightgbm_text"]["sha256"]
        # the native text model alone reproduces the saved predictions from the scaled features of the sidecar
        va = pd.read_csv(inputs / f"catalogue_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip")
        t = side["transform"]
        X = (va[t["usable_features"]].to_numpy(float) - np.array(t["scaler_mean"])) / np.array(t["scaler_scale"])
        pred = lgb.Booster(model_file=str(txt)).predict(X)
        saved = pd.read_csv(a / "preds" / f"{stem}.csv", float_precision="round_trip")
        col = "raw_prediction" if task == "mean_class" else "probability_class_1"
        assert np.max(np.abs(pred - saved[col].to_numpy())) <= 1e-12
        assert side["verification_vs_round2"]["status"] == "no_reference"


def test_cpu_lightgbm_is_deterministic_across_runs(tmp_path, cat_mod):
    """What round 3 will rely on: device cpu + deterministic=True (set by the frozen _lightgbm helper) gives bit-identical models."""
    pytest.importorskip("lightgbm")
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    outs = []
    for name in ("x", "y"):
        rc, o = run(cat_mod, tmp_path, inputs, name, "--device-override", "cpu", families=("lightgbm",), tasks=("presence",), cohorts=("own",))
        assert rc == 0
        outs.append(o)
    a = pd.read_csv(outs[0] / "preds/own__presence__lightgbm.csv", float_precision="round_trip")
    b = pd.read_csv(outs[1] / "preds/own__presence__lightgbm.csv", float_precision="round_trip")
    assert np.array_equal(a.probability_class_1.to_numpy(), b.probability_class_1.to_numpy())
    assert (outs[0] / "models/own__presence__lightgbm.lgbm.txt").read_text() == (outs[1] / "models/own__presence__lightgbm.lgbm.txt").read_text()


def test_policy_table():
    assert C.comparison_policy("random_forest", "presence", "cpu") == "exact"
    assert C.comparison_policy("lightgbm", "binary_class", "cuda") == "near"
    assert C.comparison_policy("lightgbm", "mean_class", "cuda") == "near"
    assert C.comparison_policy("lightgbm", "presence", "cuda") == "reported"
    assert C.compare_arrays(np.zeros(3), np.zeros(3) + 0.1, "reported")["status"] == "reported"
    assert C.compare_arrays(np.zeros(3), np.zeros(3) + 1e-8, "near")["status"] == "ok"
    assert C.compare_arrays(np.zeros(3), np.zeros(3) + 1e-8, "exact")["status"] == "MISMATCH"
    assert C.compare_arrays(np.zeros(3), np.zeros(4), "exact")["status"] == "MISMATCH"
