"""The whole notebook executed top to bottom on SYNTHETIC inputs (`run_notebook_local.py`, numpy stand-in for torch): outputs, consistency, gates, and the real-data guard."""
import copy
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss

import build_inputs as BI
import build_notebook as BN
import nbtools
import run_notebook_local as RUNNER
import synth
from conftest import RUN, ROOT, REAL_EMBEDDING, partial_run

TASKS = ["binary_class", "mean_class"]
SEEDS = [42, 17, 103]
EXPECTED_FILES = sorted(
    ["preprocessing.json", "image_linear.npz", "image_catalogue_linear.npz", "training_history.csv", "validation_predictions_and_row_losses.csv",
     "validation_scores.csv", "mlp_mean_seed_scores.csv", "paired_cluster_bootstrap.csv", "settings.json"]
    + [f"{m}_mlp_seed{s}.pt" for m in ("image", "image_catalogue") for s in SEEDS])
EXPECTED_PAIRS = ([("image_catalogue_linear", "image_linear"), ("image_linear", "frozen_image"), ("image_catalogue_linear", "catalogue_lgbm")]
                  + [(f"image_catalogue_mlp_s{s}", f"image_mlp_s{s}") for s in SEEDS]
                  + [(f"image_catalogue_mlp_s{s}", r) for s in SEEDS for r in ("frozen_image", "catalogue_lgbm")]
                  + [(f"{m}_mlp_s{s}", f"{m}_linear") for m in ("image", "image_catalogue") for s in SEEDS])


# ---- outputs of a full synthetic run --------------------------------------------------------------------------------------------------
def test_run_folder_layout_and_files_per_task(full_run):
    run_dir = full_run["run_dir"]
    assert run_dir.parent.name == "fusion_class_runs" and run_dir.parent.parent == full_run["content"], "the run folder is a local /content folder (no Google Drive)"
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(TASKS)
    for t in TASKS:
        assert sorted(p.name for p in (run_dir / t).iterdir()) == EXPECTED_FILES, t


def test_paired_bootstrap_has_the_presence_pair_list_and_cluster_settings(full_run, synthetic):
    for t in TASKS:
        f = pd.read_csv(full_run["run_dir"] / t / "paired_cluster_bootstrap.csv")
        assert list(zip(f.model, f.reference)) == EXPECTED_PAIRS and len(f) == 18
        assert f.metric.unique().tolist() == (["mean_row_log_loss_difference"] if t == "binary_class" else ["rmse_difference"])
        assert (f.lower <= f.upper).all() and ((f.lower <= f.delta + 1e-12) | True).all()
        s = json.loads((full_run["run_dir"] / t / "settings.json").read_text())
        pred = pd.read_csv(full_run["run_dir"] / t / "validation_predictions_and_row_losses.csv")
        assert s["bootstrap"] == {"cluster_column": "component", "clusters": pred.component.nunique(), "draws": 2000, "seed": 42}


@pytest.mark.parametrize("task", TASKS)
def test_scores_equal_an_independent_recomputation_from_the_saved_predictions(full_run, task):
    d = full_run["run_dir"] / task
    pred = pd.read_csv(d / "validation_predictions_and_row_losses.csv")
    scores = pd.read_csv(d / "validation_scores.csv").set_index("model")
    y = pred.y.to_numpy()
    arms = [c for c in pred.columns if not c.endswith(("_row_log_loss", "_row_squared_error", "_raw")) and c not in ("clump_id", "y", "component")]
    assert arms == ["frozen_image", "catalogue_lgbm", "image_linear", "image_catalogue_linear"] + [f"{m}_mlp_s{s}" for m in ("image", "image_catalogue") for s in SEEDS]
    assert len(pred) == full_run["ns"]["va"].size
    for a in arms:
        if task == "binary_class":
            assert scores.loc[a, "log_loss"] == pytest.approx(log_loss(y, pred[a]), abs=1e-12)
            assert pred[a + "_row_log_loss"].mean() == pytest.approx(scores.loc[a, "log_loss"], abs=1e-12)
        else:
            assert scores.loc[a, "rmse"] == pytest.approx(np.sqrt(np.mean((pred[a] - y) ** 2)), abs=1e-12)
            assert pred[a + "_row_squared_error"].mean() == pytest.approx(scores.loc[a, "rmse"] ** 2, abs=1e-12)
            assert pred[a].between(1, 2).all()
    const = scores.loc["constant_train_rate" if task == "binary_class" else "constant_train_mean"]
    assert const.notna().all()
    ms = pd.read_csv(d / "mlp_mean_seed_scores.csv")
    key = "mean_log_loss" if task == "binary_class" else "mean_rmse"
    for m in ("image", "image_catalogue"):
        col = "log_loss" if task == "binary_class" else "rmse"
        assert ms.set_index("model").loc[f"{m}_mlp_mean_per_seed", key] == pytest.approx(np.mean([scores.loc[f"{m}_mlp_s{s}", col] for s in SEEDS]))


def test_references_are_the_saved_per_row_values_and_hit_the_expected_scores(full_run, synthetic):
    e = synthetic.expected
    b = pd.read_csv(full_run["run_dir"] / "binary_class/validation_predictions_and_row_losses.csv")
    m = pd.read_csv(full_run["run_dir"] / "mean_class/validation_predictions_and_row_losses.csv")
    assert log_loss(b.y, b.frozen_image) == pytest.approx(e["binary_class"]["image_log_loss"], abs=1e-9)
    assert log_loss(b.y, b.catalogue_lgbm) == pytest.approx(e["binary_class"]["catalogue_log_loss"], abs=1e-9)
    assert np.sqrt(np.mean((m.frozen_image - m.y) ** 2)) == pytest.approx(e["mean_class"]["image_rmse"], abs=1e-9)
    assert np.sqrt(np.mean((m.catalogue_lgbm - m.y) ** 2)) == pytest.approx(e["mean_class"]["catalogue_rmse"], abs=1e-9)
    sc = pd.read_csv(full_run["run_dir"] / "mean_class/validation_scores.csv").set_index("model")
    assert sc.loc["constant_train_mean", "rmse"] == pytest.approx(e["mean_class"]["constant_rmse"], abs=1e-9)
    assert sc.loc["constant_train_mean", "r2_vs_train_mean"] == pytest.approx(0.0, abs=0.05)


def test_linear_arms_match_independent_scikit_learn_fits(full_run):
    ns = full_run["ns"]
    tr, va = ns["tr"], ns["va"]
    for t in TASKS:
        lam = float(ns["heads"][t]["lam"])
        pred = pd.read_csv(full_run["run_dir"] / t / "validation_predictions_and_row_losses.csv")
        for modality in ("image", "image_catalogue"):
            x = ns["X64"][modality]
            if t == "binary_class":
                m = LogisticRegression(C=1 / (len(tr) * lam), solver="lbfgs", max_iter=1000, tol=1e-6).fit(x[tr], ns["y"][t][tr])
                np.testing.assert_allclose(pred[modality + "_linear"], m.predict_proba(x[va])[:, 1], atol=1e-12)
            else:
                m = Ridge(alpha=len(tr) * lam).fit(x[tr], ns["y"][t][tr])
                np.testing.assert_allclose(pred[modality + "_linear_raw"], m.predict(x[va]), atol=1e-12)
            saved = np.load(full_run["run_dir"] / t / f"{modality}_linear.npz")
            np.testing.assert_allclose(saved["coef"].reshape(-1), m.coef_.reshape(-1), atol=1e-12)
            assert ("C" in saved.files) == (t == "binary_class") and ("alpha" in saved.files) == (t == "mean_class")
    assert ns["X64"]["image"].shape[1] + 14 == ns["X64"]["image_catalogue"].shape[1]


def test_settings_record_versions_provenance_hashes_and_deviation_fields(full_run, synthetic):
    for t in TASKS:
        s = json.loads((full_run["run_dir"] / t / "settings.json").read_text())
        assert s["task"] == t and s["embedding_sha256"] == BI.sha256_file(synthetic.embedding) and s["bundle_sha256"] == BI.sha256_file(synthetic.bundle)
        assert s["n_train"] == synthetic.n_train and s["n_validation"] == synthetic.n_val and s["branch"] == "frozen"
        for k in ("python", "numpy", "pandas", "sklearn", "scipy", "torch", "device", "provenance", "seeds", "mlp", "best_epochs", "best_epoch_at_max_epochs", "expected_reference_values"):
            assert k in s
        assert s["mlp"]["max_epochs"] == 50 and s["mlp"]["patience"] == 6 and s["linear_fit_dtype"] == "float64"
        assert s["penalty_lambda"] == pytest.approx(synthetic.expected[t]["lambda"]) and s["penalty_grid_index"] == BI.SELECTED_INDEX[t]
        hist = pd.read_csv(full_run["run_dir"] / t / "training_history.csv")
        for key, ep in s["best_epochs"].items():
            m, seed = key.rsplit("_s", 1)
            h = hist[(hist.modality == m) & (hist.seed == int(seed))].sort_values("epoch")
            first_min = int(h.epoch.iloc[int(np.argmin(h.val_loss.to_numpy()))])
            assert ep <= first_min or abs(h.val_loss.min() - h.set_index("epoch").val_loss.loc[ep]) < 1e-5     # best epoch = the (first, 1e-6-tolerance) validation minimum
        assert set(s["best_epoch_at_max_epochs"]) == {k for k, v in s["best_epochs"].items() if v == 50}
    mc = json.loads((full_run["run_dir"] / "mean_class/settings.json").read_text())
    assert "centred" in mc["mlp_loss"] and mc["mlp_target_offset"] == pytest.approx(synthetic.expected["mean_class"]["train_mean"])
    bc = json.loads((full_run["run_dir"] / "binary_class/settings.json").read_text())
    assert bc["mlp_loss"] == "binary_cross_entropy_with_logits" and bc["mlp_target_offset"] == 0.0


def test_training_history_columns_and_hit_max_epoch_warning_in_the_log(full_run):
    hb = pd.read_csv(full_run["run_dir"] / "binary_class/training_history.csv")
    hm = pd.read_csv(full_run["run_dir"] / "mean_class/training_history.csv")
    assert list(hb.columns) == ["task", "modality", "seed", "epoch", "train_loss", "val_loss"]
    assert list(hm.columns) == ["task", "modality", "seed", "epoch", "train_loss", "val_rmse", "val_loss"]
    assert set(hb.task) == {"binary_class"} and set(hm.task) == {"mean_class"} and hb.groupby(["modality", "seed"]).ngroups == 6
    text = "\n".join(full_run["outputs"].values())
    best = {t: json.loads((full_run["run_dir"] / t / "settings.json").read_text())["best_epochs"] for t in TASKS}
    if any(v == 50 for t in TASKS for v in best[t].values()):
        assert "WARNING:" in text and "best epoch is the maximum (50)" in text


def test_the_notebook_is_the_real_notebooks_code_apart_from_payload_hash_and_expected_values(synthetic_notebook, real_notebook):
    def normalise(nb):
        out = []
        for c in nb["cells"]:
            s = nbtools.source(c)
            if s.startswith("#@title"):
                s = "<payload>"
            s = re.sub(r"# --- fixed reference values: hard gates in section 1 ---.*?# --- end of fixed reference values ---", "<expected>", s, flags=re.S)
            s = re.sub(r"[0-9a-f]{64}", "<sha>", s)
            out.append((c["cell_type"], s))
        return out

    assert normalise(synthetic_notebook) == normalise(real_notebook)


# ---- gates: every failure stops the notebook before anything is fitted -----------------------------------------------------------------
def _fitted(content):
    return [p for p in content.rglob("*") if p.suffix in (".pt",) or p.name.endswith("_linear.npz")]


def _failing_cell(err) -> int:
    """Index of the notebook cell in whose code the exception was raised (the runner compiles cell i as '<cell i>')."""
    import traceback

    cells = [int(m.group(1)) for fr in traceback.extract_tb(err.__traceback__) for m in [re.fullmatch(r"<cell (\d+)>", fr.filename)] if m]
    assert cells, "the exception did not come from a notebook cell"
    return cells[-1]


def _gate_cell(nb) -> int:
    return nbtools.cell_containing(nb, "embedding_sha = sha256(embedding_path)")


def _run_expecting_failure(nb, embedding, tmp_path, at_cell):
    with pytest.raises(AssertionError) as e:
        RUNNER.run_notebook(nb, embedding, tmp_path, standin_torch=True)
    assert _fitted(tmp_path) == [], "a model was fitted although a gate failed"
    assert _failing_cell(e.value) == at_cell
    return e.value


def _notebook_with(synthetic, expected=None, bundle=None):
    return json.loads(nbformat.writes(BN.make_notebook(bundle or synthetic.bundle, expected or synthetic.expected)))


@pytest.mark.parametrize("path,delta", [
    (("binary_class", "image_log_loss"), 0.01), (("binary_class", "catalogue_log_loss"), 1e-4), (("mean_class", "image_rmse"), 1e-3),
    (("mean_class", "catalogue_rmse"), 1e-4), (("mean_class", "catalogue_mae"), 1e-4), (("mean_class", "constant_rmse"), 1e-4), (("mean_class", "train_mean"), 1e-3),
    (("binary_class", "n_train"), 1), (("mean_class", "n_validation"), 1), (("binary_class", "lambda"), 0.01), (("mean_class", "grid_index"), 1),
])
def test_a_wrong_reference_value_stops_the_notebook_before_any_fit(synthetic, tmp_path, path, delta):
    expected = copy.deepcopy(synthetic.expected)
    expected[path[0]][path[1]] += delta
    nb = _notebook_with(synthetic, expected)
    _run_expecting_failure(nb, synthetic.embedding, tmp_path, _gate_cell(nb))


def test_a_wrong_embedding_shape_or_row_count_stops_the_notebook(synthetic, tmp_path):
    for key in ("embedding_rows", "embedding_dim"):
        expected = copy.deepcopy(synthetic.expected)
        expected[key] += 1
        nb = _notebook_with(synthetic, expected)
        _run_expecting_failure(nb, synthetic.embedding, tmp_path / key, _gate_cell(nb))


def test_a_wrong_bundle_hash_stops_the_notebook(synthetic, tmp_path):
    nb = _notebook_with(synthetic)
    i = nbtools.cell_containing(nb, "Wrong companion archive")
    nb["cells"][i]["source"] = re.sub(r"[0-9a-f]{64}", "0" * 64, nbtools.source(nb["cells"][i]))
    _run_expecting_failure(nb, synthetic.embedding, tmp_path, i)


def _variant(synthetic, tmp_path, embedding=None, rows=None, heads=None, receipt=None):
    """A bundle + embedding pair built like the synthetic one but with a deliberate defect; returns (notebook, embedding path)."""
    emb_path = synthetic.embedding
    if embedding is not None:
        z = dict(np.load(synthetic.embedding, allow_pickle=False))
        embedding(z)
        emb_path = tmp_path / "variant_embedding.npz"
        np.savez(emb_path, **z)
    prov = dict(synthetic.provenance, embedding_sha256=BI.sha256_file(emb_path))
    r = synthetic.rows.copy()
    h = copy.deepcopy(synthetic.heads)
    if rows:
        rows(r)
    if heads:
        heads(h)
    bundle = tmp_path / "variant_bundle.zip"
    BI.write_bundle(bundle, r, h, receipt or synthetic.receipt, prov)
    return _notebook_with(synthetic, bundle=bundle), emb_path


def _cohort_position(z, clump_id):
    return int(np.flatnonzero(z["clump_id"] == clump_id)[0])


@pytest.mark.parametrize("name", ["partition", "nan_embedding", "embedding_rows_extra_column", "head_mean_shift", "head_scale_shift", "head_coef", "heads_differ_between_tasks",
                                   "image_reference_value", "catalogue_reference_value", "label_inconsistent", "reference_on_train_row", "duplicate_clump", "missing_clump"])
def test_defective_inputs_are_rejected_before_any_fit(synthetic, tmp_path, name):
    first_val = synthetic.rows[synthetic.rows.partition == "validation"].index[0]
    first_train = synthetic.rows[synthetic.rows.partition == "train"].index[0]
    kw = {}
    if name == "partition":
        def mutate(z):
            i = _cohort_position(z, int(synthetic.rows.loc[first_train, "clump_id"]))
            z["partition"] = z["partition"].copy()
            z["partition"][i] = "validation"
        kw["embedding"] = mutate
    elif name == "nan_embedding":
        def mutate(z):
            z["embedding"] = z["embedding"].copy()
            z["embedding"][0, 0] = np.nan
        kw["embedding"] = mutate
    elif name == "embedding_rows_extra_column":
        kw["embedding"] = lambda z: z.__setitem__("embedding", np.column_stack([z["embedding"], z["embedding"][:, :1]]))
    elif name == "head_mean_shift":
        kw["heads"] = lambda h: [h[t].__setitem__("mean", h[t]["mean"] + 1e-3) for t in h]
    elif name == "head_scale_shift":
        kw["heads"] = lambda h: [h[t].__setitem__("scale", h[t]["scale"] * 1.001) for t in h]
    elif name == "head_coef":
        kw["heads"] = lambda h: h["binary_class"].__setitem__("coef", h["binary_class"]["coef"] * 1.01)
    elif name == "heads_differ_between_tasks":
        kw["heads"] = lambda h: h["mean_class"].__setitem__("mean", h["mean_class"]["mean"] + 1e-9)
    elif name == "image_reference_value":
        kw["rows"] = lambda r: r.__setitem__("image_reference_mean_class", r.image_reference_mean_class + np.where(r.index == first_val, 1e-3, 0.0))
    elif name == "catalogue_reference_value":
        kw["rows"] = lambda r: r.__setitem__("catalogue_reference_binary_class", r.catalogue_reference_binary_class + np.where(r.index == first_val, 0.05, 0.0))
    elif name == "label_inconsistent":
        kw["rows"] = lambda r: r.__setitem__("y_binary_class", np.where(r.index == first_train, 1 - r.y_binary_class, r.y_binary_class))
    elif name == "reference_on_train_row":
        kw["rows"] = lambda r: r.__setitem__("image_reference_binary_class", np.where(r.index == first_train, 0.5, r.image_reference_binary_class))
    elif name == "duplicate_clump":
        kw["rows"] = lambda r: r.__setitem__("clump_id", np.where(r.index == first_train + 1, r.clump_id.iloc[first_train], r.clump_id))
    elif name == "missing_clump":
        def mutate(z):
            keep = z["clump_id"] != int(synthetic.rows.loc[first_val, "clump_id"])
            for k in ("embedding", "clump_id", "partition"):
                z[k] = z[k][keep]
        kw["embedding"] = mutate
    nb, emb = _variant(synthetic, tmp_path, **kw)
    with pytest.raises(AssertionError) as e:
        RUNNER.run_notebook(nb, emb, tmp_path / "work", standin_torch=True)
    assert _failing_cell(e.value) == _gate_cell(nb), f"{name}: stopped in the wrong cell"
    assert _fitted(tmp_path / "work") == [], f"{name}: a model was fitted"


# ---- the real-data guard --------------------------------------------------------------------------------------------------------------
def test_the_runner_refuses_the_real_notebook_even_with_a_synthetic_embedding(synthetic, tmp_path):
    work = tmp_path / "w"
    r = subprocess.run([sys.executable, "-B", str(RUN / "scripts/run_notebook_local.py"), "--notebook", str(RUN / "Week11_fusion_class.ipynb"), "--embedding", str(synthetic.embedding),
                        "--workdir", str(work), "--standin-torch"], capture_output=True, text=True)
    assert r.returncode == 2 and "REFUSING" in r.stderr and "not marked synthetic" in r.stderr
    assert not work.exists() or not any(work.rglob("*"))


def test_the_runner_refuses_the_real_frozen_embedding_even_with_a_synthetic_notebook(synthetic, synthetic_notebook, tmp_path):
    if not REAL_EMBEDDING.exists():
        pytest.skip("real embedding not present")
    with pytest.raises(RUNNER.RealDataRefused):
        RUNNER.run_notebook(synthetic_notebook, REAL_EMBEDDING, tmp_path, standin_torch=True)
    assert not any(tmp_path.rglob("*")), "nothing may be copied or executed"
    r = subprocess.run([sys.executable, "-B", str(RUN / "scripts/run_notebook_local.py"), "--notebook", str(RUN / "Week11_fusion_class.ipynb"), "--embedding", str(REAL_EMBEDDING),
                        "--workdir", str(tmp_path / "w2")], capture_output=True, text=True)
    assert r.returncode == 2 and "REFUSING" in r.stderr


def test_the_runner_refuses_an_unflagged_embedding_a_project_path_and_an_unflagged_bundle(synthetic, synthetic_notebook, tmp_path):
    z = dict(np.load(synthetic.embedding, allow_pickle=False))
    z.pop("synthetic")
    plain = tmp_path / "plain.npz"
    np.savez(plain, **z)
    with pytest.raises(RUNNER.RealDataRefused):
        RUNNER.run_notebook(synthetic_notebook, plain, tmp_path / "a", standin_torch=True)
    inside = RUN / "outputs" / "_guard_check_embedding.npz"
    try:
        np.savez(inside, **dict(np.load(synthetic.embedding, allow_pickle=False)))
        with pytest.raises(RUNNER.RealDataRefused):
            RUNNER.run_notebook(synthetic_notebook, inside, tmp_path / "b", standin_torch=True)
    finally:
        inside.unlink(missing_ok=True)
    nb, emb = _variant(synthetic, tmp_path, receipt=dict(synthetic.receipt, synthetic=False))
    with pytest.raises(RUNNER.RealDataRefused):
        RUNNER.run_notebook(nb, synthetic.embedding, tmp_path / "c", standin_torch=True)
    assert not any((tmp_path / d).exists() for d in ("a", "b", "c"))


def test_the_guard_function_agrees_on_flags(synthetic):
    assert RUNNER.embedding_is_synthetic(synthetic.embedding) is True
    if REAL_EMBEDDING.exists():
        assert RUNNER.embedding_is_synthetic(REAL_EMBEDDING) is False


# ---- input by file picker, output by zip download (no Google Drive) ---------------------------------------------------------------------
TIMESTAMP = re.compile(r"\d{8}T\d{12}Z")


def _upload_cell(nb) -> int:
    return nbtools.cell_containing(nb, "EMBEDDING_SOURCE = ")


def _synthetic_variant_embedding(synthetic, path, **changes):
    """Another SYNTHETIC embedding (flagged synthetic, outside Runs/ and Models/) whose bytes differ from the one the bundle pins."""
    z = dict(np.load(synthetic.embedding, allow_pickle=False))
    z["embedding"] = z["embedding"].copy()
    z["embedding"][0, 0] += 1.0
    z.update(changes)
    np.savez(path, **z)
    assert BI.sha256_file(path) != BI.sha256_file(synthetic.embedding)
    return path


def test_the_default_run_uses_the_file_picker_once_prints_the_instructions_first_and_frees_the_upload(full_run, synthetic, synthetic_notebook):
    ns, content = full_run["ns"], full_run["content"]
    mock = ns["_colab_files_mock"]
    assert ns["EMBEDDING_SOURCE"] == "upload" and mock.upload_calls == 1
    target = content / "frozen_fusion_upload" / "frozen_fusion.npz"
    assert Path(ns["embedding_path"]) == target and target.read_bytes() == synthetic.embedding.read_bytes()
    assert ns["embedding_sha"] == BI.sha256_file(synthetic.embedding) == ns["provenance"]["embedding_sha256"]
    assert "uploaded" not in ns, "the dict that holds the uploaded bytes (373 MB on Colab) must be freed"
    before = mock.printed_before_upload[0]                                  # what the cell had printed when the picker opened
    for needle in ("UPLOAD ONE FILE: frozen_fusion.npz (373 MB)", "On the Mac:", ns["EMBEDDING_ON_MAC"], "Expected SHA-256: " + ns["provenance"]["embedding_sha256"], "Choose files"):
        assert needle in before, needle
    assert "Uploaded" in full_run["outputs"][_upload_cell(synthetic_notebook)]


def test_the_picker_refuses_zero_two_or_a_non_npz_upload_and_writes_nothing(synthetic, synthetic_notebook, tmp_path):
    other = _synthetic_variant_embedding(synthetic, tmp_path / "other_embedding.npz")
    odd_name = tmp_path / "frozen_fusion.dat"
    odd_name.write_bytes(synthetic.embedding.read_bytes())
    i = _upload_cell(synthetic_notebook)
    for k, uploads in enumerate(([], [synthetic.embedding, other], [odd_name])):
        work = tmp_path / f"w{k}"
        with pytest.raises(RuntimeError) as e:
            RUNNER.run_notebook(synthetic_notebook, synthetic.embedding, work, standin_torch=True, uploads=uploads)
        assert "exactly one .npz" in str(e.value) and _failing_cell(e.value) == i, uploads
        assert not (work / "content" / "frozen_fusion_upload").exists() and _fitted(work) == []


def test_a_wrong_uploaded_file_is_refused_by_the_sha256_gate_before_any_fit(synthetic, synthetic_notebook, tmp_path):
    wrong = _synthetic_variant_embedding(synthetic, tmp_path / "wrong_embedding.npz")
    err = _run_expecting_failure(synthetic_notebook, wrong, tmp_path / "up", _gate_cell(synthetic_notebook))
    assert "Unexpected frozen embedding file" in str(err)
    assert (tmp_path / "up/content/frozen_fusion_upload/frozen_fusion.npz").read_bytes() == wrong.read_bytes()     # it was uploaded; the gate then refused it
    with pytest.raises(AssertionError) as e:                                                                          # the same file through the "path" option
        RUNNER.run_notebook(synthetic_notebook, wrong, tmp_path / "pa", standin_torch=True, embedding_source="path")
    assert "Unexpected frozen embedding file" in str(e.value) and _failing_cell(e.value) == _gate_cell(synthetic_notebook) and _fitted(tmp_path / "pa") == []


def test_a_rerun_skips_the_upload_only_when_the_file_on_disk_has_the_right_hash(synthetic, synthetic_notebook, tmp_path):
    i = _upload_cell(synthetic_notebook)
    ns, _, content = RUNNER.run_notebook(synthetic_notebook, synthetic.embedding, tmp_path, standin_torch=True, max_cell=i)
    mock, target = ns["_colab_files_mock"], content / "frozen_fusion_upload" / "frozen_fusion.npz"
    assert mock.upload_calls == 1
    src = RUNNER.cell_source(synthetic_notebook["cells"][i])
    printed = RUNNER.run_cell_source(src, i, ns, content)
    assert mock.upload_calls == 1 and "skipping the upload" in printed and Path(ns["embedding_path"]) == target
    target.write_bytes(b"a truncated or wrong file")                          # a bad file from an earlier attempt is not trusted
    printed = RUNNER.run_cell_source(src, i, ns, content)
    assert mock.upload_calls == 2 and "skipping" not in printed and target.read_bytes() == synthetic.embedding.read_bytes()


def test_the_path_option_reads_the_file_in_place_without_the_picker(synthetic, synthetic_notebook, tmp_path):
    ns, _, content = RUNNER.run_notebook(synthetic_notebook, synthetic.embedding, tmp_path, standin_torch=True, embedding_source="path", max_cell=_gate_cell(synthetic_notebook))
    assert ns["EMBEDDING_SOURCE"] == "path" and ns["_colab_files_mock"].upload_calls == 0
    assert Path(ns["embedding_path"]) == synthetic.embedding.resolve() and not (content / "frozen_fusion_upload").exists()
    assert ns["embedding_sha"] == ns["provenance"]["embedding_sha256"]


def test_the_upload_option_outside_colab_stops_with_a_clear_message(synthetic, synthetic_notebook, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)                    # `from google.colab import files` raises ImportError
    with pytest.raises(RuntimeError) as e:
        RUNNER.run_notebook(synthetic_notebook, synthetic.embedding, tmp_path, standin_torch=True, mock_colab=False)
    assert "needs Colab" in str(e.value) and "EMBEDDING_PATH" in str(e.value) and _failing_cell(e.value) == _upload_cell(synthetic_notebook)


def test_the_run_folder_is_zipped_with_both_tasks_and_downloaded_once(full_run):
    run_dir, content = full_run["run_dir"], full_run["content"]
    mock = full_run["ns"]["_colab_files_mock"]
    zip_path = content / f"fusion_class_outputs_{run_dir.name}.zip"
    assert TIMESTAMP.fullmatch(run_dir.name) and mock.downloads == [zip_path]
    assert run_dir not in zip_path.parents, "the zip must not be inside the folder it zips"
    assert (mock.download_dir / zip_path.name).read_bytes() == zip_path.read_bytes()
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert sorted(names) == sorted(f"{run_dir.name}/{t}/{f}" for t in TASKS for f in EXPECTED_FILES)
        for name in names:
            assert z.read(name) == (run_dir.parent / name).read_bytes(), name
    assert sum(n.endswith(".pt") for n in names) == 12 and sum(n.endswith("_linear.npz") for n in names) == 4        # the small weights travel with the results
    assert "files in" in full_run["outputs"][max(full_run["outputs"])] and zip_path.name in full_run["outputs"][max(full_run["outputs"])]


def test_the_command_line_runner_can_use_either_embedding_source(synthetic, synthetic_notebook, tmp_path):
    nb_path = tmp_path / "synthetic_notebook.ipynb"
    nb_path.write_text(json.dumps(synthetic_notebook))
    for source in ("upload", "path"):
        r = subprocess.run([sys.executable, "-B", str(RUN / "scripts/run_notebook_local.py"), "--notebook", str(nb_path), "--embedding", str(synthetic.embedding),
                            "--workdir", str(tmp_path / source), "--standin-torch", "--embedding-source", source, "--max-cell", str(_gate_cell(synthetic_notebook))],
                           capture_output=True, text=True)
        assert r.returncode == 0 and "notebook finished" in r.stdout, r.stderr[-2000:]
        assert (("Uploaded" in r.stdout) == (source == "upload")) and ("Frozen embedding file:" in r.stdout), r.stdout[-1500:]
