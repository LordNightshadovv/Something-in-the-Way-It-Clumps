"""REAL-DATA REFERENCE REPRODUCTION.  Applies the already-saved heads and the already-saved predictions to the real frozen embedding.  NO MODEL IS FITTED here
(no linear, ridge, MLP, or any other fit); the notebook itself is not executed.  Numbers measured are written to `outputs/real_reference_reproduction.json`."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss

import build_inputs as BI
import build_notebook as BN
from conftest import RUN, ROOT, HAVE_REAL

pytestmark = pytest.mark.skipif(not (HAVE_REAL and (RUN / BI.BUNDLE_NAME).exists()), reason="real inputs or bundle not present")
E_REAL = BN.REAL_EXPECTED


def rmse(y, p):
    return float(np.sqrt(np.mean((np.clip(p, 1, 2) - y) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.clip(p, 1, 2) - y)))


@pytest.fixture(scope="module")
def real():
    with zipfile.ZipFile(RUN / BI.BUNDLE_NAME) as z:
        rows = pd.read_csv(z.open("class_rows.csv"), float_precision="round_trip")
        heads = {t: dict(np.load(io.BytesIO(z.read(f"head_{t}.npz")), allow_pickle=False)) for t in BI.TASKS}
        receipt = json.loads(z.read("receipt.json"))
    emb = np.load(BI.SOURCES["embedding"], allow_pickle=False)
    ids, part = emb["clump_id"], emb["partition"]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    rows = rows.assign(position=pos.reindex(rows.clump_id).to_numpy()).sort_values("position").reset_index(drop=True)
    E = emb["embedding"][rows.position.to_numpy()]
    return dict(rows=rows, heads=heads, receipt=receipt, E=E, ids=ids, part=part, n_embedding=len(ids), dim=emb["embedding"].shape[1],
                tr=np.flatnonzero(rows.partition == "train"), va=np.flatnonzero(rows.partition == "validation"))


MEASURED = {}


def test_cohort_ids_and_partitions_match_the_embedding(real):
    r = real["rows"]
    assert real["n_embedding"] == E_REAL["embedding_rows"] and real["dim"] == E_REAL["embedding_dim"]
    assert not r.position.isna().any() and r.clump_id.is_unique
    assert (real["part"][r.position.to_numpy()] == r.partition.to_numpy()).all()
    assert len(real["tr"]) == 2199 and len(real["va"]) == 436
    assert BI.DROPPED_BINARY_VALIDATION_ID not in set(real["ids"]) and BI.DROPPED_BINARY_VALIDATION_ID not in set(r.clump_id)
    MEASURED["cohort"] = {"n_train": 2199, "n_validation": 436, "clump_9049_in_embedding": False}


def test_head_standardisation_equals_the_class_cohort_training_statistics(real):
    E, tr = real["E"], real["tr"]
    mu = E[tr].mean(axis=0, dtype="float64")
    sd = E[tr].std(axis=0, dtype="float64")
    sd = np.where(sd > 0, sd, 1.0)
    for t in BI.TASKS:
        h = real["heads"][t]
        np.testing.assert_allclose(h["mean"], mu, atol=1e-6, rtol=0)
        np.testing.assert_allclose(h["scale"], sd, rtol=1e-5, atol=0)
    h = real["heads"]["binary_class"]
    MEASURED["standardisation"] = {"max_abs_mean_diff": float(np.max(np.abs(h["mean"] - mu))), "max_rel_scale_diff": float(np.max(np.abs(h["scale"] - sd) / sd))}


def test_frozen_binary_class_head_reproduces_its_saved_validation_log_loss(real):
    r, E, va = real["rows"], real["E"], real["va"]
    h = real["heads"]["binary_class"]
    p = expit(((E[va].astype("float64") - h["mean"]) / h["scale"]) @ h["coef"] + float(h["bias"]))
    y = r.y_binary_class.to_numpy()[va]
    saved = r.image_reference_binary_class.to_numpy()[va]
    ll = log_loss(y, p)
    assert abs(ll - E_REAL["binary_class"]["image_log_loss"]) < 1e-5
    assert np.max(np.abs(p - saved)) < 1e-5
    assert abs(float(h["lam"]) - E_REAL["binary_class"]["lambda"]) < 1e-7 * E_REAL["binary_class"]["lambda"] and int(h["grid_index"]) == 15
    MEASURED["binary_class_image_head"] = {"log_loss_from_embedding": ll, "stated": E_REAL["binary_class"]["image_log_loss"], "abs_diff": abs(ll - E_REAL["binary_class"]["image_log_loss"]),
                                           "max_abs_probability_diff_vs_saved_rows": float(np.max(np.abs(p - saved))), "lambda": float(h["lam"]), "grid_index": 15}


def test_frozen_mean_class_head_reproduces_its_saved_validation_rmse(real):
    r, E, va = real["rows"], real["E"], real["va"]
    h = real["heads"]["mean_class"]
    raw = ((E[va].astype("float64") - h["mean"]) / h["scale"]) @ h["coef"] + float(h["bias"])
    y = r.y_mean_class.to_numpy()[va]
    saved = r.image_reference_mean_class.to_numpy()[va]
    assert abs(rmse(y, raw) - E_REAL["mean_class"]["image_rmse"]) < 1e-5 and np.max(np.abs(raw - saved)) < 1e-5
    assert abs(float(h["lam"]) - E_REAL["mean_class"]["lambda"]) < 1e-7 * E_REAL["mean_class"]["lambda"] and int(h["grid_index"]) == 17
    MEASURED["mean_class_image_head"] = {"rmse_clipped_from_embedding": rmse(y, raw), "stated": E_REAL["mean_class"]["image_rmse"], "abs_diff": abs(rmse(y, raw) - E_REAL["mean_class"]["image_rmse"]),
                                         "mae_clipped": mae(y, raw), "n_clipped": int(np.count_nonzero(raw != np.clip(raw, 1, 2))),
                                         "max_abs_prediction_diff_vs_saved_rows": float(np.max(np.abs(raw - saved))), "lambda": float(h["lam"]), "grid_index": 17}


@pytest.mark.parametrize("task,idx", [("binary_class", 15), ("mean_class", 17)])
def test_saved_model_files_and_saved_fit_predictions_agree_with_the_bundle_route(real, task, idx):
    """Independent of the bundle: the saved head npz of Models/, and the saved raw validation predictions of Runs/2026-11-29.../fits."""
    key = "binary" if task == "binary_class" else "mean"
    z = np.load(BI.SOURCES[f"head_{key}_npz"], allow_pickle=False)
    i = int(np.flatnonzero(z["grid_index"] == idx)[0])
    cohort = pd.read_csv(ROOT / "Runs/2026-11-29_round3_shared_train_followup_v1/outputs/cohort/cohort_rows.csv")
    c = cohort[(cohort["sample"] == "B") & (cohort.task == task) & (cohort.partition == "validation")]
    pos = pd.Series(np.arange(len(real["ids"])), index=real["ids"])[c.clump_id].to_numpy()
    emb = np.load(BI.SOURCES["embedding"], allow_pickle=False)["embedding"]
    out = ((emb[pos].astype("float64") - z["feature_mean"]) / z["feature_scale"]) @ z["coef"][i] + z["intercept"][i]
    pred = expit(out) if task == "binary_class" else out
    fits = np.load(ROOT / f"Runs/2026-11-29_round3_shared_train_followup_v1/outputs/fits/{BI.HEAD_KEY}{task}.npz", allow_pickle=False)
    diff = float(np.max(np.abs(pred - fits["val_pred_raw"][idx])))
    assert diff < 1e-5
    ref = real["rows"].set_index("clump_id")[f"image_reference_{task}"].reindex(c.clump_id).to_numpy()
    assert np.max(np.abs(pred - ref)) < 1e-5
    MEASURED[f"saved_files_{task}"] = {"max_abs_diff_vs_saved_fit_predictions": diff}


def test_catalogue_references_reproduce_their_values_from_the_bundle_and_from_the_source_files(real):
    r, va = real["rows"], real["va"]
    yb, ym = r.y_binary_class.to_numpy()[va], r.y_mean_class.to_numpy()[va]
    cb, cm = r.catalogue_reference_binary_class.to_numpy()[va], r.catalogue_reference_mean_class.to_numpy()[va]
    assert abs(log_loss(yb, cb) - E_REAL["binary_class"]["catalogue_log_loss"]) < 1e-6
    assert abs(rmse(ym, cm) - E_REAL["mean_class"]["catalogue_rmse"]) < 1e-6 and abs(mae(ym, cm) - E_REAL["mean_class"]["catalogue_mae"]) < 1e-6
    # straight from the saved prediction files
    b = pd.read_csv(BI.SOURCES["binary_lgbm_s42"], float_precision="round_trip")
    m = pd.read_csv(BI.SOURCES["mean_lgbm_round2"], float_precision="round_trip")
    assert abs(log_loss(b.y, b.probability_class_1) - E_REAL["binary_class"]["catalogue_log_loss"]) < 1e-6 and len(b) == 436
    assert abs(rmse(m.y.to_numpy(), m.predicted.to_numpy()) - E_REAL["mean_class"]["catalogue_rmse"]) < 1e-6 and len(m) == 436
    train_mean = float(r.y_mean_class.to_numpy()[real["tr"]].mean())
    const = rmse(ym, np.full(len(ym), train_mean))
    assert abs(train_mean - E_REAL["mean_class"]["train_mean"]) < 1e-9 and abs(const - E_REAL["mean_class"]["constant_rmse"]) < 1e-6
    MEASURED["catalogue_references"] = {"binary_log_loss": log_loss(yb, cb), "binary_stated": E_REAL["binary_class"]["catalogue_log_loss"],
                                        "mean_rmse": rmse(ym, cm), "mean_rmse_stated": E_REAL["mean_class"]["catalogue_rmse"], "mean_mae": mae(ym, cm),
                                        "mean_mae_stated": E_REAL["mean_class"]["catalogue_mae"], "constant_rmse": const, "train_mean": train_mean,
                                        "binary_constant_log_loss": float(log_loss(yb, np.full(len(yb), r.y_binary_class.to_numpy()[real["tr"]].mean())))}


def test_bundle_receipt_agrees_with_the_notebooks_expected_values(real):
    ref = real["receipt"]["reference"]
    assert abs(ref["binary_class"]["image_log_loss"] - E_REAL["binary_class"]["image_log_loss"]) < 1e-9
    assert abs(ref["binary_class"]["catalogue_log_loss"] - E_REAL["binary_class"]["catalogue_log_loss"]) < 1e-9
    for k in ("image_rmse", "catalogue_rmse", "catalogue_mae", "constant_rmse", "train_mean"):
        assert abs(ref["mean_class"][k] - E_REAL["mean_class"][k]) < 1e-9, k


def test_zz_write_measured_numbers():
    (RUN / "outputs" / "real_reference_reproduction.json").write_text(json.dumps(MEASURED, indent=2, sort_keys=True) + "\n")
    assert {"cohort", "standardisation", "binary_class_image_head", "mean_class_image_head", "catalogue_references"} <= set(MEASURED)
