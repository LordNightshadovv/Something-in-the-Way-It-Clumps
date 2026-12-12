"""Synthetic end-to-end tests of heldout(), report() and image_replay_gate() without torch or ConvNeXt.

Everything here is made-up data: no held-out embedding, prediction or metric is computed. Column names are the real ones
(checked against fusion_test_inputs.zip when it is present)."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from conftest import PACKAGE

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
TASKS = ("presence", "binary_class", "mean_class")
INDEX_COLUMNS = (
    "clump_id,partition,array_row,pmw_glon_deg,pmw_glat_deg,cluster_id,tile,tile_bands_agree,n_ellipse,"
    "log_n_ellipse,n_filled_px,filled_fraction"
).split(",")
LABEL_COLUMNS = (
    "clump_id,presence,eligible_presence,binary_class,eligible_binary_class,mean_class,eligible_mean_class"
).split(",")
FEATURE_COLUMNS = (
    "clump_id,y,component,mass,temp,l_bol,t_bol,lratio,surf_dens,l_bol_over_mass,f70_1kpc,f160_1kpc,f250_1kpc,"
    "f350_1kpc,f500_1kpc,color_70_250,color_250_350"
).split(",")
REFERENCE_COLUMNS = {
    "presence": "clump_id,y,component,pred,probability_class_1,predicted".split(","),
    "binary_class": "clump_id,y,component,pred,probability_class_1,predicted".split(","),
    "mean_class": "clump_id,y,component,pred,predicted,raw_prediction".split(","),
}
N = 40  # clumps in the synthetic B index
INELIGIBLE = {"presence": {3, 7}, "binary_class": {1, 20}, "mean_class": {1, 20, 30}}
NO_CATALOGUE = {"presence": {5, 11}, "binary_class": {2, 12}, "mean_class": {2, 12, 33}}
PROBED = np.array([2, 7, 9])  # image rows that the replay-gate tests perturb or swap


def make_world(W, seed=0):
    """Write a synthetic W folder and return what the cohort joins should produce."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(100, 100 + N)) * 3  # unsorted, so ids differ from export positions
    block = np.arange(N) % 5  # five 0.5 degree sky blocks
    ix = pd.DataFrame(
        {
            "clump_id": ids,
            "partition": "test",
            "array_row": rng.permutation(N) + 1000,  # deliberately unrelated to export position
            "pmw_glon_deg": 30.0 + 0.5 * (block % 3) + rng.uniform(0.05, 0.45, N),
            "pmw_glat_deg": -1.0 + 0.5 * (block // 3) + rng.uniform(0.05, 0.45, N),
            "cluster_id": 0,
            "tile": "t",
            "tile_bands_agree": True,
            "n_ellipse": 5,
            "log_n_ellipse": 1.6,
            "n_filled_px": 5,
            "filled_fraction": 0.5,
        }
    )[INDEX_COLUMNS]
    y = {
        "presence": rng.integers(0, 2, N).astype(float),
        "binary_class": rng.integers(0, 2, N).astype(float),
        "mean_class": rng.choice([1.0, 1.25, 1.5, 1.75, 2.0], N),
    }
    labels = pd.DataFrame({"clump_id": ids})
    for t in TASKS:
        labels[t] = y[t]
        labels["eligible_" + t] = ~np.isin(np.arange(N), list(INELIGIBLE[t]))
    labels = labels[LABEL_COLUMNS]
    ix.to_csv(W / "B_index.csv", index=False)
    labels.to_csv(W / "B_labels.csv", index=False)
    expected = {}
    for t in TASKS:
        keep = np.flatnonzero(~np.isin(np.arange(N), list(NO_CATALOGUE[t])))  # includes ineligible rows on purpose
        keep = rng.permutation(keep)  # different row order from the index
        feat = pd.DataFrame({"clump_id": ids[keep], "y": y[t][keep], "component": "c"})
        for k in FEATURE_COLUMNS[3:]:
            feat[k] = rng.normal(size=len(keep))
        feat[FEATURE_COLUMNS].to_csv(W / (t + "_test_features.csv"), index=False)
        ref = pd.DataFrame({"clump_id": ids[rng.permutation(keep)], "component": "c"})
        ref["y"] = pd.Series(y[t], index=ids).loc[ref.clump_id].to_numpy()
        ref["pred"] = rng.uniform(0.05, 0.95, len(ref)) if t != "mean_class" else rng.uniform(1, 2, len(ref))
        ref["predicted"] = (ref.pred > 0.5).astype(int)
        ref["probability_class_1"] = ref.pred
        ref["raw_prediction"] = ref.pred
        ref[REFERENCE_COLUMNS[t]].to_csv(W / (t + "_test_reference.csv"), index=False)
        elig = ~np.isin(np.arange(N), list(INELIGIBLE[t]))
        expected[t] = set(ids[elig & ~np.isin(np.arange(N), list(NO_CATALOGUE[t]))])
    return {"ids": ids, "ix": ix, "labels": labels, "expected": expected, "block": block}


@pytest.fixture
def world(inf):
    w = make_world(inf["W"])
    inf["EXPECTED_TEST_N"].update({t: len(w["expected"][t]) for t in TASKS})
    return inf, w


def rewrite(path, fn):
    d = pd.read_csv(path)
    fn(d)
    d.to_csv(path, index=False)


# ---------------------------------------------------------------- heldout()
def test_notebook_cohort_sizes_are_unchanged(inf):
    assert inf["EXPECTED_TEST_N"] == {"presence": 2473, "binary_class": 648, "mean_class": 648}


@pytest.mark.parametrize("task", TASKS)
def test_cohort_joins_and_export_positions(world, task):
    inf, w = world
    r = inf["heldout"](task)
    assert set(r.clump_id) == w["expected"][task] and r.clump_id.is_unique
    # ineligible clumps and clumps without catalogue features are absent
    assert not set(r.clump_id) & set(w["ids"][list(INELIGIBLE[task])])
    assert not set(r.clump_id) & set(w["ids"][list(NO_CATALOGUE[task])])
    # export_position is the row position in B_index.csv, not array_row and not the clump id
    position = {c: i for i, c in enumerate(w["ids"])}
    assert [position[c] for c in r.clump_id] == r.export_position.tolist()
    emb = np.zeros((N, 3))
    emb[:, 0] = w["ids"]  # a marker that travels with each image row
    assert np.array_equal(emb[r.export_position.to_numpy(dtype=int), 0], r.clump_id.to_numpy())
    assert not np.array_equal(r.export_position, r.array_row)
    ref = pd.read_csv(inf["W"] / (task + "_test_reference.csv")).set_index("clump_id")
    assert np.array_equal(r.catalogue_lgbm.to_numpy(), ref.loc[r.clump_id, "pred"].to_numpy())
    assert np.array_equal(r.y.to_numpy(), pd.read_csv(inf["W"] / "B_labels.csv").set_index("clump_id").loc[r.clump_id, task].to_numpy())


def test_wrong_cohort_size_refused(world):
    inf, _ = world
    inf["EXPECTED_TEST_N"]["presence"] += 1
    with pytest.raises(RuntimeError, match="Unexpected shared cohort"):
        inf["heldout"]("presence")


def test_catalogue_label_disagreement_refused(world):
    inf, w = world
    victim = sorted(w["expected"]["presence"])[0]
    rewrite(inf["W"] / "presence_test_features.csv", lambda d: d.__setitem__("y", np.where(d.clump_id == victim, 1 - d.y, d.y)))
    with pytest.raises(RuntimeError, match="Catalogue labels disagree"):
        inf["heldout"]("presence")


def test_reference_label_disagreement_refused(world):
    inf, w = world
    victim = sorted(w["expected"]["binary_class"])[0]
    rewrite(inf["W"] / "binary_class_test_reference.csv", lambda d: d.__setitem__("y", np.where(d.clump_id == victim, 1 - d.y, d.y)))
    with pytest.raises(RuntimeError, match="Catalogue labels disagree"):
        inf["heldout"]("binary_class")


def test_image_label_disagreement_refused(world):
    inf, w = world
    victim = sorted(w["expected"]["mean_class"])[0]
    rewrite(inf["W"] / "B_labels.csv", lambda d: d.__setitem__("mean_class", np.where(d.clump_id == victim, d.mean_class + 0.5, d.mean_class)))
    with pytest.raises(RuntimeError, match="Image labels disagree"):
        inf["heldout"]("mean_class")


def test_reference_must_cover_cohort(world):
    inf, w = world
    victim = sorted(w["expected"]["presence"])[0]
    rewrite(inf["W"] / "presence_test_reference.csv", lambda d: d.drop(d.index[d.clump_id == victim], inplace=True))
    with pytest.raises(RuntimeError, match="do not cover"):
        inf["heldout"]("presence")


def test_non_test_partition_and_duplicates_refused(world):
    inf, _ = world
    rewrite(inf["W"] / "B_index.csv", lambda d: d.__setitem__("partition", ["validation"] + ["test"] * (N - 1)))
    with pytest.raises(RuntimeError, match="Unexpected image partition"):
        inf["heldout"]("presence")
    rewrite(inf["W"] / "B_index.csv", lambda d: d.__setitem__("partition", "test"))
    rewrite(inf["W"] / "B_labels.csv", lambda d: d.__setitem__("clump_id", d.clump_id.where(d.index != 1, d.clump_id[0])))
    with pytest.raises(RuntimeError, match="Duplicate ids"):
        inf["heldout"]("presence")


# ---------------------------------------------------------------- report()
def model_predictions(task, n, seed=1):
    rng = np.random.default_rng(seed)
    names = ["image_linear", "image_catalogue_linear"] + [
        f"{m}_s{s}" for m in ("image_mlp", "image_catalogue_mlp") for s in (42, 17, 103)
    ]
    if task == "mean_class":
        return {k: rng.uniform(0.6, 2.4, n) for k in names}  # raw values; report scores clipped ones
    return {k: rng.uniform(0.02, 0.98, n) for k in names}


def ll(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.mean(np.where(y == 1, -np.log(p), -np.log1p(-p)))


def rmse(y, p):
    return np.sqrt(np.mean((y - np.clip(p, 1, 2)) ** 2))


@pytest.mark.parametrize("task", ["presence", "mean_class"])
def test_report_writes_only_to_out_dir(world, tmp_path, monkeypatch, task):
    inf, _ = world
    r = inf["heldout"](task)
    cwd, out, other = tmp_path / "cwd", tmp_path / "out", tmp_path / "other"
    for d in (cwd, out, other):
        d.mkdir()
    monkeypatch.chdir(cwd)
    assert "O" not in inf and "ROOT" not in inf  # report() has no output-folder global to fall back on
    inf["report"](task, r, model_predictions(task, len(r)), "test", out)
    assert {f.name for f in out.iterdir()} == {
        f"{task}_{s}"
        for s in ("predictions.csv", "scores.csv", "paired_skyblock.csv", "paired_skyblock.png", "seed_summary.csv")
    }
    assert not any(cwd.iterdir()) and not any(other.iterdir())
    assert not [f for f in tmp_path.iterdir() if f.is_file()]
    # a second call into another folder leaves the first untouched
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    second = tmp_path / "second"
    second.mkdir()
    inf["report"](task, r, model_predictions(task, len(r), seed=9), "validation", second)
    assert before == {f.name: f.read_bytes() for f in out.iterdir()}
    assert len(list(second.iterdir())) == 5


def test_report_sky_blocks_and_row_alignment(world, tmp_path):
    inf, w = world
    r = inf["heldout"]("presence")
    inf["report"]("presence", r, model_predictions("presence", len(r)), "test", tmp_path)
    pred = pd.read_csv(tmp_path / "presence_predictions.csv")
    assert pred.clump_id.tolist() == r.clump_id.tolist() and np.array_equal(pred.y, r.y)
    block_of = dict(zip(w["ids"], w["block"]))
    truth = r.clump_id.map(block_of).to_numpy()
    # same sky block label if and only if same synthetic 0.5 degree cell
    same_report = pred.sky_block.to_numpy()[:, None] == pred.sky_block.to_numpy()[None, :]
    same_truth = truth[:, None] == truth[None, :]
    assert np.array_equal(same_report, same_truth) and pred.sky_block.nunique() == 5
    assert np.array_equal(pred.catalogue_lgbm, r.catalogue_lgbm)


def test_bootstrap_pairs_share_whole_block_draws(world, tmp_path):
    inf, _ = world
    r = inf["heldout"]("presence")
    p = model_predictions("presence", len(r))
    p["image_linear"] = r.catalogue_lgbm.to_numpy().copy()  # identical predictions => identical paired intervals iff the draws are shared
    for s in (42, 17, 103):  # three identical seeds => the mean-of-seeds row equals the single-seed row
        p[f"image_mlp_s{s}"] = p["image_mlp_s42"].copy()
        p[f"image_catalogue_mlp_s{s}"] = p["image_catalogue_mlp_s42"].copy()
    inf["report"]("presence", r, p, "test", tmp_path)
    iv = pd.read_csv(tmp_path / "presence_paired_skyblock.csv").set_index(["first", "second"])
    a = iv.loc[("image_catalogue_linear", "image_linear")]
    b = iv.loc[("image_catalogue_linear", "catalogue_lgbm")]
    assert a.to_dict() == b.to_dict()
    one = iv.loc[("image_catalogue_mlp_s42", "image_mlp_s42")]
    mean = iv.loc[("fusion_mlp_mean_of_3_scores", "image_mlp_mean_of_3_scores")]
    assert mean.to_dict() == pytest.approx(one.to_dict(), abs=1e-12)
    # independent re-implementation of the documented procedure: whole sky blocks, 2,000 multinomial draws, seed 42
    pred = pd.read_csv(tmp_path / "presence_predictions.csv")
    y, block = pred.y.to_numpy(), pred.sky_block.to_numpy()
    groups = np.unique(block)
    counts = np.random.default_rng(42).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    diff = np.array(
        [
            ll(y[i], p["image_catalogue_linear"][i]) - ll(y[i], p["image_linear"][i])
            for i in (np.repeat(np.arange(len(y)), c[block]) for c in counts)
        ]
    )
    assert a.lower_95 == pytest.approx(np.quantile(diff, 0.025), abs=1e-12)
    assert a.upper_95 == pytest.approx(np.quantile(diff, 0.975), abs=1e-12)
    assert a.difference == pytest.approx(ll(y, p["image_catalogue_linear"]) - ll(y, p["image_linear"]), abs=1e-12)


def test_mean_class_report_uses_clipped_rmse(world, tmp_path):
    inf, _ = world
    r = inf["heldout"]("mean_class")
    p = model_predictions("mean_class", len(r))
    raw = {k: v.copy() for k, v in p.items()}
    inf["report"]("mean_class", r, p, "test", tmp_path)
    score = pd.read_csv(tmp_path / "mean_class_scores.csv").set_index("model")
    for k, v in raw.items():
        assert score.loc[k, "primary"] == pytest.approx(rmse(r.y.to_numpy(), v), abs=1e-12)
    pred = pd.read_csv(tmp_path / "mean_class_predictions.csv")
    assert np.allclose(pred.image_linear, raw["image_linear"])  # rows keep the unclipped values
    assert pred.image_linear.max() > 2 or pred.image_linear.min() < 1


# ---------------------------------------------------------------- image_replay_gate()
def make_replay(inf, rng, n_ref=30):
    """Synthetic stand-in for the 1 Dec frozen-head reference: made-up heads, embeddings and predictions."""
    W = inf["W"]
    ids = pd.read_csv(W / "B_index.csv").clump_id.to_numpy()
    labels = pd.read_csv(W / "B_labels.csv").set_index("clump_id")
    emb = rng.normal(size=(len(ids), 7680)).astype("float32")
    d = W / "image_replay"
    d.mkdir()
    meta = {}
    for t in TASKS:
        mean, scale = rng.normal(size=7680) * 0.1, rng.uniform(0.5, 1.5, 7680)
        coef = rng.normal(size=(5, 7680)) * (0.02 if t == "mean_class" else 0.01)
        icpt = np.array([0.0, 0.1, 0.2, 1.5, 0.4])
        np.savez(
            d / (t + "_head.npz"),
            coef=coef,
            intercept=icpt,
            grid_index=np.arange(5),
            feature_mean=mean,
            feature_scale=scale,
            area=np.asarray("none"),
            has_area=np.asarray(False),
            kind=np.asarray("reg" if t == "mean_class" else "clf"),
        )
        others = rng.choice(np.setdiff1d(np.arange(len(ids)), PROBED), n_ref - len(PROBED), replace=False)
        sel = np.sort(np.concatenate([others, PROBED]))  # the rows the tests tamper with are always scored
        s = ((emb[sel].astype("float64") - mean) / scale) @ coef[3] + icpt[3]
        raw = s if t == "mean_class" else expit(s)
        ref = pd.DataFrame(
            {
                "clump_id": ids[sel],
                "y": labels.loc[ids[sel], t].to_numpy(),
                "pred": np.clip(raw, 1, 2) if t == "mean_class" else raw,
                "pred_raw": raw,
            }
        )
        ref.to_csv(d / (t + "_predictions.csv"), index=False, float_format="%.17g")
        meta[t] = {"head": t + "_head.npz", "predictions": t + "_predictions.csv", "grid_index": 3, "n": n_ref}
    (d / "meta.json").write_text(json.dumps(meta))
    return ids, emb, meta


@pytest.fixture
def replay(world):
    inf, w = world
    ids, emb, meta = make_replay(inf, np.random.default_rng(5))
    return inf, ids, emb, meta


def test_replay_gate_passes_and_reports_difference(replay, capsys):
    inf, ids, emb, _ = replay
    worst = inf["image_replay_gate"](emb, ids)
    assert set(worst) == set(TASKS) and max(worst.values()) < 1e-10
    assert "max abs difference" in capsys.readouterr().out
    # hardware-level noise (far below the tolerance) must not trip it
    noisy = emb + np.random.default_rng(1).normal(scale=1e-6, size=emb.shape).astype("float32")
    assert max(inf["image_replay_gate"](noisy, ids).values()) < inf["IMAGE_REPLAY_ATOL"]


def test_replay_gate_covers_regression_clipping(replay):
    inf, ids, emb, _ = replay
    ref = pd.read_csv(inf["W"] / "image_replay/mean_class_predictions.csv")
    assert (ref.pred_raw < 1).any() or (ref.pred_raw > 2).any()  # the synthetic data really exercises the clip
    assert not np.allclose(ref.pred, ref.pred_raw)


def test_replay_gate_refuses_perturbed_embedding(replay):
    inf, ids, emb, _ = replay
    bad = emb.copy()
    bad[7] += np.random.default_rng(2).normal(scale=0.5, size=7680).astype("float32")
    with pytest.raises(RuntimeError, match="differs from the 1 December"):
        inf["image_replay_gate"](bad, ids)


@pytest.mark.parametrize("shift", [1e-2, 0.2])
def test_replay_gate_tolerance_is_tight(replay, shift):
    inf, ids, emb, _ = replay
    noisy = emb + np.random.default_rng(3).normal(scale=shift, size=emb.shape).astype("float32")
    with pytest.raises(RuntimeError, match="differs from the 1 December"):
        inf["image_replay_gate"](noisy, ids)


def test_replay_gate_refuses_row_order_problems(replay):
    inf, ids, emb, _ = replay
    swapped = emb.copy()
    swapped[[2, 9]] = swapped[[9, 2]]  # two image rows exchanged
    with pytest.raises(RuntimeError, match="differs from the 1 December"):
        inf["image_replay_gate"](swapped, ids)
    with pytest.raises(RuntimeError, match="differs from the 1 December"):
        inf["image_replay_gate"](emb[::-1], ids)  # whole array in another order than the index
    with pytest.raises(RuntimeError):
        inf["image_replay_gate"](emb[:-1], ids)  # missing row


def test_replay_gate_refuses_bad_inputs(replay):
    inf, ids, emb, _ = replay
    nan = emb.copy()
    nan[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="Bad test embedding"):
        inf["image_replay_gate"](nan, ids)
    dup = ids.copy()
    dup[1] = dup[0]
    with pytest.raises(RuntimeError, match="Duplicate"):
        inf["image_replay_gate"](emb, dup)
    with pytest.raises(RuntimeError, match="missing from the test images"):
        inf["image_replay_gate"](emb, ids + 100000)
    rewrite(inf["W"] / "B_labels.csv", lambda d: d.__setitem__("presence", 1 - d.presence))
    with pytest.raises(RuntimeError, match="labels differ"):
        inf["image_replay_gate"](emb, ids)


def test_replay_gate_refuses_wrong_reference_files(replay):
    inf, ids, emb, meta = replay
    meta["presence"]["n"] += 1
    (inf["W"] / "image_replay/meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="bad 1 December reference"):
        inf["image_replay_gate"](emb, ids)
    meta["presence"]["n"] -= 1
    meta["presence"]["grid_index"] = 99
    (inf["W"] / "image_replay/meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="selected penalty"):
        inf["image_replay_gate"](emb, ids)


def test_replay_gate_runs_before_scoring_in_notebook():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(PACKAGE / "Fusion_heldout_inference.ipynb", as_version=4)
    cell = next(c.source for c in nb.cells if c.cell_type == "code" and "if RUN_TEST:" in c.source)
    gate = cell.index("image_replay_gate(")
    assert cell.index("extract(images") < gate < cell.index("heldout(") < cell.index("predict(")
    assert gate < cell.index("report(")


# ---------------------------------------------------------------- real files
def test_synthetic_columns_match_the_real_archive():
    archive = PACKAGE / "fusion_test_inputs.zip"
    if not archive.exists():
        pytest.skip("companion archive not built")
    with zipfile.ZipFile(archive) as z:
        header = lambda n: z.open(n).readline().decode().strip().split(",")
        assert header("B_index.csv") == INDEX_COLUMNS and header("B_labels.csv") == LABEL_COLUMNS
        for t in TASKS:
            assert header(t + "_test_features.csv") == FEATURE_COLUMNS
            assert header(t + "_test_reference.csv") == REFERENCE_COLUMNS[t]
            assert header(f"image_replay/{t}_predictions.csv") == ["clump_id", "y", "pred", "pred_raw"]


def test_real_replay_files_are_consistent():
    """Structure only: head shapes, grid index, row counts and clump ids; no embeddings, predictions or labels are read or used."""
    archive = PACKAGE / "fusion_test_inputs.zip"
    if not archive.exists():
        pytest.skip("companion archive not built")
    import io

    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read("image_replay/meta.json"))
        index_ids = set(pd.read_csv(io.BytesIO(z.read("B_index.csv")), usecols=["clump_id"]).clump_id)
        assert set(meta) == set(TASKS)
        for t, m in meta.items():
            head = np.load(io.BytesIO(z.read("image_replay/" + m["head"])), allow_pickle=False)
            assert head["feature_mean"].shape == head["feature_scale"].shape == (7680,)
            assert head["coef"].shape[1] == 7680 and str(head["area"]) == "none" and not bool(head["has_area"])
            assert (head["grid_index"] == m["grid_index"]).sum() == 1
            ids = pd.read_csv(io.BytesIO(z.read("image_replay/" + m["predictions"])), usecols=["clump_id"]).clump_id
            assert len(ids) == m["n"] and ids.is_unique and set(ids) <= index_ids
