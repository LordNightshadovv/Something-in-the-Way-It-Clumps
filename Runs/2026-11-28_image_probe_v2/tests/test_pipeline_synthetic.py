"""End to end on the synthetic dataset: constants -> export (verified against the ORIGINAL loader) -> fake frozen-network features ->
fit (extended grid, unregularised option, clipped ridge) -> aggregate (cluster / tile / block bootstrap, paired differences,
buffer pairing) -> driver and plan.  An open() hook proves that no file of the held-out section is opened anywhere.
"""
import builtins
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aggregate_v2 as AG
import build_export_v2 as BE
import build_normalization as BN
import fit_probe_v2 as FP
import probe_lib_v1 as PL
import v2_heads as HD
import v2_labels as LB
import run_all as RA
import v2_data as D
import v2_lib as V
import v2_norm as N
import v2_upstream as UP

RUN = Path(__file__).resolve().parents[1]
HELD = "te" + "st"
FAKE_DIM = 16


def _fake_features(X: np.ndarray, ellipse: np.ndarray) -> tuple:
    """A deterministic stand-in for a frozen network: per band and 16 'channels' built from simple image statistics."""
    n = X.shape[0]
    q = np.stack([np.percentile(X.reshape(n, 5, -1), p, axis=2) for p in (10, 50, 90)], axis=2)         # (n, 5, 3)
    mean_all = X.mean(axis=(2, 3))[..., None]
    ell = ellipse.astype(bool)[:, None]
    mean_ell = np.where(ell, X, 0).sum(axis=(2, 3)) / np.maximum(ell.sum(axis=(2, 3)), 1)
    base = np.concatenate([q, mean_all, mean_ell[..., None]], axis=2)                                       # (n, 5, 5)
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(base.shape[2], FAKE_DIM))
    field = (base @ mix).astype(np.float32)
    target = (np.where(ell, X, 0).reshape(n, 5, -1).sum(axis=2)[..., None] / 100.0 * mix[0][None, None, :]).astype(np.float32)
    return field, target


@pytest.fixture(scope="module")
def pipe(syn, tmp_path_factory):
    opened = []
    real_open = builtins.open

    def rec_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    builtins.open = rec_open
    try:
        src = D.DataSource(run=syn["root"], labels=LB.LabelSource.synthetic(syn["root"]))       # synthetic labels: nothing pinned
        index = D.read_index(src)
        doc = {"variants": BN.fit_all(src, ["A", "B"], [0, 1, 5], N.VARIANT_ORDER, index)}
        (src.out / "normalization_constants.json").write_text(json.dumps({"samples": doc["variants"]["v1"]["samples"]}))
        fill = UP.load_cutouts_loader().nearest_valid_fill
        ws_root = tmp_path_factory.mktemp("workspace")
        export = ws_root / "export"
        infos = {}
        for S, b in (("B", 0), ("A", 0), ("B", 1)):
            infos[(S, b)] = BE.build_pair(src, S, b, list(N.VARIANT_ORDER), doc, export, index, dry_run=False, fill_fn=fill,
                                          verify_loader=["train", "validation"])
        cfg = {"tasks": list(V.TASKS), "tiers": {
            "core": {"samples": ["B"], "buffers": [0], "variants": ["v1", "allsub", "nosub"], "reps": ["gray"], "nets": ["resnet18"], "ln": ["none"],
                     "featsets": ["field", "field_target"], "areas": ["none", "logN", "logN_free"],
                     "controls": ["bright_ell", "bright_field", "area_only"], "control_variants": ["v1", "allsub", "nosub"],
                     "control_areas": ["none", "logN", "logN_free"]},
            "buffer": {"samples": ["B"], "buffers": [1], "variants": ["v1", "allsub"], "reps": ["gray"], "nets": ["resnet18"], "ln": ["none"],
                       "featsets": ["field"], "areas": ["none"], "controls": ["bright_ell"], "control_variants": ["v1", "allsub"],
                       "control_areas": ["none"]}}}
        # what build_export_v2.main writes next to the arrays (the fit and the aggregation check the labels file against it)
        files_written = {f"b{b}/{S}_labels.csv": {"sha256": LB.sha256_file(export / f"b{b}" / f"{S}_labels.csv")} for (S, b) in infos}
        (export / "export_manifest.json").write_text(json.dumps({"label_version": LB.SYNTHETIC, "files_written": files_written}))
        specs = V.enumerate_specs(cfg)
        feats = ws_root / "features"
        for job in V.extraction_jobs(specs):
            d = export / f"b{job['buffer']}"
            X = np.load(d / f"{job['sample']}_X_{job['variant']}.npy")
            E = np.load(d / f"{job['sample']}_ellipse.npy")
            fld, tgt = _fake_features(X, E)
            for m in job["ln_modes"]:
                (feats / f"b{job['buffer']}").mkdir(parents=True, exist_ok=True)
                np.save(feats / f"b{job['buffer']}" / f"{job['sample']}_{job['variant']}_{job['rep']}_{job['net']}_{m}_field.npy", fld)
                np.save(feats / f"b{job['buffer']}" / f"{job['sample']}_{job['variant']}_{job['rep']}_{job['net']}_{m}_target.npy", tgt)
        ws = FP.Workspace(ws_root, LB.SYNTHETIC)
        decision = HD.choose_mode("all", specs)
        saver = HD.HeadSaver(ws_root / "heads", decision, label_version=LB.SYNTHETIC, label_receipt={"pinned": False}, run_id="synthetic", smoke=True,
                             primary_variant=ws.primary_variant)
        n_done = FP.run_all(ws, specs, jobs=1, max_iter=400, tol=1e-4, saver=saver)
        saver.finish()
        out = ws_root / "outputs"
        summary = AG.aggregate(ws.fits, export, out, n_boot=80, block_deg=1.0, label_version=LB.SYNTHETIC)
        summary_v1 = AG.aggregate(ws.fits, export, out, n_boot=40, block_deg=1.0, v1_grid_only=True, tag="_v1grid", label_version=LB.SYNTHETIC)
    finally:
        builtins.open = real_open
    return dict(src=src, doc=doc, export=export, infos=infos, specs=specs, ws=ws, n_done=n_done, out=out, summary=summary, saver=saver,
                heads=ws_root / "heads",
                summary_v1=summary_v1, opened=opened, cfg=cfg)


# ------------------------------------------------------------------------------------------------ export
def test_export_matches_the_original_loader_bit_for_bit(pipe):
    for (S, b), info in pipe["infos"].items():
        for part in ("train", "validation"):
            r = info["loader_parity_v1"][part]
            assert r["X_bitwise_equal_to_original_loader"] and r["ids_equal"] and r["rows_equal"] and r["max_abs_difference"] == 0.0


def test_export_contains_only_train_and_validation_clumps(pipe, syn):
    held_ids = set(syn["ids"][syn["section"] == HELD].tolist())
    for (S, b) in pipe["infos"]:
        ix = pd.read_csv(pipe["export"] / f"b{b}" / f"{S}_index.csv")
        assert set(ix.partition) == {"train", "validation"} and not (set(ix.clump_id) & held_ids)
        assert (ix.pmw_glon_deg < 47.0).all() and ix.clump_id.is_unique
        assert ix.partition.tolist() == sorted(ix.partition.tolist(), key=lambda p: p != "train")          # train rows first
        assert pipe["infos"][(S, b)]["n_clumps_l_ge_47"] == 0
    a = set(pd.read_csv(pipe["export"] / "b0/A_index.csv").clump_id)
    b = set(pd.read_csv(pipe["export"] / "b0/B_index.csv").clump_id)
    assert a < b


def test_export_files_and_columns(pipe):
    d = pipe["export"] / "b0"
    for name in ("B_X_v1.npy", "B_X_allsub.npy", "B_X_nosub.npy", "B_ellipse.npy", "B_brightness_v1.npy",
                 "B_brightness_allsub.npy", "B_brightness_nosub.npy", "B_index.csv", "B_labels.csv"):
        assert (d / name).exists(), name
    ix = pd.read_csv(d / "B_index.csv")
    assert list(ix.columns) == BE.INDEX_COLS
    n = len(ix)
    assert np.load(d / "B_X_allsub.npy", mmap_mode="r").shape == (n, 5, 50, 50)
    assert np.load(d / "B_X_nosub.npy", mmap_mode="r").shape == (n, 5, 50, 50)
    assert np.load(d / "B_brightness_v1.npy").shape == (n, 20)
    E = np.load(d / "B_ellipse.npy")
    assert np.allclose(ix.log_n_ellipse, np.log(E.reshape(n, -1).sum(axis=1)))
    # v1 and allsub arrays: identical at 70 / 160 um, different in SPIRE; v1 and nosub: different at 70 / 160 um, identical in SPIRE
    X1, X2, X3 = np.load(d / "B_X_v1.npy"), np.load(d / "B_X_allsub.npy"), np.load(d / "B_X_nosub.npy")
    assert np.array_equal(X1[:, :2], X2[:, :2]) and not np.allclose(X1[:, 2:], X2[:, 2:])
    assert np.array_equal(X1[:, 2:], X3[:, 2:]) and not np.allclose(X1[:, :2], X3[:, :2])
    # the brightness variants differ only in the subtracted bands
    b1, b2, b3 = np.load(d / "B_brightness_v1.npy"), np.load(d / "B_brightness_allsub.npy"), np.load(d / "B_brightness_nosub.npy")
    names = PL.brightness_feature_names()
    pacs = [i for i, nm in enumerate(names) if nm.split("um")[0] in ("70", "160")]
    spire = [i for i, nm in enumerate(names) if nm.split("um")[0] in ("250", "350", "500")]
    assert np.array_equal(b1[:, pacs], b2[:, pacs]) and np.array_equal(b1[:, spire], b3[:, spire])


def test_export_buffer_pairs_share_validation_clumps_and_shrink_the_training_set(pipe):
    i0 = pd.read_csv(pipe["export"] / "b0/B_index.csv")
    i1 = pd.read_csv(pipe["export"] / "b1/B_index.csv")
    assert np.array_equal(i0[i0.partition == "validation"].clump_id, i1[i1.partition == "validation"].clump_id)
    assert (i1.partition == "train").sum() < (i0.partition == "train").sum()


# ------------------------------------------------------------------------------------------------ fit
def test_fit_wrote_every_configuration_with_the_extended_grid(pipe):
    specs, fits = pipe["specs"], pipe["ws"].fits
    assert pipe["n_done"] == len(specs) and len(list(fits.glob("*.json"))) == len(specs) == len(set(s.key() for s in specs))
    cnn = json.loads((fits / f"{[s for s in specs if s.family == 'cnn'][0].key()}.json").read_text())
    ctl = json.loads((fits / f"{[s for s in specs if s.family == 'control'][0].key()}.json").read_text())
    assert not cnn["low_dim"] and cnn["n_features"] >= 80 and len(cnn["lambda_grid"]) == 19 and cnn["lambda_grid"][0] == pytest.approx(1e-7)
    assert ctl["low_dim"] and len(ctl["lambda_grid"]) == 20 and ctl["lambda_grid"][0] == 0.0 and ctl["grid"][0]["sk_param"] is None
    for s in specs:
        r = json.loads((fits / f"{s.key()}.json").read_text())
        if s.task == "mean_class":
            assert all("val_unclipped" in g for g in r["grid"]) and r["mean_class_scoring"]
        z = np.load(fits / f"{s.key()}.npz")
        assert z["val_pred_raw"].shape == (len(r["grid"]), r["n_val"])


def test_area_feature_enters_the_design_matrix(pipe):
    fits = pipe["ws"].fits
    base = [s for s in pipe["specs"] if s.family == "cnn" and s.featset == "field" and s.variant == "v1" and s.task == "presence"]
    nf = {s.area: json.loads((fits / f"{s.key()}.json").read_text())["n_features"] for s in base}
    assert nf["logN"] == nf["none"] + 1 == nf["logN_free"]
    area_only = [s for s in pipe["specs"] if s.net == "area_only" and s.area == "logN" and s.task == "presence"][0]
    assert json.loads((fits / f"{area_only.key()}.json").read_text())["n_features"] == 1


def test_a_finished_fit_is_skipped_on_restart(pipe):
    n_files = len(list(pipe["ws"].fits.glob("*")))
    FP.run_all(pipe["ws"], pipe["specs"], jobs=1, saver=pipe["saver"])
    assert len(list(pipe["ws"].fits.glob("*"))) == n_files


# ------------------------------------------------------------------------------------------------ aggregate
def test_aggregate_outputs_and_consistency(pipe):
    out, s = pipe["out"], pipe["summary"]
    for f in ("results_validation_v2.csv", "paired_differences_v2.csv", "side_by_side_norm.csv", "grid_results_v2.csv", "edge_flags_v2.csv",
              "aggregate_summary_v2.json", "results_tables_v2.md"):
        assert (out / f).exists(), f
    assert s["max_abs_discrepancy_stored_vs_recomputed"] < 1e-9
    res = pd.read_csv(out / "results_validation_v2.csv")
    assert set(res["mode"].fillna("")) == {"", "clipped", "unclipped"}
    n_reg = sum(1 for sp in pipe["specs"] if sp.task == "mean_class")
    assert len(res[(res.task == "mean_class") & (res.family != "constant") & (res["mode"] == "unclipped")]) == n_reg
    for sc in V.SCHEMES:
        assert res[res.task == "presence"][f"log_loss_lo_{sc}"].notna().all()
    cl = res[res.task == "presence"]
    assert (cl.log_loss_lo <= cl.log_loss + 1e-12).all() and (cl.log_loss_hi >= cl.log_loss - 1e-12).all()
    assert (res.selected_penalty.dropna() >= 0).all()


def test_selected_penalties_are_flagged_at_the_edges_of_the_extended_grid(pipe):
    res = pd.read_csv(pipe["out"] / "results_validation_v2.csv")
    sel = res[res.family != "constant"]
    for _, r in sel.iterrows():
        n = 20 if r.low_dim else 19
        assert bool(r.at_grid_edge) == (r.penalty_index in (0, n - 1)), r.label
        if r.selected_unregularised:
            assert r.penalty_index == 0 and r.low_dim and r.edge_side == "weak"
    edge = pd.read_csv(pipe["out"] / "edge_flags_v2.csv")
    assert len(edge) == int(sel.at_grid_edge.sum())


def test_paired_comparisons_cover_normalisation_clipping_area_and_buffer(pipe):
    p = pd.read_csv(pipe["out"] / "paired_differences_v2.csv")
    comps = set(p.comparison)
    assert {"vs_constant", "vs_brightness_only_ellipse", "vs_brightness_only_field", "norm_allsub_minus_v1",
            "norm_nosub_minus_v1", "norm_allsub_minus_nosub", "area_logN_minus_none",
            "area_logN_free_minus_none", "ridge_clipped_minus_unclipped", "buffer_1_minus_0", "vs_area_only"} <= comps
    side = p[p.comparison == "norm_allsub_minus_v1"]
    assert (side.config.str.contains("allsub")).all() and len(side) > 0
    for sc in V.SCHEMES:
        assert side[f"lo_{sc}"].notna().all() and (side[f"lo_{sc}"] <= side[f"hi_{sc}"]).all()
    clip = p[p.comparison == "ridge_clipped_minus_unclipped"]
    assert (clip.task == "mean_class").all() and (clip["mode"] == "clipped").all()
    assert (clip["diff"] <= 1e-12).all()          # labels lie in [1, 2], so the best clipped RMSE cannot exceed the best unclipped one
    buf = p[p.comparison == "buffer_1_minus_0"]
    assert (buf.buffer == 1).all() and len(buf) > 0 and "buffer" in " ".join(buf.ref_config)


# ------------------------------------------------------------------------------------------------ primary background variant (2026-11-29)
VARIANT_IN_LABEL = re.compile(r"\[(v1|allsub|nosub)[,\]]")


def test_aggregation_marks_allsub_as_the_primary_variant(pipe):
    out, s = pipe["out"], pipe["summary"]
    res = pd.read_csv(out / "results_validation_v2.csv")
    assert res.is_primary_variant.dtype == bool
    assert (res.is_primary_variant == (res.variant == "allsub")).all()                      # the flag is exactly "this row's background variant is allsub"
    assert set(res.variant.dropna()) >= {"v1", "allsub", "nosub"}
    assert not res[res.family == "constant"].is_primary_variant.any() and not res[res.net == "area_only"].is_primary_variant.any()   # no variant
    prim = res[res.is_primary_variant]
    assert len(prim) > 0 and set(prim.variant) == {"allsub"} and {"cnn", "control"} <= set(prim.family)
    assert s["primary_variant"] == "allsub" and s["comparison_variants"] == ["v1", "nosub"] and s["primary_variant_recorded_in_fits"] == ["allsub"]
    assert [(c["comparison"], c["orientation"]) for c in s["norm_comparisons"]] == [
        ("norm_allsub_minus_v1", "allsub - v1"), ("norm_allsub_minus_nosub", "allsub - nosub"), ("norm_nosub_minus_v1", "nosub - v1")]
    assert json.loads((out / "aggregate_summary_v2.json").read_text())["primary_variant"] == "allsub"
    p = pd.read_csv(out / "paired_differences_v2.csv")
    assert p.is_primary_variant.dtype == bool and p.is_primary_variant.any() and not p.is_primary_variant.all()


def test_paired_variant_differences_are_oriented_primary_minus_comparison(pipe):
    p = pd.read_csv(pipe["out"] / "paired_differences_v2.csv")
    res = pd.read_csv(pipe["out"] / "results_validation_v2.csv")
    mode = lambda r: "" if pd.isna(r["mode"]) else r["mode"]
    info = {(r["sample"], r.buffer, r.task, mode(r), r.label): (r.variant, float(r[r.main_metric]), bool(r.is_primary_variant)) for _, r in res.iterrows()}
    norm = p[p.comparison.str.startswith("norm_")]
    assert set(norm.comparison) == {"norm_allsub_minus_v1", "norm_allsub_minus_nosub", "norm_nosub_minus_v1"}
    assert not set(p.comparison) & {"norm_v1_minus_allsub", "norm_nosub_minus_allsub", "norm_v1_minus_nosub"}          # never the reverse orientation
    for _, r in norm.iterrows():
        a, b = info[(r["sample"], r.buffer, r.task, mode(r), r.config)], info[(r["sample"], r.buffer, r.task, mode(r), r.ref_config)]
        first, second = r.comparison[len("norm_"):].split("_minus_")
        assert (a[0], b[0]) == (first, second)
        assert r["diff"] == pytest.approx(a[1] - b[1], abs=1e-8)                           # diff = first variant minus second variant, main metric
        assert bool(r.is_primary_variant) == a[2] == (first == "allsub")
        assert r.lo_cluster <= r.hi_cluster and r.lo_iid <= r.hi_iid
    for c in ("norm_allsub_minus_v1", "norm_allsub_minus_nosub", "norm_nosub_minus_v1"):
        sub = norm[norm.comparison == c]
        assert len(sub) > 0 and set(sub.is_primary_variant) == {c.startswith("norm_allsub")}
    n = {c: int((norm.comparison == c).sum()) for c in ("norm_allsub_minus_v1", "norm_allsub_minus_nosub", "norm_nosub_minus_v1")}
    assert n["norm_allsub_minus_nosub"] == n["norm_nosub_minus_v1"] < n["norm_allsub_minus_v1"]      # the synthetic buffer tier has v1 and allsub only


def test_side_by_side_lists_the_primary_oriented_rows_first(pipe):
    side = pd.read_csv(pipe["out"] / "side_by_side_norm.csv")
    p = pd.read_csv(pipe["out"] / "paired_differences_v2.csv")
    assert "is_primary_variant" in side.columns and len(side) == int(p.comparison.str.startswith("norm_").sum())
    order = ["norm_allsub_minus_v1", "norm_allsub_minus_nosub", "norm_nosub_minus_v1"]
    ranks = side.comparison.map(order.index).tolist()
    assert ranks == sorted(ranks) and set(ranks) == {0, 1, 2}
    assert side[side.comparison.str.startswith("norm_allsub")].is_primary_variant.all()
    assert not side[side.comparison == "norm_nosub_minus_v1"].is_primary_variant.any()


def test_markdown_tables_list_the_primary_variant_first_and_label_it(pipe):
    md = (pipe["out"] / "results_tables_v2.md").read_text()
    assert md.startswith("**Primary background variant: `allsub`**") and "comparison variants: `v1`, `nosub`" in md
    assert "(primary `allsub`, comparisons `v1`, `nosub`" in md
    assert "allsub - v1 (primary - comparison)" in md and "allsub - nosub (primary - comparison)" in md and "nosub - v1 (comparison - comparison)" in md
    table, groups, n_rows = -1, {}, 0
    for line in md.splitlines():
        if line.startswith("| configuration | role |"):
            table += 1
            continue
        if table < 0 or not line.startswith("| ") or line.startswith("| sample |") or "Side by side" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 9:                                                              # a side-by-side row (11 cells), not a result row
            continue
        label, role, mode = cells[0], cells[1], cells[2]
        m = VARIANT_IN_LABEL.search(label)
        n_rows += 1
        if m is None:
            assert role == "-", line                                                      # the constant and the log N control have no variant
            continue
        assert role == ("primary" if m.group(1) == "allsub" else "comparison"), line
        groups.setdefault((table, VARIANT_IN_LABEL.sub("[*,", label), mode), []).append(m.group(1))
    assert n_rows > 50 and table >= 0
    for key, variants in groups.items():                                                   # one configuration across the variants: primary first
        assert variants == [v for v in ("allsub", "v1", "nosub") if v in variants], (key, variants)
        if len(variants) == 3:
            assert variants[0] == "allsub"
    assert any(len(v) == 3 for v in groups.values())


def test_the_primary_variant_only_labels_and_orients_the_outputs(pipe, tmp_path):
    base = pd.read_csv(pipe["out"] / "results_validation_v2.csv")
    out = tmp_path / "v1_primary"
    s = AG.aggregate(pipe["ws"].fits, pipe["export"], out, n_boot=80, block_deg=1.0, label_version=LB.SYNTHETIC, primary_variant="v1")
    res = pd.read_csv(out / "results_validation_v2.csv")
    assert s["primary_variant"] == "v1" and s["comparison_variants"] == ["allsub", "nosub"] and s["primary_variant_recorded_in_fits"] == ["allsub"]
    assert set(res[res.is_primary_variant].variant) == {"v1"}
    pd.testing.assert_frame_equal(res.drop(columns="is_primary_variant"), base.drop(columns="is_primary_variant"))      # no number changes
    p, pb = pd.read_csv(out / "paired_differences_v2.csv"), pd.read_csv(pipe["out"] / "paired_differences_v2.csv")
    assert {"norm_v1_minus_allsub", "norm_v1_minus_nosub", "norm_nosub_minus_allsub"} <= set(p.comparison)
    assert not set(p.comparison) & {"norm_allsub_minus_v1", "norm_allsub_minus_nosub", "norm_nosub_minus_v1"}
    flip, orig = p[p.comparison == "norm_v1_minus_allsub"], pb[pb.comparison == "norm_allsub_minus_v1"]
    assert len(flip) == len(orig) > 0 and flip["diff"].sum() == pytest.approx(-orig["diff"].sum(), abs=1e-7)
    assert (out / "results_tables_v2.md").read_text().startswith("**Primary background variant: `v1`**")


def test_the_aggregation_refuses_an_unknown_or_an_absent_primary_variant(pipe, tmp_path):
    with pytest.raises(LB.PrimaryVariantError, match="must be one of"):
        AG.aggregate(pipe["ws"].fits, pipe["export"], tmp_path / "o1", n_boot=5, label_version=LB.SYNTHETIC, primary_variant="allsubb")
    only_v1 = tmp_path / "fits_v1"
    only_v1.mkdir()
    for jf in pipe["ws"].fits.glob("*.json"):
        if json.loads(jf.read_text())["spec"]["variant"] == "v1":
            shutil.copy(jf, only_v1 / jf.name)
            shutil.copy(jf.with_suffix(".npz"), only_v1 / jf.with_suffix(".npz").name)
    assert any(only_v1.glob("*.json"))
    with pytest.raises(LB.PrimaryVariantError, match="does not occur among"):               # the config's primary variant (allsub) has no fit here
        AG.aggregate(only_v1, pipe["export"], tmp_path / "o2", n_boot=5, label_version=LB.SYNTHETIC)
    with pytest.raises(LB.PrimaryVariantError, match="must be one of"):
        FP.Workspace(tmp_path / "w", LB.SYNTHETIC, "bogus")
    assert FP.Workspace(tmp_path / "w", LB.SYNTHETIC, "v1").primary_variant == "v1"


def test_fits_and_saved_heads_record_the_primary_variant(pipe):
    fits, heads = pipe["ws"].fits, pipe["heads"]
    assert pipe["ws"].primary_variant == "allsub"
    n_primary = 0
    for spec in pipe["specs"]:
        fit = json.loads((fits / f"{spec.key()}.json").read_text())
        side = json.loads((heads / f"{spec.key()}.json").read_text())
        for rec in (fit, side):
            assert rec["primary_variant"] == "allsub" and rec["is_primary_variant"] is (spec.variant == "allsub"), spec.key()
        n_primary += spec.variant == "allsub"
    assert 0 < n_primary < len(pipe["specs"])
    assert json.loads((heads / "saving.json").read_text())["primary_variant"] == "allsub"


def test_clipping_never_increases_rmse_for_the_same_penalty_and_labels_in_range(pipe):
    """Pointwise: for labels in [1, 2], |clip(p) - y| <= |p - y|, so the clipped RMSE of the SAME penalty is never larger."""
    g = pd.read_csv(pipe["out"] / "grid_results_v2.csv")
    g = g[g.task == "mean_class"]
    key = [c for c in g.columns if c not in ("mode", "penalty", "sk_param", "selected", "n_iter", "converged", "fit_seconds") and not c.startswith(("val_", "train_"))]
    m = g.pivot_table(index=key + ["penalty"], columns="mode", values="val_rmse")
    assert (m["clipped"] <= m["unclipped"] + 1e-12).all()
    y = pd.read_csv(pipe["export"] / "b0/B_labels.csv").mean_class.dropna()
    assert y.between(1.0, 2.0).all()


def test_tile_and_block_sensitivities_have_the_declared_group_counts(pipe):
    summ = json.loads((pipe["out"] / "aggregate_summary_v2.json").read_text())
    g = summ["groups"]["B_b0_presence"]["n_groups"]
    assert g["tile"] < g["block"] < g["cluster"] <= g["iid"]
    assert g["iid"] == summ["groups"]["B_b0_presence"]["n_val"]


def test_v1_grid_restriction_removes_the_new_penalties(pipe):
    assert pipe["summary_v1"]["v1_grid_only"] is True
    g = pd.read_csv(pipe["out"] / "grid_results_v2_v1grid.csv")
    assert g.penalty.min() >= 1e-4 * (1 - 1e-9) and g.penalty.max() <= 100 * (1 + 1e-9) and (g.penalty > 0).all()
    assert g.groupby(["task", "net", "featset", "variant", "area", "mode", "family"]).penalty.nunique().max() == 13


def test_reproduction_check_maps_v2_rows_to_v1_result_rows(pipe, tmp_path):
    """A fake 'v1 results' table built from v2 rows of the v1 configuration must be reproduced exactly; a perturbed one must not."""
    res = pd.read_csv(pipe["out"] / "results_validation_v2.csv")
    rows = []
    for _, r in res[(res.buffer == 0) & (res.family != "constant")].iterrows():
        main = r.main_metric
        if r.family == "cnn" and r.variant == "v1" and r.rep == "gray" and r.area == "none" and r["mode"] != "clipped":
            cfg = f"{r.net} {AG.FS_LABEL[r.featset]} (no validity)"
        elif r.family == "control" and r.net == "bright_ell" and r.variant == "v1" and r["mode"] != "clipped":
            cfg = "brightness-only"
        elif r.family == "control" and r.net == "bright_ell" and r.variant == "allsub" and r["mode"] != "clipped":
            cfg = "brightness-only (variant: background removed in all bands)"
        else:
            continue
        rows.append({"sample": r["sample"], "task": r.task, "config": cfg, "main_metric": main, main: r[main], "penalty": r.selected_penalty})
    v1 = pd.DataFrame(rows)
    v1 = pd.concat([v1, pd.DataFrame([{"sample": "B", "task": "presence", "config": "constant", "main_metric": "log_loss", "log_loss": 0.5, "penalty": np.nan}])])
    path = tmp_path / "v1_results.csv"
    v1.to_csv(path, index=False)
    rc = AG.reproduction_check_vs_v1(path, res)
    assert rc["n_compared"] >= 9 and rc["max_abs_diff_main_metric"] == 0.0
    v1.loc[v1.config == "brightness-only", "log_loss"] += 0.01
    v1.to_csv(path, index=False)
    assert AG.reproduction_check_vs_v1(path, res)["max_abs_diff_main_metric"] == pytest.approx(0.01)


# ------------------------------------------------------------------------------------------------ discipline, driver, plan
def test_no_file_of_the_held_out_section_was_opened_during_the_pipeline(pipe):
    names = [Path(p).name for p in pipe["opened"] if isinstance(p, str) and not p.isdigit()]
    assert len(names) > 50
    bad = [n for n in names if n.startswith(("ids_" + HELD, "y_" + HELD, "diagnostics_" + HELD, HELD + "_buffer", "X_" + HELD))]
    assert bad == []
    assert any(n.startswith("ids_train") for n in names) and any(n.startswith("y_validation") for n in names)


def test_default_config_enumerates_the_documented_matrix():
    cfg = V.load_config(RUN / "configs/rerun_config.json")
    sp = V.enumerate_specs(cfg)
    assert len(sp) == 540 and len({s.key() for s in sp}) == 540 and len(V.extraction_jobs(sp)) == 44
    jobs = {(j["sample"], j["buffer"], j["variant"], j["rep"], j["net"]): j["ln_modes"] for j in V.extraction_jobs(sp)}
    assert jobs[("B", 0, "v1", "gray", "convnext_tiny")] == ["map", "none", "pooled"]
    assert jobs[("B", 0, "nosub", "gray", "resnet18")] == ["none"]
    assert jobs[("B", 0, "v1", "gray", "resnet18")] == ["none"]
    assert {s.buffer for s in sp} == {0, 1, 5} and {s.sample for s in sp} == {"A", "B"}
    assert all(s.buffer == 0 for s in sp if s.family == "cnn" and (s.rep != "gray" or s.ln != "none"))
    assert not any(s.sample == "A" and s.buffer != 0 for s in sp)


def test_driver_plan_lists_every_step_and_never_shells_out(tmp_path):
    cfg = V.load_config(RUN / "configs/rerun_config.json")
    plan = RA.render_plan(cfg)
    for step in RA.steps():
        assert f"`{step['id']}`" in plan
    for needle in ("extract_features_v2.py", "fit_probe_v2.py", "aggregate_v2.py", "--v1-grid-only", "tests_gpu", "side_by_side_norm.csv",
                   "ridge_clipped_minus_unclipped", "area_logN_minus_none", "ln_pooled_minus_none", "buffer_1_minus_0", "edge_flags_v2.csv",
                   "rsync -a scripts configs tests_gpu", "venv/bin/python -I", "mkdir -p tmp", "`label_version` = `v3.2`", "### Saved models",
                   "--save-heads", "Models/round3_post_antigravity/image_probe_v2", "540 configurations", "scripts/v2_heads.py --manifest"):
        assert needle in plan, needle
    assert (RUN / "outputs/PLAN.md").read_text() == RA.render_plan(cfg, "$EXPORT", "$FITS")
    args = RA.exec_args("aggregate", "/a b/c&d", "/x y")
    assert isinstance(args, list) and "/a b/c&d" in args
    with pytest.raises(SystemExit):
        RA.exec_args("aggregate", "$EXPORT", "$FITS")
    with pytest.raises(SystemExit):
        RA.exec_args("sync_to_pt10", "a", "b")
    assert "shell=True" not in (RUN / "scripts/run_all.py").read_text().split("def main")[1]


# ------------------------------------------------------------------------------------------------ saved heads (round 3)
def test_every_fitted_head_is_saved_and_reproduces_the_stored_validation_predictions(pipe):
    """Reload every saved head (npz without pickle) and apply it to the validation features: the raw predictions of the fit, per
    saved penalty, are reproduced (the numpy expressions of scikit-learn: X @ coef.T + intercept)."""
    heads, ws = pipe["heads"], pipe["ws"]
    keys = {s.key() for s in pipe["specs"]}
    assert {p.stem for p in heads.glob("*.npz")} == keys == {p.stem for p in heads.glob("*.json") if p.name != "saving.json"}
    man = pd.read_csv(heads / "manifest.csv").set_index("path")
    assert set(man.index) == {f"{k}.npz" for k in keys} | {f"{k}.json" for k in keys} | {"saving.json"}
    worst = 0.0
    for spec in pipe["specs"]:
        key = spec.key()
        assert man.loc[f"{key}.npz", "sha256"] == HD.sha256_file(heads / f"{key}.npz")
        head = HD.SavedHead(heads / f"{key}.npz", man.loc[f"{key}.npz", "sha256"])
        side = json.loads((heads / f"{key}.json").read_text())
        assert side["label_version"] == LB.SYNTHETIC and side["n_features"] == head.a["feature_mean"].shape[0] and side["saving_mode"] == "all"
        assert side["saved_grid_indices"] == list(range(len(head.lam))) and side["inputs_sha256"]["export_labels"] == LB.sha256_file(pipe["export"] / f"b{spec.buffer}" / f"{spec.sample}_labels.csv")
        assert side["n_train"] == json.loads((ws.fits / f"{key}.json").read_text())["n_train"] and side["seed"] is None
        F = ws.matrix(spec)
        tr, va, y = ws.task_rows(spec.sample, spec.buffer, spec.task)
        logn = ws.logn(spec.sample, spec.buffer)
        Fva = None if F is None else F[va]
        lva = None if spec.area == "none" else logn[va]
        Ftr = None if F is None else F[tr]
        ltr = None if spec.area == "none" else logn[tr]
        _, zva = V.standardize_with_area(Ftr, Fva, ltr, lva, spec.area)
        np.testing.assert_array_equal(head.standardize(Fva, lva), zva)             # the saved statistics give the fit's own standardisation, bit for bit
        stored = np.load(ws.fits / f"{key}.npz")["val_pred_raw"]
        for row, gi in enumerate(head.grid_index):
            d = np.max(np.abs(head.predict_raw(Fva, lva, row) - stored[gi]))
            worst = max(worst, float(d))
    assert worst < 1e-12, worst


def test_saved_heads_load_without_pickle_and_record_the_inputs(pipe):
    heads = pipe["heads"]
    spec = next(s for s in pipe["specs"] if s.family == "cnn" and s.task == "mean_class")
    with np.load(heads / f"{spec.key()}.npz", allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)
        assert {"coef", "intercept", "lam", "grid_index", "sk_param", "feature_mean", "feature_scale", "area_scale", "classes", "kind", "task", "penalty"} <= set(z.files)
        assert str(z["kind"]) == "reg" and str(z["penalty"]) == "l2" and len(z["classes"]) == 0
    side = json.loads((heads / f"{spec.key()}.json").read_text())
    assert {"features_field", "export_labels", "export_index"} <= set(side["inputs_sha256"]) and "NOT saved" in side["backbone"]
    assert side["spec"] == spec.to_dict() and side["roles"].keys() == {"full_grid", "v1_subgrid", "full_grid_unclipped", "v1_subgrid_unclipped"}
    fit = json.loads((pipe["ws"].fits / f"{spec.key()}.json").read_text())
    assert fit["label_version"] == LB.SYNTHETIC and fit["saved_head"]["mode"] == "all"
    assert json.loads((heads / "saving.json").read_text())["mode"] == "all"
