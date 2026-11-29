#!/usr/bin/env python3
"""Aggregate the v2 probe fits (Mac, light, single process).  NOT RUN on real fits in the 2026-11-28 session (none exist yet);
exercised end to end on synthetic fits by ``tests/test_pipeline_synthetic.py``.

Reads  ``<fits>/*.json|npz`` (``fit_probe_v2.py``) and ``<export>/b{buffer}/{S}_{index,labels}.csv`` (export meta only).
Label version (round 3): ``--label-version`` (default: the ``label_version`` key of ``configs/rerun_config.json``, v3.2).  Every
``{S}_labels.csv`` read is checked against the export manifest and the pinned hash of the version, and every fit must carry the same
version (``v2_labels``; fail closed).  The reproduction check against image probe v1 compares only the tasks whose labels did not
change between v3.1 and v3.2 (binary class, mean class) when the version is v3.2: v1's presence results were fitted on v3.1 labels.
Primary background variant (2026-11-29): ``primary_variant`` of the config (``v2_labels.resolve_primary_variant``; the user chose ``allsub``;
``v1`` and ``nosub`` stay as comparison variants).  Every row of ``results_validation_v2.csv`` / ``paired_differences_v2.csv`` /
``side_by_side_norm.csv`` carries ``is_primary_variant``; the markdown tables list the primary variant first and label it ``primary``; the
background-variant differences are oriented primary minus comparison (``norm_allsub_minus_v1``, ``norm_allsub_minus_nosub``), then among the
comparison variants (``norm_nosub_minus_v1``); the summary records the primary variant.  Nothing is selected or scored differently: the
primary variant changes labels and orientation only.
Writes ``results_validation_v2.csv``, ``paired_differences_v2.csv``, ``side_by_side_norm.csv``, ``grid_results_v2.csv``,
``edge_flags_v2.csv``, ``val_predictions_v2_{S}_b{b}_{task}.csv``, ``aggregate_summary_v2.json`` and ``results_tables_v2.md``.

Selection (per configuration): the penalty with the smallest validation main metric (log loss; RMSE for the mean class); ties go to
the stronger penalty.  Mean class: selection AND scoring on predictions clipped to [1, 2] (primary, ``mode = clipped``); the raw
(unclipped) selection and scoring is reported as ``mode = unclipped`` (M3a).  Edge-of-grid selections are flagged (M3b).

Intervals (M5), 1,000 resamples of the validation clumps of the task, the same resamples for every configuration of a (sample,
task) so that differences are paired (and identical across buffers and normalisation variants, whose validation clumps are the same):
  iid      clumps resampled one by one (v1's interval, for the record; same seeds as v1)
  cluster  PRIMARY: whole clusters of ``shared_entity_component_id`` resampled
  tile     sensitivity: whole source Hi-GAL tiles resampled (few groups: wide, reported as a stress test)
  block    sensitivity: whole sky cells of ``block_deg`` x ``block_deg`` resampled (spatial-block bootstrap)
The intervals do not include the optimism of tuning the penalty on the validation clumps nor the variability of the training set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_metrics as M     # noqa: E402  (strict p > 0.5 hard labels)
import v2_gate as G           # noqa: E402
import v2_labels as LB        # noqa: E402
import v2_lib as V            # noqa: E402

RUN = HERE.parent
BASE_SEED_V1 = 20261127
SEED_V1_SAMPLES = ("B", "A")          # v1 seeds: BASE + 1000 * sample index + 10 * task index
SEED_V2 = 20261128
DEFAULT_N_BOOT = 1000
FS_LABEL = {"field": "field", "field_target": "field+target"}


def seed_for(sample: str, task: str, scheme: str) -> int:
    base = BASE_SEED_V1 if scheme == "iid" else SEED_V2
    return base + 1000 * SEED_V1_SAMPLES.index(sample) + 10 * V.TASKS.index(task) + 100000 * V.SCHEMES.index(scheme) * (scheme != "iid")


@dataclass
class Entry:
    sample: str
    buffer: int
    task: str
    mode: str                                   # "clipped" | "unclipped" | "" (classification)
    spec: Optional[V.Spec]                      # None for the constant
    best: int = -1
    grid: Optional[np.ndarray] = None
    rec: Optional[dict] = None
    pred: Optional[np.ndarray] = None
    point: Dict[str, float] = field(default_factory=dict)
    boot: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)       # scheme -> metric -> (n_boot,)
    n_clipped: int = 0

    @property
    def cfg(self) -> tuple:
        s = self.spec
        if s is None:
            return ("constant",)
        return (s.family, s.variant, s.rep, s.net, s.ln, s.featset, s.area)

    @property
    def label(self) -> str:
        s = self.spec
        if s is None:
            return "constant"
        if s.family == "control":
            return {"bright_ell": "brightness-only (ellipse + field)", "bright_field": "brightness-only (field only, ellipse-free)",
                    "area_only": "area only (log N_ellipse)"}[s.net] + (f" [{s.variant}]" if s.variant != "none" else "") \
                + ("" if s.area == "none" else f" + {s.area}")
        return f"{s.net} {FS_LABEL[s.featset]} [{s.variant}, {s.rep}, ln={s.ln}, area={s.area}]"


def load_fits(fits_dir: Path, v1_grid_only: bool = False, label_version: Optional[str] = None) -> List[dict]:
    recs = []
    for jf in sorted(Path(fits_dir).glob("*.json")):
        r = json.loads(jf.read_text())
        if label_version is not None:
            LB.check_version_matches(r.get("label_version"), label_version, f"fit {jf.name}")
        z = np.load(jf.with_suffix(".npz"))
        r["_pred"] = z["val_pred_raw"]
        r["_lam"] = np.asarray(z["lam"], dtype=np.float64)
        if v1_grid_only:                                    # the 13 values 1e-4 ... 1e2 of v1 (no unregularised, no < 1e-4)
            keep = np.flatnonzero((r["_lam"] >= 1e-4 * (1 - 1e-9)) & (r["_lam"] > 0))
            r["_pred"], r["_lam"] = r["_pred"][keep], r["_lam"][keep]
            r["grid"] = [r["grid"][i] for i in keep]
        recs.append(r)
    return recs


def group_meta(export_dir: Path, sample: str, buffer: int, label_version: Optional[str] = None):
    if label_version is not None:
        LB.verify_export_pair(export_dir, sample, buffer, label_version)         # the labels file must be the one of the version
    d = Path(export_dir) / f"b{buffer}"
    ix = pd.read_csv(d / f"{sample}_index.csv")
    lab = pd.read_csv(d / f"{sample}_labels.csv")
    assert np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy())
    return ix, lab


def entry_stats(task: str, yva: np.ndarray, e: Entry, weights: Dict[str, np.ndarray], main: str, all_metrics_scheme: str = "cluster"):
    e.point = M.all_metrics(task, yva, e.pred)
    for scheme, W in weights.items():
        m = V.weighted_metrics_safe(task, yva, e.pred, W)
        e.boot[scheme] = m if scheme == all_metrics_scheme else {main: m[main]}


def aggregate(fits_dir, export_dir, out_dir, n_boot: int = DEFAULT_N_BOOT, block_deg: float = 0.5, v1_grid_only: bool = False,
              tag: str = "", label_version: Optional[str] = None, primary_variant: Optional[str] = None) -> dict:
    """``label_version``: required (a real version of the config, or ``"synthetic"`` in the unit tests); None resolves the config key.
    ``primary_variant``: the primary background variant (None resolves the config key, ``v2_labels.resolve_primary_variant``); it must
    occur among the fits.  It marks and orients the outputs; it changes no selection, score or interval."""
    label_version = label_version if label_version is not None else LB.resolve_label_version()
    primary = LB.check_primary_variant(primary_variant) if primary_variant is not None else LB.resolve_primary_variant()
    t0 = time.time()
    fits_dir, export_dir, out_dir = Path(fits_dir), Path(export_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = load_fits(fits_dir, v1_grid_only, label_version)
    if not any(r["spec"]["variant"] == primary for r in recs):
        raise LB.PrimaryVariantError(f"primary_variant {primary!r} does not occur among the {len(recs)} fits of {fits_dir}: "
                                     f"nothing to mark as primary (variants present: {sorted({r['spec']['variant'] for r in recs})})")
    norm_cmp = LB.norm_comparisons(primary)
    groups: Dict[tuple, List[dict]] = {}
    for r in recs:
        sp = r["spec"]
        groups.setdefault((sp["sample"], sp["buffer"], sp["task"]), []).append(r)
    summary = {"label_version": label_version, "primary_variant": primary, "comparison_variants": list(LB.comparison_variants(primary)),
               "norm_comparisons": [{"comparison": c, "orientation": f"{a} - {b}"} for a, b, c in norm_cmp],
               "primary_variant_recorded_in_fits": sorted({str(r.get("primary_variant") or "unrecorded") for r in recs}),
               "n_configs": len(recs), "n_boot": n_boot, "v1_grid_only": v1_grid_only, "block_deg": block_deg,
               "max_abs_discrepancy_stored_vs_recomputed": 0.0, "groups": {}}
    grid_rows, res_rows, pair_rows, edge_rows = [], [], [], []
    all_entries: Dict[tuple, Entry] = {}
    val_ids_of: Dict[tuple, str] = {}
    for (S, b, task), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], V.TASKS.index(kv[0][2]))):
        kind, main = V.TASK_KIND[task], V.TASK_MAIN_METRIC[task]
        ix, lab = group_meta(export_dir, S, b, label_version)
        elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
        tr = np.flatnonzero((ix.partition == "train").to_numpy() & elig)
        va = np.flatnonzero((ix.partition == "validation").to_numpy() & elig)
        y = lab[task].to_numpy(float)
        ytr, yva = y[tr], y[va]
        ids_va = ix.clump_id.to_numpy()[va]
        val_ids_of[(S, b, task)] = hashlib.sha256(ids_va.astype(np.int64).tobytes()).hexdigest()
        labels = {"cluster": ix.cluster_id.to_numpy()[va], "tile": ix.tile.to_numpy()[va],
                  "block": G.sky_blocks(ix.pmw_glon_deg.to_numpy()[va], ix.pmw_glat_deg.to_numpy()[va], block_deg, block_deg)}
        weights = {sc: V.bootstrap_weights(sc, len(va), n_boot, seed_for(S, task, sc), labels.get(sc)) for sc in V.SCHEMES}
        summary["groups"][f"{S}_b{b}_{task}"] = {"n_train": int(len(tr)), "n_val": int(len(va)),
                                                 "n_groups": {sc: (int(len(np.unique(labels[sc]))) if sc in labels else int(len(va))) for sc in V.SCHEMES}}
        entries: List[Entry] = []
        c = Entry(S, b, task, "clipped" if kind == "reg" else "", None)
        c.pred = np.full(len(va), float(ytr.mean()))
        entries.append(c)
        for r in rs:
            spec = V.Spec(**r["spec"])
            assert r["n_val"] == len(va) and r["n_train"] == len(tr), (r["key"], r["n_val"], len(va))
            lam = r["_lam"]
            modes = ["clipped", "unclipped"] if kind == "reg" else [""]
            for mode in modes:
                vals, nclip = [], []
                for gi in range(len(lam)):
                    p = V.finalize_prediction(task, r["_pred"][gi], clipped=(mode != "unclipped"))
                    mm = M.all_metrics(task, yva, p)
                    vals.append(mm[main])
                    stored = r["grid"][gi]["val_unclipped"] if mode == "unclipped" else r["grid"][gi]["val"]
                    for k, v in mm.items():
                        summary["max_abs_discrepancy_stored_vs_recomputed"] = max(summary["max_abs_discrepancy_stored_vs_recomputed"], abs(v - stored[k]))
                best = V.select_best(vals)
                e = Entry(S, b, task, mode, spec, best=best, grid=lam, rec=r)
                e.pred = V.finalize_prediction(task, r["_pred"][best], clipped=(mode != "unclipped"))
                e.n_clipped = V.n_clipped(r["_pred"][best]) if kind == "reg" else 0
                entries.append(e)
                for gi, g in enumerate(r["grid"]):
                    mmv = g["val_unclipped"] if mode == "unclipped" else g["val"]
                    grid_rows.append({"sample": S, "buffer": b, "task": task, "mode": mode, **{k: v for k, v in spec.to_dict().items() if k not in ("sample", "buffer", "task")},
                                      "penalty": float(lam[gi]), "sk_param": g["sk_param"], **{f"val_{k}": v for k, v in mmv.items()},
                                      f"train_{main}": g.get(f"train_{main}_unclipped") if mode == "unclipped" else g[f"train_{main}"],
                                      "n_iter": g["n_iter"], "converged": g["converged"], "fit_seconds": g["fit_seconds"], "selected": gi == best})
        for e in entries:
            entry_stats(task, yva, e, weights, main)
            all_entries[(S, b, task, e.mode) + e.cfg] = e
        # prediction file
        pdf = pd.DataFrame({"clump_id": ids_va, "y": yva})
        for e in entries:
            pdf[e.label + (f" <{e.mode}>" if e.mode == "unclipped" else "")] = e.pred
        pdf.to_csv(out_dir / f"val_predictions_v2_{S}_b{b}_{task}{tag}.csv", index=False, float_format="%.10g")
        # rows
        for e in entries:
            row = {"sample": S, "buffer": b, "task": task, "mode": e.mode, "label": e.label, "n_train": len(tr), "n_val": len(va),
                   "main_metric": main, "is_primary_variant": e.spec is not None and e.spec.variant == primary}
            if e.spec is None:
                row.update(family="constant", variant="", rep="", net="constant", ln="", featset="", area="", n_features=0, low_dim=False,
                           selected_penalty=np.nan, penalty_index=-1, at_grid_edge=False, edge_side="", selected_unregularised=False,
                           n_nonconverged_in_grid=0, selected_converged=True, n_clipped_val=0)
            else:
                g = e.rec["grid"][e.best]
                row.update(family=e.spec.family, variant=e.spec.variant, rep=e.spec.rep, net=e.spec.net, ln=e.spec.ln,
                           featset=e.spec.featset, area=e.spec.area, n_features=e.rec["n_features"], low_dim=e.rec["low_dim"],
                           selected_penalty=float(e.grid[e.best]), penalty_index=e.best, **V.edge_info(e.best, e.grid),
                           n_nonconverged_in_grid=int(sum(not q["converged"] for q in e.rec["grid"])),
                           selected_converged=bool(g["converged"]), n_clipped_val=e.n_clipped)
                if row["at_grid_edge"]:
                    edge_rows.append({k: row[k] for k in ("sample", "buffer", "task", "mode", "label", "n_features", "selected_penalty", "edge_side",
                                                          "selected_unregularised")})
            for k, v in e.point.items():
                lo, hi = V.interval(e.boot["cluster"][k])
                row[k], row[k + "_lo"], row[k + "_hi"] = v, lo, hi
            for sc in V.SCHEMES:
                lo, hi = V.interval(e.boot[sc][main])
                row[f"{main}_lo_{sc}"], row[f"{main}_hi_{sc}"] = lo, hi
            res_rows.append(row)
    # paired differences (main metric), after all groups so that buffers can be paired
    def add_pair(e: Entry, ref: Entry, comparison: str):
        main = V.TASK_MAIN_METRIC[e.task]
        row = {"sample": e.sample, "buffer": e.buffer, "task": e.task, "mode": e.mode, "comparison": comparison,
               "is_primary_variant": e.spec is not None and e.spec.variant == primary, "config": e.label, "ref_config": ref.label + (f" (buffer {ref.buffer})" if ref.buffer != e.buffer else ""),
               "metric": main, "diff": e.point[main] - ref.point[main]}
        for sc in V.SCHEMES:
            lo, hi = V.interval(e.boot[sc][main] - ref.boot[sc][main])
            row[f"lo_{sc}"], row[f"hi_{sc}"] = lo, hi
        row["excludes_zero_cluster"] = bool(row["lo_cluster"] > 0 or row["hi_cluster"] < 0)
        pair_rows.append(row)

    def get(S, b, task, mode, cfg):
        return all_entries.get((S, b, task, mode) + cfg)
    for key, e in all_entries.items():
        S, b, task, mode = key[:4]
        if e.spec is None:
            continue
        s = e.spec
        const = get(S, b, task, "clipped" if V.TASK_KIND[task] == "reg" else "", ("constant",))      # the constant lies in [1, 2]: clipped = raw
        if const is not None:
            add_pair(e, const, "vs_constant")
        if s.family == "cnn":
            for ctrl_net, ar, name in (("bright_ell", "none", "vs_brightness_only_ellipse"), ("bright_field", "none", "vs_brightness_only_field"),
                                       ("bright_field", s.area, "vs_brightness_only_field_same_area"), ("area_only", s.area, "vs_area_only")):
                if name in ("vs_brightness_only_field_same_area", "vs_area_only") and s.area == "none":
                    continue
                ref = get(S, b, task, mode, ("control", s.variant, "", ctrl_net, "none", "", ar))
                if ref is None and ctrl_net == "area_only":
                    ref = get(S, b, task, mode, ("control", "none", "", ctrl_net, "none", "", ar))
                if ref is not None:
                    add_pair(e, ref, name)
        for var, rvar, cname in norm_cmp:                 # primary - each comparison variant, then among the comparison variants
            if s.variant == var:
                ref = get(S, b, task, mode, (s.family, rvar, s.rep, s.net, s.ln, s.featset, s.area))
                if ref is not None:
                    add_pair(e, ref, cname)
        if s.area != "none":
            ref = get(S, b, task, mode, (s.family, s.variant, s.rep, s.net, s.ln, s.featset, "none"))
            if ref is not None:
                add_pair(e, ref, f"area_{s.area}_minus_none")
        if s.family == "cnn" and s.rep != "gray":
            ref = get(S, b, task, mode, (s.family, s.variant, "gray", s.net, s.ln, s.featset, s.area))
            if ref is not None:
                add_pair(e, ref, f"rep_{s.rep}_minus_gray")
        if s.family == "cnn" and s.ln != "none":
            ref = get(S, b, task, mode, (s.family, s.variant, s.rep, s.net, "none", s.featset, s.area))
            if ref is not None:
                add_pair(e, ref, f"ln_{s.ln}_minus_none")
        if mode == "clipped" and V.TASK_KIND[task] == "reg":
            ref = get(S, b, task, "unclipped", e.cfg)
            if ref is not None:
                add_pair(e, ref, "ridge_clipped_minus_unclipped")
        if b != 0:
            ref = get(S, 0, task, mode, e.cfg)
            if ref is not None:
                if val_ids_of[(S, b, task)] == val_ids_of[(S, 0, task)]:
                    add_pair(e, ref, f"buffer_{b}_minus_0")
                else:
                    summary.setdefault("buffer_pairing_skipped_validation_ids_differ", []).append(f"{S}_b{b}_{task}")
    res = pd.DataFrame(res_rows)
    pairs = pd.DataFrame(pair_rows)
    res.to_csv(out_dir / f"results_validation_v2{tag}.csv", index=False, float_format="%.10g")
    pairs.to_csv(out_dir / f"paired_differences_v2{tag}.csv", index=False, float_format="%.10g")
    pd.DataFrame(grid_rows).to_csv(out_dir / f"grid_results_v2{tag}.csv", index=False, float_format="%.10g")
    pd.DataFrame(edge_rows).to_csv(out_dir / f"edge_flags_v2{tag}.csv", index=False)
    side = side_by_side(pairs, primary)
    side.to_csv(out_dir / f"side_by_side_norm{tag}.csv", index=False, float_format="%.10g")
    summary.update(n_result_rows=int(len(res)), n_paired_rows=int(len(pairs)), n_edge_selections=int(len(edge_rows)),
                   n_edge_selections_cnn=int(sum(1 for r in edge_rows if r["n_features"] > V.LOW_DIM_MAX_FEATURES)),
                   seconds=round(time.time() - t0, 1))
    (out_dir / f"aggregate_summary_v2{tag}.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"results_tables_v2{tag}.md").write_text(write_tables(res, pairs, primary))
    return summary


def fmt(v, lo=None, hi=None, d=4):
    if lo is None:
        return f"{v:.{d}f}"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def side_by_side(pairs: pd.DataFrame, primary: str) -> pd.DataFrame:
    """The background-variant differences of ``pairs`` (``norm_*``), primary-oriented rows first (``norm_allsub_minus_v1``,
    ``norm_allsub_minus_nosub``), then the differences among the comparison variants; the order inside a block is unchanged."""
    rank = {c: i for i, (_, _, c) in enumerate(LB.norm_comparisons(primary))}
    side = pairs[pairs.comparison.isin(list(rank))]
    return side.iloc[np.argsort(side.comparison.map(rank).to_numpy(), kind="stable")] if len(side) else side


def variant_role(variant: str, primary: str) -> str:
    """``primary`` / ``comparison`` for a background variant, ``-`` for rows that do not depend on one (the constant, the log N control)."""
    return "primary" if variant == primary else ("comparison" if variant in LB.KNOWN_VARIANTS else "-")


def order_rows_primary_first(sub: pd.DataFrame, primary: str) -> pd.DataFrame:
    """Rows of one (sample, buffer, task) table: configurations keep the order of their first appearance; the rows of one configuration
    that differ only in the background variant are listed primary variant first, then the comparison variants in ``KNOWN_VARIANTS`` order."""
    keys = list(zip(sub.family, sub.net, sub.rep, sub.ln, sub.featset, sub.area, sub["mode"]))
    first: Dict[tuple, int] = {}
    for k in keys:
        first.setdefault(k, len(first))
    vrank = {primary: 0, **{v: i + 1 for i, v in enumerate(LB.comparison_variants(primary))}}
    variants = sub.variant.tolist()
    order = sorted(range(len(sub)), key=lambda i: (first[keys[i]], vrank.get(variants[i], 99)))
    return sub.iloc[order]


def write_tables(res: pd.DataFrame, pairs: pd.DataFrame, primary: Optional[str] = None) -> str:
    """Compact headline tables: per sample / buffer / task, every configuration with its cluster interval (primary), the iid interval
    and the grid-edge flag, the primary background variant first and labelled ``primary``; then the side-by-side differences, oriented
    primary minus comparison variant (``allsub - v1``, ``allsub - nosub``), then among the comparison variants."""
    primary = LB.check_primary_variant(primary) if primary is not None else LB.resolve_primary_variant()
    comps = LB.comparison_variants(primary)
    lines = [f"**Primary background variant: `{primary}`** (`primary_variant` of `configs/rerun_config.json`); comparison variants: "
             + ", ".join(f"`{c}`" for c in comps) + ".  Rows are marked `primary` / `comparison` in the `role` column; within a configuration the primary "
             "variant is listed first; differences are oriented primary minus comparison variant.\n"]
    for (S, b, task), sub in res.groupby(["sample", "buffer", "task"], sort=False):
        main = sub.main_metric.iloc[0]
        sub = order_rows_primary_first(sub, primary)
        lines.append(f"### Sample {S}, buffer {b} arcmin, task {task} (validation clumps {int(sub.n_val.iloc[0]):,}; training {int(sub.n_train.iloc[0]):,})\n")
        lines.append(f"| configuration | role | mode | features | penalty | {main} [95% CI, cluster bootstrap] | iid CI | tile CI | block CI |")
        lines.append("|---|---|---|---:|---:|---|---|---|---|")
        for _, r in sub.iterrows():
            pen = "-" if np.isnan(r.selected_penalty) else ("unreg" if r.selected_unregularised else f"{r.selected_penalty:.3g}") + ("*" if r.at_grid_edge and not r.selected_unregularised else "")
            lines.append("| " + " | ".join([r.label, variant_role(r.variant, primary), r["mode"] or "-", str(int(r.n_features)) if r.n_features else "-", pen,
                                            fmt(r[main], r[f"{main}_lo"], r[f"{main}_hi"]),
                                            f"[{r[f'{main}_lo_iid']:.4f}, {r[f'{main}_hi_iid']:.4f}]",
                                            f"[{r[f'{main}_lo_tile']:.4f}, {r[f'{main}_hi_tile']:.4f}]",
                                            f"[{r[f'{main}_lo_block']:.4f}, {r[f'{main}_hi_block']:.4f}]"]) + " |")
        lines.append("")
    lines.append("`*` selected penalty at the first or last grid value (unreg = the unregularised option).  Intervals: 1,000 resamples; cluster = whole "
                 "shared_entity_component_id clusters (primary), iid = clumps one by one (v1), tile = whole Hi-GAL tiles, block = whole sky cells.\n")
    side = side_by_side(pairs, primary)
    if len(side):
        names = {c: f"{a} - {b}" for a, b, c in LB.norm_comparisons(primary)}
        lines.append(f"### Side by side across background variants (primary `{primary}`, comparisons {', '.join(f'`{c}`' for c in comps)}; same architecture; "
                     "diff = first variant minus second; negative = lower error / loss for the first variant)\n")
        lines.append("| sample | buffer | task | mode | comparison | orientation | configuration | diff [95% CI, cluster] | iid CI | tile CI | block CI |")
        lines.append("|---|---:|---|---|---|---|---|---|---|---|---|")
        for _, r in side.iterrows():
            orient = names[r.comparison] + (" (primary - comparison)" if r.is_primary_variant else " (comparison - comparison)")
            lines.append(f"| {r['sample']} | {r.buffer} | {r.task} | {r['mode'] or '-'} | {r.comparison} | {orient} | {r.config} | {fmt(r['diff'], r.lo_cluster, r.hi_cluster)} | "
                         f"[{r.lo_iid:.4f}, {r.hi_iid:.4f}] | [{r.lo_tile:.4f}, {r.hi_tile:.4f}] | [{r.lo_block:.4f}, {r.hi_block:.4f}] |")
        lines.append("")
    return "\n".join(lines)


def reproduction_check_vs_v1(results_v1_csv: Path, res: pd.DataFrame, tasks=None) -> dict:
    """Compare the v1 variant (gray, area none, buffer 0, clipped / classification, v1-grid-only aggregation) with the saved v1 results.
    ``tasks``: restrict the comparison to these tasks (v3.2: binary class and mean class, whose labels are those of round 2)."""
    v1 = pd.read_csv(results_v1_csv)
    worst, rows = 0.0, []
    for _, r in v1.iterrows():
        if r.config == "constant":
            continue
        sample, task = r["sample"], r.task
        if tasks is not None and task not in tasks:
            continue
        main = r.main_metric
        if r.config.startswith("brightness-only (variant"):
            m = res[(res["sample"] == sample) & (res.task == task) & (res.family == "control") & (res.net == "bright_ell") & (res.variant == "allsub") & (res.buffer == 0)]
        elif r.config == "brightness-only":
            m = res[(res["sample"] == sample) & (res.task == task) & (res.family == "control") & (res.net == "bright_ell") & (res.variant == "v1") & (res.buffer == 0)]
        else:
            if "+validity" in r.config:
                continue
            net, fs = r.config.replace(" (no validity)", "").split(" ", 1)
            fsk = {"field": "field", "field+target": "field_target"}[fs]
            m = res[(res["sample"] == sample) & (res.task == task) & (res.family == "cnn") & (res.net == net) & (res.featset == fsk)
                    & (res.variant == "v1") & (res.rep == "gray") & (res.ln == "none") & (res.area == "none") & (res.buffer == 0)]
        if task == "mean_class":
            m = m[m["mode"] == "unclipped"]       # v1 did not clip
        if len(m) != 1:
            continue
        d = abs(float(m.iloc[0][main]) - float(r[main]))
        worst = max(worst, d)
        rows.append({"sample": sample, "task": task, "config": r.config, "v1_value": float(r[main]), "v2_value": float(m.iloc[0][main]), "abs_diff": d,
                     "v1_penalty": float(r.penalty), "v2_penalty": float(m.iloc[0].selected_penalty)})
    return {"n_compared": len(rows), "max_abs_diff_main_metric": worst, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--export", type=Path, required=True, help="directory with b{buffer}/{S}_index.csv and _labels.csv")
    ap.add_argument("--out", type=Path, default=RUN / "outputs")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--block-deg", type=float, default=0.5)
    ap.add_argument("--v1-grid-only", action="store_true", help="restrict the penalty grid to v1's 13 values (reproduction check)")
    ap.add_argument("--compare-v1", type=Path, default=None, help="results_validation.csv of image probe v1 (with --v1-grid-only)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--label-version", choices=list(LB.VERSIONS), default=None,
                    help="default: the label_version key of configs/rerun_config.json (v3.2 in round 3)")
    a = ap.parse_args()
    version = LB.resolve_label_version(explicit=a.label_version)
    primary = LB.resolve_primary_variant()
    s = aggregate(a.fits, a.export, a.out, a.n_boot, a.block_deg, a.v1_grid_only, a.tag, version, primary)
    if a.compare_v1:
        res = pd.read_csv(a.out / f"results_validation_v2{a.tag}.csv")
        # v1's presence results were fitted on the v3.1 labels: under v3.2 only the tasks with unchanged labels can reproduce them
        tasks = None if version == "v3.1" else ("binary_class", "mean_class")
        rc = reproduction_check_vs_v1(a.compare_v1, res, tasks)
        rc["label_version"], rc["tasks_compared"] = version, list(tasks) if tasks else "all"
        (a.out / f"reproduction_check_vs_v1{a.tag}.json").write_text(json.dumps(rc, indent=2))
        s["reproduction_check_vs_v1"] = {k: rc[k] for k in ("n_compared", "max_abs_diff_main_metric")}
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
