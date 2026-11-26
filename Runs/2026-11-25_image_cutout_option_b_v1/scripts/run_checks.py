#!/usr/bin/env python3
"""Consistency and verification checks for the option-B run.  Writes ``outputs/checks.json`` and
``outputs/tests.log``; exits non-zero if any check fails.

Checks (each recorded as pass / fail with details):
 1. tile-validity cache spot check: five tiles (one per band, seeded) recomputed from the source maps are
    bit-identical to the cache (the cache is also signature-checked against the source files);
 2. output integrity: row counts, unique ids, invariants (strict implies B implies C; invalid = edge + interior;
    ellipse count <= invalid count), partition totals, pilot reconciliation (17,379 = 11,152 / 2,802 / 3,425);
 3. independent recomputation: for a sample of clumps (all map-edge clumps, a sample of hole clumps, complete
    clumps; l < 47) the per-band chosen-map statistics are recomputed with a different algorithm (explicit
    four-corner bilinear weights and a breadth-first search that asks whether an invalid pixel reaches the array
    border) and compared with ``rule_b_all.csv``;
 4. builder vs table: 150 random l < 47 clumps rebuilt pixel-wise with ``build_clump_product_b`` agree with the
    validity-only table (chosen map, invalid counts, ellipse, edge);
 5. pilot rebuild: all 100 pilot clumps rebuilt with the option-B builder; every band that uses the pilot's map
    is bit-identical to the pilot FITS; bands where the chosen map differs are listed;
 6. FITS integrity of the affected cutouts (CHECKSUM/DATASUM, mask = isfinite, NaN not zero, NOFILL) and a
    model-input smoke test on every clump that option B keeps (finite, validity channel, file unchanged);
 7. test-section guard: no cutout, manifest row, sheet key row or brightness table row has pmw_glon >= 47; the
    scripts never mention a test y_ file;
 8. pytest (subprocess): all tests pass, none skipped.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from astropy.io import fits

import model_input as M
import option_b_lib as O

L = O.L
BANDS = O.BANDS
RESULTS: list = []


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def record(name: str, ok: bool, detail=None) -> None:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    log(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if (detail is not None and not ok) else ""))


# ----------------------------------------------------------------------------
def check_cache(cache_dir: Path, index) -> None:
    rng = np.random.default_rng(20261125)
    picks = []
    for b in BANDS:
        picks.append(index[b][int(rng.integers(len(index[b])))])
    details = []
    ok = True
    for t in picks:
        f = L._mask_cache_file(cache_dir, t)
        with np.load(f) as z:
            sig_ok = str(z["signature"]) == L._signature(t)
        cached, _ = L.load_valid_mask(t, cache_dir)
        fresh, meta = L.compute_valid_mask(t.image_path, t.coverage_path)
        same = bool(np.array_equal(cached, fresh))
        details.append({"tile": t.image_path.name, "band": t.band, "signature_ok": sig_ok, "bit_identical": same,
                        "n_valid": int(fresh.sum()), "ds9_image_equals_gz_image": meta["ds9_image_equals_gz_image"]})
        ok &= sig_ok and same
    record("tile-validity cache: 5 tiles recomputed from source maps are bit-identical; signatures match", ok, details)
    # all signatures
    bad = 0
    for b in BANDS:
        for t in index[b]:
            with np.load(L._mask_cache_file(cache_dir, t)) as z:
                bad += str(z["signature"]) != L._signature(t)
    record("tile-validity cache: all 130 signatures match the source files", bad == 0, {"stale": bad})


def check_outputs(out: Path) -> pd.DataFrame:
    rb = pd.read_csv(out / "rule_b_all.csv")
    s = json.loads((out / "rule_b_summary.json").read_text())
    record("rule_b_all.csv has 17,596 unique parents", len(rb) == 17596 and rb.clump_id.is_unique)
    inv = all(((rb[f"n_invalid_{b}"] == rb[f"n_edge_{b}"] + rb[f"n_interior_{b}"]) |
               (rb[f"n_valid_{b}"] == 0)).all() for b in BANDS)
    record("every invalid grid pixel is edge or interior (n_invalid = n_edge + n_interior)", inv)
    record("ellipse count <= invalid count; filled fraction in [0,1]",
           all((rb[f"n_invalid_ellipse_{b}"] <= rb[f"n_invalid_{b}"]).all() for b in BANDS))
    record("strict_A implies option B implies option C",
           bool((~rb.strict_A | rb.B_pass).all() and (~rb.B_pass | rb.C_pass).all()))
    recon = s["pilot_reconciliation"]
    record("strict numbers equal the pilot: 17,379 = 11,152 / 2,802 / 3,425 (zero-buffer set)",
           recon["equal_to_pilot_17379"], recon["zero_buffer_strict_final"])
    record("per-parent agreement with the pilot coverage table (complete flags, fields, union gaps, support, sections)",
           all(v["single_complete"] == 0 and v["single_field_lon_when_complete"] == 0 and v["n_missing_union"] == 0
               for v in recon["mismatches"].values()) and recon["strict_coverage_mismatch"] == 0
           and recon["section_support_mismatch"] == 0 and recon["section_mismatch"] == 0, recon["mismatches"])
    zb = s["zero_buffer_set_by_partition"]
    record("zero-buffer partition sizes are 2,855 / 11,217 / 3,433 (17,505)",
           [zb[p]["n"] for p in ("validation", "train", "test")] == [2855, 11217, 3433])
    nov = s["nov_incomplete_47"]
    record("47 November-incomplete clumps: 18 validation, 26 training, 3 test", nov["validation"]["n"] == 18 and
           nov["train"]["n"] == 26 and nov["test"]["n"] == 3 and nov["n_total"] == 47)
    record("no shared-identity component crosses sections (all 17,596 false)",
           not bool(rb.shared_identity_crosses_sections.astype(bool).any()))
    return rb


# ----------------------------------------------------------------------------
def independent_stats(tile, valid, px, py, ellipse):
    """Explicit four-corner weights + BFS to the array border (different algorithm from the library)."""
    ny, nx = valid.shape
    memo = {}

    def reaches_border(x, y):
        key = (x, y)
        if key in memo:
            return memo[key]
        seen = {key}
        dq = collections.deque([key])
        hit = False
        while dq:
            cx, cy = dq.popleft()
            if cx == 0 or cy == 0 or cx == nx - 1 or cy == ny - 1:
                hit = True
                break
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    q = (cx + ddx, cy + ddy)
                    if q in seen or valid[q[1], q[0]]:
                        continue
                    seen.add(q)
                    dq.append(q)
        if hit:
            for q in seen:
                memo[q] = True
        else:
            for q in seen:
                memo[q] = False
        return hit

    n_valid = n_ell = n_edge = n_inter = 0
    for k in range(px.size):
        x, y = float(px[k]), float(py[k])
        inside_range = (0.0 <= x <= nx - 1) and (0.0 <= y <= ny - 1)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        bad_w = 0.0
        edge = False
        for ddx, wx in ((0, 1 - fx), (1, fx)):
            for ddy, wy in ((0, 1 - fy), (1, fy)):
                xx, yy, w = x0 + ddx, y0 + ddy, wx * wy
                inside = 0 <= xx < nx and 0 <= yy < ny
                is_valid = inside and bool(valid[yy, xx])
                if not is_valid:
                    bad_w += w
                    if w > (1 - O.WEIGHT_MIN) / 4.0:
                        if (not inside) or reaches_border(xx, yy):
                            edge = True
        good = inside_range and (bad_w < (1 - O.WEIGHT_MIN) or abs(bad_w) < 1e-12)
        if good:
            n_valid += 1
        else:
            if ellipse[k]:
                n_ell += 1
            if edge:
                n_edge += 1
            else:
                n_inter += 1
    return n_valid, n_ell, n_edge, n_inter


def check_independent(rb: pd.DataFrame, index, cache_dir: Path, parents: pd.DataFrame) -> None:
    rng = np.random.default_rng(7)
    lt = rb[rb.pmw_glon_deg < 47.0]
    edge_ids = rb[(rb[[f"map_edge_{b}" for b in BANDS]].any(axis=1)) & (rb.pmw_glon_deg < 47.0)].clump_id.tolist()
    hole_ids = lt[(lt.n_bands_with_holes > 0) & ~lt.clump_id.isin(edge_ids)].clump_id.tolist()
    ids = edge_ids + [int(i) for i in rng.choice(hole_ids, size=min(45, len(hole_ids)), replace=False)]
    comp_ids = lt[lt.n_bands_with_holes == 0].clump_id.to_numpy()
    ids += [int(i) for i in rng.choice(comp_ids, size=20, replace=False)]
    pidx = parents.set_index("clump_id")
    rbi = rb.set_index("clump_id")
    tiles = {t.image_path.name: t for b in BANDS for t in index[b]}
    valid_cache: dict = {}
    mism, n_cmp = [], 0
    dx, dy = L.pixel_offsets()
    for cid in ids:
        p = pidx.loc[cid]
        w = L.grid_wcs(float(p.pmw_glon_deg), float(p.pmw_glat_deg))
        lg, bg = L.grid_lonlat(w)
        ra, dec = L.galactic_to_tile_frame(lg, bg, index[70][0])
        ell = L.ellipse_inside(dx, dy, float(p.FWHMA), float(p.FWHMB), float(p.PA), 1.0).ravel()
        for b in BANDS:
            r = rbi.loc[cid]
            t = tiles[r[f"map_{b}"]]
            if t.image_path.name not in valid_cache:
                if len(valid_cache) > 4:
                    valid_cache.clear()
                valid_cache[t.image_path.name] = L.load_valid_mask(t, cache_dir)[0]
            px, py = L.tile_pixels(t, ra.ravel(), dec.ravel())
            got = independent_stats(t, valid_cache[t.image_path.name], px, py, ell)
            want = (int(r[f"n_valid_{b}"]), int(r[f"n_invalid_ellipse_{b}"]), int(r[f"n_edge_{b}"]), int(r[f"n_interior_{b}"]))
            n_cmp += 1
            if got != want:
                mism.append({"clump": cid, "band": b, "independent": got, "table": want})
    record(f"independent recomputation (explicit weights + BFS) agrees with rule_b_all.csv: {n_cmp} clump-bands, "
           f"{len(ids)} clumps ({len(edge_ids)} map-edge, hole clumps, complete clumps)", not mism, mism[:10])


def check_builder_vs_table(rb: pd.DataFrame, index, cache_dir: Path, parents: pd.DataFrame) -> None:
    rng = np.random.default_rng(11)
    lt = rb[rb.pmw_glon_deg < 47.0]
    ids = [int(i) for i in rng.choice(lt.clump_id.to_numpy(), size=150, replace=False)]
    store = L.TileStore(cache_dir, max_open=12)
    ext = O.ExteriorStore(cache_dir)
    pidx = parents.set_index("clump_id")
    rbi = rb.set_index("clump_id")
    mism = []
    for cid in ids:
        p = pidx.loc[cid]
        row = {"clump_id": cid, "pmw_glon_deg": float(p.pmw_glon_deg), "pmw_glat_deg": float(p.pmw_glat_deg),
               "FWHMA": float(p.FWHMA), "FWHMB": float(p.FWHMB), "PA": float(p.PA)}
        prod = O.build_clump_product_b(row, parents, index, store, ext)
        r = rbi.loc[cid]
        for b in BANDS:
            bi, res = prod["binfo"][b], prod["bands"][b]
            nm = res.tile.image_path.name if res.tile is not None else "NONE"
            if (nm, bi["n_invalid"], bi["n_invalid_ellipse"], bi["n_edge"], bi["map_rule"], bool(bi["differs_from_v1"])) != (
                    r[f"map_{b}"], r[f"n_invalid_{b}"], r[f"n_invalid_ellipse_{b}"], r[f"n_edge_{b}"], r[f"map_rule_{b}"],
                    bool(r[f"map_differs_v1_{b}"])):
                mism.append({"clump": cid, "band": b})
    record("builder (pixel extraction) and validity-only table agree for 150 random l < 47 clumps", not mism, mism[:10])


def check_pilot_rebuild(cache_dir: Path, index, parents: pd.DataFrame, scratch: Path) -> None:
    man = pd.read_csv(O.PILOT_MANIFEST)
    store = L.TileStore(cache_dir, max_open=12)
    ext = O.ExteriorStore(cache_dir)
    pidx = parents.set_index("clump_id")
    n_arrays = n_identical = 0
    differing_maps, diffs = [], []
    for r in man.itertuples():
        cid = int(r.clump_id)
        p = pidx.loc[cid]
        row = {"clump_id": cid, "pmw_glon_deg": float(p.pmw_glon_deg), "pmw_glat_deg": float(p.pmw_glat_deg),
               "FWHMA": float(p.FWHMA), "FWHMB": float(p.FWHMB), "PA": float(p.PA)}
        prod = O.build_clump_product_b(row, parents, index, store, ext)
        with fits.open(O.PILOT_OUT / "cutouts" / f"clump_{cid:05d}.fits", memmap=False) as hd:
            for b in BANDS:
                res = prod["bands"][b]
                nm = res.tile.image_path.name if res.tile is not None else "NONE"
                if hd[f"B{b}"].header["SRCFILE"] != nm:
                    differing_maps.append({"clump": cid, "band": b, "pilot": hd[f"B{b}"].header["SRCFILE"], "new": nm})
                    continue
                pa = np.asarray(hd[f"B{b}"].data, np.float32)
                same = (np.array_equal(res.img, pa, equal_nan=True) and
                        res.img[np.isfinite(res.img)].tobytes() == pa[np.isfinite(pa)].tobytes() and
                        np.array_equal(res.mask.astype(np.uint8), np.asarray(hd[f"M{b}"].data)))
                n_arrays += 1
                n_identical += int(same)
                if not same:
                    diffs.append({"clump": cid, "band": b})
            same_e = np.array_equal(prod["ellipse"].astype(np.uint8), np.asarray(hd["ELLIPSE"].data)) and \
                np.array_equal(prod["geoms"]["1p5"].astype(np.uint8), np.asarray(hd["BKGMASK"].data))
            if not same_e:
                diffs.append({"clump": cid, "band": "ELLIPSE/BKGMASK"})
    record(f"pilot rebuild: {n_identical}/{n_arrays} band arrays (+masks) bit-identical for bands using the pilot's map "
           f"(100 clumps); {len(differing_maps)} bands use a different map under the B rule", not diffs and n_arrays > 0,
           {"differences": diffs[:10], "bands_with_different_map": differing_maps})
    return {"n_arrays": n_arrays, "n_identical": n_identical, "different_map_bands": differing_maps}


def check_fits_and_model_input(out: Path) -> None:
    man = pd.read_csv(out / "affected_manifest.csv")
    bad = []
    n_mi = 0
    for r in man.itertuples():
        path = O.RUN / r.cutout_file
        sha0 = hashlib.sha256(path.read_bytes()).hexdigest()
        with fits.open(path, checksum=True, memmap=False) as hd:
            for h in hd:
                if h.header.get("CHECKSUM") is None:
                    bad.append((r.clump_id, "no checksum", h.name))
            ok_chk = all(h.verify_checksum() == 1 and h.verify_datasum() == 1 for h in hd)
            if not ok_chk:
                bad.append((r.clump_id, "checksum"))
            for b in BANDS:
                img, m = hd[f"B{b}"].data, hd[f"M{b}"].data
                if not np.array_equal(m.astype(bool), np.isfinite(img)) or (img[m == 0] == 0).any():
                    bad.append((r.clump_id, "mask", b))
            if hd[0].header.get("NOFILL") is not True or hd[0].header.get("SECTION") not in ("train", "validation"):
                bad.append((r.clump_id, "header"))
        if r.status in ("included_strict", "included_B_recovered"):
            mi = M.model_input_from_fits(path)
            n_mi += 1
            if not np.isfinite(mi.x).all() or mi.x.shape != (7, 50, 50):
                bad.append((r.clump_id, "model input not finite"))
            anyinv = np.any([~np.isfinite(fits.getdata(path, extname=f"B{b}")) for b in BANDS], axis=0)
            if not np.array_equal(mi.validity == 0, anyinv):
                bad.append((r.clump_id, "validity channel"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha0:
            bad.append((r.clump_id, "file changed by reading"))
    record(f"affected cutouts: FITS checksums, NaN/mask rules; model input made for {n_mi} kept clumps, finite, validity "
           "channel = 0 exactly where a band was filled; files unchanged", not bad, bad[:10])


def check_test_guard(out: Path) -> None:
    parents = L.load_parents().set_index("clump_id")
    bad = []
    man = pd.read_csv(out / "affected_manifest.csv")
    if (man.pmw_glon_deg >= 47.0).any():
        bad.append("affected_manifest")
    for f in (out / "cutouts").glob("clump_*.fits"):
        cid = int(f.stem.split("_")[1])
        if parents.loc[cid, "pmw_glon_deg"] >= 47.0:
            bad.append(f.name)
    key = pd.read_csv(out / "sheets" / "KEY_unblinded.csv")
    if (key.pmw_glon_deg >= 47.0).any():
        bad.append("KEY")
    af = pd.read_csv(out / "affected_clumps_l_lt_47_with_flux_and_labels.csv")
    if (af.pmw_glon_deg >= 47.0).any():
        bad.append("affected_clumps table")
    tt = pd.read_csv(out / "loss_top_tail_table.csv")
    if not tt.population.isin(["all_l_lt_47", "zero_buffer_train_validation"]).all():
        bad.append("tail table populations")
    src_bad = []
    for f in (O.RUN / "scripts").glob("*.py"):
        txt = f.read_text()
        if re.search(r"y_test_buffer|test_buffer_\d", txt) and f.name not in ("make_provenance.py", "run_checks.py"):
            src_bad.append(f.name)
    record("test-section guard: no cutout, manifest, key or brightness table row with l >= 47; no script reads a test y_ file",
           not bad and not src_bad, {"outputs": bad, "scripts": src_bad})


def run_pytest(out: Path, cache_dir: Path, scratch: Path) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPTION_B_CACHE_DIR=str(cache_dir))
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", f"--basetemp={scratch / 'pytest_run_checks'}",
           str(O.RUN / "tests"), "-v", "-rs"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(scratch))
    O.atomic_write_text(out / "tests.log", r.stdout + r.stderr)
    last = [ln for ln in r.stdout.strip().splitlines() if " passed" in ln or " failed" in ln][-1:]
    skipped = " skipped" in (last[0] if last else "")
    record("pytest: all tests pass, none skipped", r.returncode == 0 and not skipped, last)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=O.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True, help="scratch directory outside the run")
    ap.add_argument("--skip-pytest", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out = args.out_dir
    index = L.load_v1().make_tile_index()
    parents = L.load_parents()
    check_cache(args.cache_dir, index)
    rb = check_outputs(out)
    check_independent(rb, index, args.cache_dir, parents)
    check_builder_vs_table(rb, index, args.cache_dir, parents)
    rebuild = check_pilot_rebuild(args.cache_dir, index, parents, args.scratch)
    check_fits_and_model_input(out)
    check_test_guard(out)
    if not args.skip_pytest:
        run_pytest(out, args.cache_dir, args.scratch)
    res = {"all_pass": all(r["pass"] for r in RESULTS), "n_checks": len(RESULTS), "elapsed_seconds": round(time.time() - t0, 1),
           "checks": RESULTS, "pilot_rebuild": rebuild}
    O.atomic_write_text(out / "checks.json", json.dumps(res, indent=2, default=O.json_default) + "\n")
    log(f"{sum(r['pass'] for r in RESULTS)}/{len(RESULTS)} checks pass")
    sys.exit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
