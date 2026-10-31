"""T1c: recompute ellipse membership on the raw 65-arcsec retrieval pairings under E0/G1/G2/G3 conventions."""
import sys, time, json, argparse; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from ipac_fast import iter_columns, to_float, to_int, to_str
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
import astropy.units as u

CONVS = ["E0", "G1", "G2", "G3"]

def load_parents():
    par = pd.read_csv(PARENT).sort_values("clump_id").reset_index(drop=True)
    cen = SkyCoord(ra=par.pmw_ra.values*u.deg, dec=par.pmw_dec.values*u.deg, frame="icrs")
    gal = cen.galactic
    return par, gal.l.deg, gal.b.deg

class Acc:
    def __init__(self, n_par):
        self.n_par = n_par
        self.inside = {c: 0 for c in CONVS}
        self.diff_rows = {c: 0 for c in CONVS}
        self.percl = {c: np.zeros(n_par, np.int64) for c in CONVS}
        self.percl_diff = {c: np.zeros(n_par, np.int64) for c in CONVS}
        self.keys = {c: [] for c in CONVS}      # source keys of inside rows (for unique-source counts)
        self.e0_pairs = []                      # (clump_id, source key) of E0-inside rows
        self.rows_total = 0; self.rows_valid = 0; self.rows_invalid = 0
        self.qdiff_rows = {c: 0 for c in CONVS}

def process_chunk(acc, par, glon, glat, cid, skey, ra, dec):
    A = par.FWHMA.values/2.0; B = par.FWHMB.values/2.0; PAr = np.deg2rad(par.PA.values)
    ids = par.clump_id.values
    n = len(cid); acc.rows_total += n
    pos = np.searchsorted(ids, cid); pos[pos >= len(ids)] = len(ids)-1
    ok = (ids[pos] == cid) & np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (dec >= -90) & (dec <= 90)
    acc.rows_valid += int(ok.sum()); acc.rows_invalid += int((~ok).sum())
    if not ok.any(): return
    pos = pos[ok]; cid = cid[ok]; skey = skey[ok]; ra = ra[ok]; dec = dec[ok]
    cen_ra = par.pmw_ra.values[pos]; cen_dec = par.pmw_dec.values[pos]
    c_icrs = SkyCoord(ra=cen_ra*u.deg, dec=cen_dec*u.deg, frame="icrs")
    s_icrs = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
    e, nn = c_icrs.spherical_offsets_to(s_icrs)
    E = e.to_value(u.arcsec); N = nn.to_value(u.arcsec)
    c_gal = SkyCoord(l=glon[pos]*u.deg, b=glat[pos]*u.deg, frame="galactic")
    s_gal = s_icrs.galactic
    dl, db = c_gal.spherical_offsets_to(s_gal)
    X = dl.to_value(u.arcsec); Y = db.to_value(u.arcsec)     # X = dl*cos(b) (true on-sky), Y = db
    th = PAr[pos]; a = A[pos]; b = B[pos]
    s, c = np.sin(th), np.cos(th)
    along = {
        "E0": (E*s + N*c,  E*c - N*s),
        "G1": (X*s + Y*c,  X*c - Y*s),
        "G2": (X*c + Y*s, -X*s + Y*c),
        "G3": (-X*c + Y*s, -X*s - Y*c),
    }
    ins = {}
    for k, (aa, bb) in along.items():
        q = (aa/a)**2 + (bb/b)**2
        q[np.isclose(q, 1.0, rtol=0.0, atol=5e-10)] = 1.0
        ins[k] = q <= 1.0
    for k in CONVS:
        m = ins[k]
        acc.inside[k] += int(m.sum())
        acc.percl[k] += np.bincount(pos[m], minlength=acc.n_par)
        d = m != ins["E0"]
        acc.diff_rows[k] += int(d.sum())
        acc.percl_diff[k] += np.bincount(pos[d], minlength=acc.n_par)
        acc.keys[k].append(skey[m])
    acc.e0_pairs.append(np.rec.fromarrays([cid[ins["E0"]], skey[ins["E0"]]], names="cid,skey"))

def sample_iter(survey, args, par_ids):
    if survey == "AllWISE" or survey == "GLIMPSE":
        path = ALLWISE_TBL if survey == "AllWISE" else GLIMPSE_TBL
        for s, cols in iter_columns(path, ["clump_id_01", "designation", "ra", "dec"], chunk_rows=args.chunk, max_rows=args.max_rows):
            yield to_int(cols["clump_id_01"]), to_str(cols["designation"]), to_float(cols["ra"]), to_float(cols["dec"])
    else:
        pf = pq.ParquetFile(UKIDSS_PQ)
        done = 0
        for batch in pf.iter_batches(batch_size=args.chunk, columns=["clump_id", "sourceID", "RA", "Dec"]):
            df = batch.to_pandas()
            yield pd.to_numeric(df.clump_id).values.astype(np.int64), df.sourceID.values.astype(np.int64), df.RA.values.astype(float), df.Dec.values.astype(float)
            done += len(df)
            if args.max_rows and done >= args.max_rows: break

def summarize(survey, acc, par):
    base = acc.percl["E0"]
    rows = []
    for k in CONVS:
        cnt = acc.percl[k]; dn = cnt - base
        rel_big = np.abs(dn) >= 0.5*np.maximum(base, 1)
        keys = np.concatenate(acc.keys[k]) if acc.keys[k] else np.array([])
        e0keys = np.unique(np.concatenate(acc.keys["E0"]))
        uk = np.unique(keys)
        n_only_e0 = int(len(np.setdiff1d(e0keys, uk, assume_unique=True))); n_only_g = int(len(np.setdiff1d(uk, e0keys, assume_unique=True)))
        rows.append(dict(unique_sources_only_in_E0=n_only_e0, unique_sources_only_in_this_convention=n_only_g, retained_E0_rows=int(acc.inside["E0"] - 0.5*(acc.diff_rows[k] + (acc.inside["E0"] - acc.inside[k]))) if k != "E0" else acc.inside["E0"], survey=survey, convention=k, inside_rows=acc.inside[k], unique_sources_inside=int(len(np.unique(keys))),
                         rows_differing_from_E0=acc.diff_rows[k], clumps_with_changed_member_set=int((acc.percl_diff[k] > 0).sum()),
                         clumps_count_changed_ge1=int((np.abs(dn) >= 1).sum()), clumps_count_changed_ge50pct=int(rel_big.sum()),
                         clumps_nonzero_count=int((cnt > 0).sum()), clumps_zero_count=int((cnt == 0).sum())))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("survey", choices=["AllWISE", "GLIMPSE", "UKIDSS"])
    ap.add_argument("--chunk", type=int, default=250_000)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    par, glon, glat = load_parents()
    acc = Acc(len(par))
    for i, (cid, skey, ra, dec) in enumerate(sample_iter(args.survey, args, par.clump_id.values)):
        process_chunk(acc, par, glon, glat, cid, skey, ra, dec)
        if i % 4 == 0: print(f"{args.survey} chunk {i} rows so far {acc.rows_total:,} elapsed {time.time()-t0:.0f}s", flush=True)
    summ = summarize(args.survey, acc, par)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summ.to_string(index=False))
    print("rows_total", acc.rows_total, "valid", acc.rows_valid, "invalid", acc.rows_invalid)
    tag = args.tag
    summ.to_csv(OUT/f"t1c_{args.survey}{tag}_summary.csv", index=False)
    pc = pd.DataFrame({"clump_id": par.clump_id.values, **{f"n_{k}": acc.percl[k] for k in CONVS}, **{f"ndiff_rows_{k}": acc.percl_diff[k] for k in CONVS[1:]}})
    pc.to_csv(OUT/f"t1c_{args.survey}{tag}_per_clump_counts.csv", index=False)
    # E0 reproduction against existing filtered parquet
    pairs = np.concatenate(acc.e0_pairs)
    mine = pd.DataFrame({"clump_id": pairs["cid"].astype(np.int64), "src": pairs["skey"]})
    if args.survey == "UKIDSS":
        ex = pq.read_table(FILT_OUT/"ukidss_ellipse_filtered.parquet", columns=["clump_id", "sourceID"]).to_pandas()
        ex = pd.DataFrame({"clump_id": pd.to_numeric(ex.clump_id).astype(np.int64), "src": ex.sourceID.astype(np.int64)})
    else:
        fn = "glimpse_ellipse_filtered.parquet" if args.survey == "GLIMPSE" else "allwise_ellipse_filtered.parquet"
        ex = pq.read_table(FILT_OUT/fn, columns=["clump_id_01", "designation"]).to_pandas()
        ex = pd.DataFrame({"clump_id": pd.to_numeric(ex.clump_id_01).astype(np.int64), "src": ex.designation.str.strip()})
    if args.max_rows is None:
        a = mine.sort_values(["clump_id", "src"]).reset_index(drop=True)
        b = ex.sort_values(["clump_id", "src"]).reset_index(drop=True)
        m = a.merge(b, how="outer", on=["clump_id", "src"], indicator=True)
        same = bool(len(a) == len(b) and (m._merge == "both").all() and len(m) == len(a))
        print("E0 reproduction: mine", len(a), "existing", len(b), "identical (sorted pair lists):", same)
        print(m._merge.value_counts().to_string())
        json.dump(dict(mine=len(a), existing=len(b), identical=bool(same), only_mine=int((m._merge=="left_only").sum()), only_existing=int((m._merge=="right_only").sum())),
                  open(OUT/f"t1c_{args.survey}{tag}_e0_reproduction.json", "w"))
    print("done in", time.time()-t0)
