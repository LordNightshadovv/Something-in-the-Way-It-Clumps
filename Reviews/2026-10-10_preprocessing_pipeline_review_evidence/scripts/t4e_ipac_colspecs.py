"""T4e: compare filter_catalogs_by_ellipse.ipac_layout/ipac_chunks (pandas read_fwf with header-bar colspecs) with astropy's IPAC reader."""
import sys, os, itertools; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd
from astropy.table import Table
from ipac_fast import header_info
mod = load_filter_module()
TMP = SCRATCH / "t4e_tmp"; TMP.mkdir(exist_ok=True)

def line_offsets(path, start, count, first_data_line):
    """return list of raw byte lines: header (first_data_line lines) and data lines [start, start+count)."""
    names, spans, off, W = header_info(path)
    with open(path, "rb") as h:
        header = h.read(off)
        h.seek(off + start*W); data = h.read(count*W)
    return header, data, W

def compare(path, start, count, label):
    names, colspecs, types, first = mod.ipac_layout(path)
    header, data, W = line_offsets(path, start, count, first)
    tmp = TMP / f"{path.stem}_{start}_{count}.tbl"
    tmp.write_bytes(header + data)
    # --- pipeline parse (same function as the pipeline), on the temp copy
    chunk = next(iter(mod.ipac_chunks(tmp, count)))
    # --- astropy parse
    t = Table.read(tmp, format="ascii.ipac")
    assert len(t) == count == len(chunk), (len(t), count, len(chunk))
    assert list(t.colnames) == names, "column names differ"
    bad = {}
    for c in names:
        a = t[c]; b = chunk[c]
        if types[c] in {"char", "varchar", "string"}:
            av = np.array([("" if np.ma.is_masked(x) else str(x)) for x in a], dtype=object)
            bv = np.array([("" if pd.isna(x) else str(x)) for x in b], dtype=object)
            mism = av != bv
        else:
            av = np.ma.filled(a.astype(float), np.nan) if hasattr(a, "filled") else np.asarray(a, float)
            bv = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            mism = ~((av == bv) | (np.isnan(av) & np.isnan(bv)))
        if mism.any(): bad[c] = (int(mism.sum()), [(int(i), av[i], bv[i]) for i in np.flatnonzero(mism)[:3]])
    key = ["designation", "ra", "dec", "clump_id_01"]
    print(f"{label}: rows {start}..{start+count-1}; columns compared: {len(names)}; key columns {key} mismatches: {[bad.get(k, 0) for k in key]}; other mismatching columns: {[k for k in bad if k not in key]}")
    for k, v in bad.items(): print("   MISMATCH", k, v)
    return bad

def separators_clean(path):
    """every header-bar position must hold a blank in every data row (otherwise a value spills across a field boundary)."""
    names, spans, off, W = header_info(path)
    bars = [spans[0][0]-1] + [s[1] for s in spans]
    n = (os.path.getsize(path) - off)//W
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(n, W))
    bad_rows = 0; bad_cols = {}
    step = 200_000
    for s in range(0, n, step):
        blk = np.asarray(mm[s:s+step][:, bars])
        nb = (blk != 32)
        if nb.any():
            bad_rows += int(nb.any(axis=1).sum())
            for j in np.flatnonzero(nb.any(axis=0)): bad_cols[bars[j]] = bad_cols.get(bars[j], 0) + int(nb[:, j].sum())
    return n, bad_rows, bad_cols

res = {}
for path in [ALLWISE_TBL, GLIMPSE_TBL]:
    names, spans, off, W = header_info(path)
    n = (os.path.getsize(path) - off)//W
    with open(path, "r", errors="replace") as h:
        rows_retrieved = [int(l.split("=")[1]) for l in itertools.islice(h, 10) if l.startswith("\\RowsRetrieved")][0]
    print(f"\n=== {path.name}: columns={len(names)}, line width={W-1}, data rows by byte count={n:,}, header RowsRetrieved={rows_retrieved:,}, equal={n == rows_retrieved}")
    print("   ipac_layout first colspec:", mod.ipac_layout(path)[1][:3], "...", "vs header_bars-based spans:", [(0 if i == 0 else a, b) for i, (a, b) in enumerate(spans[:3])])
    for start, count, lab in [(0, 2000, "first 2000"), (n//2, 2000, "middle 2000"), (n-2000, 2000, "last 2000")]:
        res[(path.name, lab)] = compare(path, start, count, f"{path.name} {lab}")
    tot, badr, badc = separators_clean(path)
    print(f"   separator-column blank check over ALL {tot:,} rows: rows with a non-blank at a bar position = {badr}; offending bar positions: {badc}")
