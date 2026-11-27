"""Builder side on real data: a rebuild reproduces stored files byte for byte; restart logic; atomic writes."""
import shutil

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import cutouts_v2_lib as C

L = C.L


def _pick_clumps(out_dir):
    man = pd.read_csv(out_dir / "cutout_manifest.csv")
    ids = []
    for key, mask in (("A", man["sample"] == "A"), ("B", man["sample"] == "B"), ("C", man["sample"] == "C"),
                      ("none", man["sample"] == "none"), ("test", man.section == "test")):
        ids.append(int(man[mask].clump_id.iloc[3]))
    return man, ids


def test_rebuild_is_bit_identical_for_each_sample_class(out_dir, cache_dir, tmp_path):
    man, ids = _pick_clumps(out_dir)
    ctx = C.make_context(cache_dir, tmp_path, max_open=4)
    for cid in ids:
        pidx = ctx.pidx.loc[cid]
        sb = L.support_bounds([pidx.pmw_glon_deg], [pidx.pmw_glat_deg])
        row = C.build_one(ctx, cid, tuple(float(x[0]) for x in sb))
        with fits.open(C.fits_path(out_dir, cid), memmap=False) as a, fits.open(C.fits_path(tmp_path, cid), memmap=False) as b:
            for ha, hb in zip(a, b):
                if ha.data is not None:
                    assert ha.data.tobytes() == hb.data.tobytes()
                assert ([(c.keyword, c.value) for c in ha.header.cards if c.keyword != "CHECKSUM"]
                        == [(c.keyword, c.value) for c in hb.header.cards if c.keyword != "CHECKSUM"])   # CHECKSUM embeds the write time
                assert hb.verify_checksum() == 1 and hb.verify_datasum() == 1
        stored = man[man.clump_id == cid].iloc[0]
        assert row["sample"] == stored["sample"] and row["n_invalid_250"] == stored["n_invalid_250"]


def test_verify_existing_rejects_truncated_stale_and_foreign_files(out_dir, tmp_path):
    man = pd.read_csv(out_dir / "cutout_manifest.csv")
    cid = int(man.clump_id.iloc[100])
    src = C.fits_path(out_dir, cid)
    shas, bid = C.policy_hashes(), C.code_fingerprint()
    good = tmp_path / "cutouts"
    good.mkdir()
    dst = good / src.name
    shutil.copy(src, dst)
    assert C.verify_existing(dst, cid, bid, shas)
    assert not C.verify_existing(dst, cid + 1, bid, shas)             # another clump's id
    assert not C.verify_existing(dst, cid, "0" * 16, shas)           # a different code fingerprint
    assert not C.verify_existing(tmp_path / "missing.fits", cid, bid, shas)
    data = src.read_bytes()
    dst.write_bytes(data[: len(data) // 2])                           # truncated
    assert not C.verify_existing(dst, cid, bid, shas)
    flipped = bytearray(data)
    flipped[len(flipped) // 2] ^= 0xFF                                # corrupted data byte: checksum fails
    dst.write_bytes(bytes(flipped))
    assert not C.verify_existing(dst, cid, bid, shas)


def test_writer_leaves_no_temporary_file_and_replaces_atomically(out_dir, cache_dir, tmp_path):
    man, ids = _pick_clumps(out_dir)
    ctx = C.make_context(cache_dir, tmp_path, max_open=4)
    cid = ids[0]
    pidx = ctx.pidx.loc[cid]
    sb = L.support_bounds([pidx.pmw_glon_deg], [pidx.pmw_glat_deg])
    C.build_one(ctx, cid, tuple(float(x[0]) for x in sb))
    assert not list((tmp_path / "cutouts").glob("*.tmp"))
    assert len(list((tmp_path / "cutouts").glob("*.fits"))) == 1


def test_jsonl_reader_ignores_a_torn_last_line(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text('{"clump_id": 5, "x": NaN}\n{"clump_id": 6, "x": 1.5}\n{"clump_id": 7, "x": 2.')
    rows = C.read_jsonl(p)
    assert set(rows) == {5, 6} and np.isnan(rows[5]["x"]) and rows[6]["x"] == 1.5


def test_fits_header_carries_inclusion_flags_and_reasons(out_dir):
    man = pd.read_csv(out_dir / "cutout_manifest.csv")
    cid = int(man[man["sample"] == "B"].clump_id.iloc[0])
    with fits.open(C.fits_path(out_dir, cid)) as hd:
        h = hd[0].header
        assert h["INCL_A"] is False and h["INCL_B"] is True and h["INCL_C"] is True and h["SAMPLE"] == "B"
        assert h["REASNA"].startswith("incomplete:") and h["REASNB"] == "included" and h["REASNC"] == "included"
        assert h["NOSTITCH"] is True and h["NOFILL"] is True and h["UNSUBTR"] is True
        assert len(h["BUILD"]) == 16 and h["POLSHA12"] == C.policy_hashes()["v1_2_freeze"]
