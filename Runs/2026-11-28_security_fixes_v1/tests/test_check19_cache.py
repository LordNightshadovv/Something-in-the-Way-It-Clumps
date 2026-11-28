"""The source-validity cache behind the check #19 evidence lives in this run (outputs/check19_cache), is hashed in the manifest and in
provenance.json, is the default --cache-dir of the three scripts that read it, and is verified before use."""
import ast
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import PATCHED, ROOT, RUN, sha256
import check19_cache as CC

CACHE = RUN / "outputs" / "check19_cache"
SCRIPTS = [PATCHED / "image_cutouts_v2" / n for n in ("run_check19_trainval.py", "fault_injection_check19.py", "run_checks_v2.py")]


def _manifest():
    return json.loads((CACHE / CC.MANIFEST_NAME).read_text())


def _make_cache(tmp_path, n=3):
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(n):
        np.savez(src / f"valid_HiGAL_l{i:03d}_250um_image.npz", packed=rng.integers(0, 255, 40, dtype=np.uint8), shape=np.array([5, 64]))
    for i in range(2):                                              # option-B exterior caches: never copied, only counted
        np.savez(src / f"ext8_HiGAL_l{i:03d}_250um_image.npz", packed=np.zeros(8, np.uint8))
    return src


# ------------------------------------------------------------------------------------------------------------------------------
# the real cache of this run
# ------------------------------------------------------------------------------------------------------------------------------
def test_the_copied_cache_matches_its_manifest_file_by_file_and_is_below_200_mb():
    m = _manifest()
    on_disk = sorted(p.name for p in CACHE.glob("valid_*.npz"))
    assert on_disk == sorted(m["files"]) and m["n_files"] == len(on_disk) == 130
    assert sorted(p.name for p in CACHE.iterdir() if p.is_file()) == sorted(on_disk + [CC.MANIFEST_NAME])     # nothing else in there
    assert m["total_bytes"] == sum(p.stat().st_size for p in CACHE.glob("valid_*.npz")) < 200 * 1000 ** 2
    assert CC.verify_cache(CACHE) == {n: v["sha256"] for n, v in m["files"].items()}                            # every digest and size
    for name in on_disk[:5]:
        assert sha256(CACHE / name) == m["files"][name]["sha256"]
    assert m["n_opened_by_run_check19_trainval"] == sum(v["opened_by_run_check19_trainval"] for v in m["files"].values()) == 81
    assert m["ext8_files_in_source_not_copied_and_not_read_by_this_run"]["count"] == 130
    assert "indep_v2" in m["note"] and "full" in m["note"]                                                      # the path discrepancy is recorded


def test_provenance_json_records_sha256_and_size_of_every_cache_file():
    prov = json.loads((RUN / "provenance.json").read_text())
    sec = prov["check19_source_validity_cache"]
    m = _manifest()
    assert sec["n_files"] == m["n_files"] == len(sec["files"]) and sec["total_bytes"] == m["total_bytes"]
    assert sec["files"] == {k: {"sha256": v["sha256"], "bytes": v["bytes"], "opened_by_run_check19_trainval": v["opened_by_run_check19_trainval"]}
                            for k, v in m["files"].items()}
    assert sec["source_directory_at_time_of_use"] == m["source_directory_at_time_of_use"]
    listed = prov["files_created_in_this_run_dir_sha256 (all files except MANIFEST.sha256 and provenance.json)"]
    for name, rec in m["files"].items():
        assert listed[f"Runs/2026-11-28_security_fixes_v1/outputs/check19_cache/{name}"] == rec["sha256"]


def test_manifest_sha256_lists_every_cache_file():
    lines = (RUN / "MANIFEST.sha256").read_text().splitlines()
    listed = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in lines}
    for name, rec in _manifest()["files"].items():
        assert listed[f"Runs/2026-11-28_security_fixes_v1/outputs/check19_cache/{name}"] == rec["sha256"]


def test_saved_agreement_report_names_the_cache_it_was_computed_from():
    rep = json.loads((RUN / "outputs" / "check19_trainval_agreement.json").read_text())
    c = rep["source_validity_cache"]
    m = _manifest()["files"]
    assert c["dir"] == "Runs/2026-11-28_security_fixes_v1/outputs/check19_cache" and c["verified_against_manifest"] is True
    assert c["n_files_opened"] == len(c["sha256_of_files_opened"]) == 81
    assert all(m[n]["sha256"] == h and m[n]["opened_by_run_check19_trainval"] for n, h in c["sha256_of_files_opened"].items())


def test_default_cache_dir_is_the_in_run_copy_for_every_script_and_no_script_points_at_tmp():
    assert CC.DEFAULT_CACHE_DIR == CACHE
    for path in SCRIPTS:
        tree = ast.parse(path.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
                 and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--cache-dir"]
        assert len(calls) == 1, path.name
        kws = {k.arg: k.value for k in calls[0].keywords}
        assert "default" in kws and "required" not in kws, path.name
        assert "check19_cache" in ast.dump(kws["default"]) or "DEFAULT_CACHE_DIR" in ast.dump(kws["default"]), path.name
        assert "/private/tmp" not in path.read_text() and "/tmp/claude" not in path.read_text(), path.name


def test_run_check19_from_the_default_cache_reproduces_the_saved_agreement_counts_and_verifies_the_cache(tmp_path):
    """End to end on real train/validation clumps (first 12 selected), with the default --cache-dir (the in-run copy)."""
    mod = _load_run_check19()
    out = tmp_path / "agreement.json"
    assert mod.main(["--limit", "12", "--out-json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["n_clumps_checked"] == 12 and rep["clump_level_agreement"]["clumps_with_any_disagreement"] == []
    b = rep["band_level_agreement"]
    assert b["independent_vs_header_NEDGE_equal"] == b["independent_vs_header_NINTER_equal"] == rep["n_clump_bands_with_valid_pixels"] > 0
    c = rep["source_validity_cache"]
    assert c["verified_against_manifest"] is True and c["n_files_opened"] > 0
    assert set(c["sha256_of_files_opened"]) <= set(_manifest()["files"])


def _load_run_check19():
    from conftest import load_by_path
    return load_by_path("run_check19_for_cache_test", PATCHED / "image_cutouts_v2" / "run_check19_trainval.py")


def test_run_check19_refuses_a_tampered_cache_file_before_using_it(tmp_path):
    mod = _load_run_check19()
    cache = tmp_path / "cache"
    cache.mkdir()
    for p in CACHE.iterdir():                                         # a full copy, then one byte of one needed file is changed
        (cache / p.name).write_bytes(p.read_bytes())
    needed = sorted(n for n, v in _manifest()["files"].items() if v["opened_by_run_check19_trainval"])
    victim = cache / needed[0]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0x01
    victim.write_bytes(bytes(data))
    with pytest.raises(CC.CacheMismatch, match="SHA-256"):
        mod.main(["--cache-dir", str(cache), "--out-json", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


# ------------------------------------------------------------------------------------------------------------------------------
# the helper module
# ------------------------------------------------------------------------------------------------------------------------------
def test_cache_name_matches_what_the_builders_cache_writes():
    assert CC.cache_name("HiGAL_l11.000_250um_image.fits") == "valid_HiGAL_l11.000_250um_image.npz"
    cutout_lib = ROOT / "Runs" / "2026-11-25_image_cutout_pilot_v1" / "scripts" / "cutout_lib.py"
    assert 'f"valid_{tile_key(tile)}.npz"' in cutout_lib.read_text()


def test_build_copies_only_validity_caches_refuses_overwrite_and_records_what_was_opened(tmp_path):
    src = _make_cache(tmp_path)
    dest = tmp_path / "dest"
    opened = ["valid_HiGAL_l001_250um_image.npz"]
    m = CC.build(src, dest, opened, note="unit test")
    assert sorted(p.name for p in dest.iterdir()) == sorted([*(f"valid_HiGAL_l{i:03d}_250um_image.npz" for i in range(3)), CC.MANIFEST_NAME])
    assert m["n_files"] == 3 and m["n_opened_by_run_check19_trainval"] == 1
    assert m["ext8_files_in_source_not_copied_and_not_read_by_this_run"]["count"] == 2
    assert {n: v["opened_by_run_check19_trainval"] for n, v in m["files"].items()}["valid_HiGAL_l001_250um_image.npz"] is True
    assert len(CC.verify_cache(dest)) == 3
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        CC.build(src, dest, opened)
    with pytest.raises(SystemExit, match="not in the source"):
        CC.build(src, tmp_path / "dest2", ["valid_nope.npz"])


def test_verify_detects_a_changed_a_truncated_a_missing_and_an_unlisted_file(tmp_path):
    src = _make_cache(tmp_path)
    dest = tmp_path / "dest"
    CC.build(src, dest)
    name = "valid_HiGAL_l000_250um_image.npz"
    original = (dest / name).read_bytes()
    (dest / name).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(CC.CacheMismatch, match="SHA-256"):
        CC.verify_cache(dest)
    with pytest.raises(CC.CacheMismatch):
        CC.read_verified_bytes(dest, name, json.loads((dest / CC.MANIFEST_NAME).read_text())["files"])
    (dest / name).write_bytes(original[:-5])                                           # truncated
    with pytest.raises(CC.CacheMismatch):
        CC.verify_cache(dest, [name])
    (dest / name).write_bytes(original)
    assert CC.verify_cache(dest, [name])[name]
    (dest / name).unlink()
    with pytest.raises(CC.CacheMismatch, match="missing"):
        CC.verify_cache(dest, [name])
    with pytest.raises(CC.CacheMismatch, match="not listed"):
        CC.verify_cache(dest, ["valid_unlisted.npz"])
    with pytest.raises(CC.CacheMismatch, match="no cache manifest"):
        CC.verify_cache(tmp_path / "src")


def test_read_verified_bytes_parses_the_checked_bytes_not_a_second_read_of_the_path(tmp_path):
    src = _make_cache(tmp_path)
    dest = tmp_path / "dest"
    m = CC.build(src, dest)
    name = "valid_HiGAL_l002_250um_image.npz"
    data = CC.read_verified_bytes(dest, name, m["files"])
    (dest / name).write_bytes(b"replaced after the check")                              # the on-disk file changes afterwards
    with np.load(io.BytesIO(data)) as z:
        assert z["shape"].tolist() == [5, 64]                                           # the verified bytes are what is parsed
    assert CC.read_verified_bytes(dest, name) == b"replaced after the check"            # no manifest given: plain read


def test_manifest_generator_lists_every_run_file_and_the_cache_section_without_listing_itself():
    from conftest import load_by_path
    mm = load_by_path("make_manifest_for_test", RUN / "tools" / "make_manifest.py")
    prov, manifest = mm.build()
    listed = prov[mm.K_FILES]
    assert f"{mm.RUN_REL}/provenance.json" not in listed and f"{mm.RUN_REL}/MANIFEST.sha256" not in listed
    assert f"{mm.RUN_REL}/tools/make_manifest.py" in listed and f"{mm.RUN_REL}/outputs/check19_cache/{CC.MANIFEST_NAME}" in listed
    assert not any("__pycache__" in k for k in listed)
    rels = [p.relative_to(RUN) for p in RUN.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"]
    on_disk = {f"{mm.RUN_REL}/{r}" for r in rels if str(r) not in mm.SELF_LISTED}
    assert set(listed) == on_disk
    assert prov["check19_source_validity_cache"]["n_files"] == 130 and len(manifest.splitlines()) == len(listed) + len(prov[mm.K_OUTSIDE])
    assert set(prov[mm.K_ORIG]) == set(mm.ORIGINALS) and len(prov[mm.K_ORIG]) == 9


def test_readme_lists_every_cache_file_with_its_digest_and_the_digest_of_the_list():
    import hashlib
    m = _manifest()
    readme = (RUN / "README.md").read_text()
    appendix = readme[readme.index("## Appendix: the 130 check #19 cache files"):]
    for name, rec in m["files"].items():
        assert f"{name}  {rec['bytes']}  {rec['sha256']}  {'opened' if rec['opened_by_run_check19_trainval'] else '-'}" in appendix, name
    canon = "\n".join(f"{n} {v['bytes']} {v['sha256']}" for n, v in sorted(m["files"].items())) + "\n"
    assert hashlib.sha256(canon.encode()).hexdigest() in appendix
    assert f"Total {m['total_bytes']:,} bytes" in appendix
