"""03_finalize.py (freeze) and the --round2-saved flag of Models/tools/build_registry.py, on synthetic outputs in a temporary 'repository'."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

import r2s_common as C
import synth
from conftest import REPO, HAS_REPO, needs_repo


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """A temporary repo root holding synthetic round-2 save-run outputs laid out like Models/round2_shared_clumps_2026-11-27/."""
    from conftest import load_script
    cat = load_script("01_catalogue_save")
    cat.load_frozen()
    probe = load_script("02_probe_save")
    PL = probe.load_probe_lib()
    root = tmp_path_factory.mktemp("repo")
    w = synth.make_probe_world(root / "w", PL, probe)
    synth.add_probe_refs(w, PL, probe)
    probe.round2_stack = lambda: True
    models = root / "Models/round2_shared_clumps_2026-11-27"
    inputs = synth.make_catalogue_inputs(root / "cat_in")
    (root / "outputs").mkdir()
    assert cat.main(["--inputs", str(inputs), "--out", str(models / "catalogue"), "--pred-dir", str(root / "preds"), "--manifest",
                     str(root / "outputs/catalogue_manifest.json"), "--families", "random_forest", "--skip-input-pins"]) == 0
    assert probe.main(["--export-dir", str(w["exp"]), "--meta-dir", str(w["exp"]), "--features-dir", str(w["feat"]), "--fits-dir", str(w["fits"]),
                       "--selected-configs", str(w["sel"]), "--cat-inputs", str(w["cat"]), "--ref-probe-preds", str(w["refs"]),
                       "--out", str(models / "image_probe_v1"), "--manifest", str(root / "outputs/probe_manifest.json"), "--samples", "B",
                       "--skip-input-pins"]) == 0
    return root


def fin(fin_mod, root, *extra):
    return fin_mod.main(["--repo-root", str(root), "--catalogue-manifest", str(root / "outputs/catalogue_manifest.json"),
                         "--probe-manifest", str(root / "outputs/probe_manifest.json"), "--save-manifest", str(root / "outputs/SAVE_MANIFEST.json"), *extra])


def test_dry_run_writes_nothing_and_a_partial_set_cannot_be_frozen(tree, fin_mod, capsys):
    frozen = tree / "Models/round2_shared_clumps_2026-11-27/FROZEN.json"
    assert fin(fin_mod, tree, "--allow-partial") == 0 and not frozen.exists()
    assert fin(fin_mod, tree) == 1                       # counts differ from the 126 expected rows
    assert fin(fin_mod, tree, "--write-frozen") == 1 and not frozen.exists()


def test_frozen_json_is_written_once_and_lists_every_file_with_its_hash(tree, fin_mod):
    models = tree / "Models/round2_shared_clumps_2026-11-27"
    assert fin(fin_mod, tree, "--allow-partial", "--write-frozen") == 0
    fz = json.loads((models / "FROZEN.json").read_text())
    assert fz["round"] == 2 and fz["partial"] is True and fz["test_partition_opened"] is False and fz["labels_version"] == "v3.1"
    ids = set(fz["models"])
    assert "r2_catalogue_own_presence_random_forest" in ids
    assert "r2_probe_v1_B__resnet18__field_target__none__presence" in ids
    assert "r2_catrerun_refit_probe_own__B__presence__resnet18" in ids           # alias of the line above
    assert "r2_catrerun_refit_shared__B__presence__resnet18" in ids
    assert "r2_catrerun_combo_catalogue+brightness__B__presence" in ids
    a, b = fz["models"]["r2_catrerun_refit_probe_own__B__presence__resnet18"], fz["models"]["r2_probe_v1_B__resnet18__field_target__none__presence"]
    assert a["alias_of"] == "r2_probe_v1_B__resnet18__field_target__none__presence" and a["models_path"] == b["models_path"]
    for e in fz["models"].values():
        assert (tree / e["models_path"]).is_file() and e["models_path"] in e["files"]
        for rel, rec in e["files"].items():
            assert C.sha256_file(tree / rel) == rec["sha256"] and (tree / rel).stat().st_size == rec["bytes"]
        assert e["verification"]["status"] in ("ok", "reported", "no_reference")       # no round-2 reference exists for the synthetic catalogue run
    # a second write is refused
    assert fin(fin_mod, tree, "--allow-partial", "--write-frozen") == 1
    assert fin(fin_mod, tree, "--allow-partial", "--write-frozen", "--overwrite") == 0


def test_unexpected_file_and_failed_manifest_block_the_freeze(tree, fin_mod, tmp_path):
    stray = tree / "Models/round2_shared_clumps_2026-11-27/catalogue/stray.joblib"
    stray.write_bytes(b"x")
    try:
        assert fin(fin_mod, tree, "--allow-partial") == 1
    finally:
        stray.unlink()
    assert fin(fin_mod, tree, "--allow-partial") == 0
    p = tree / "outputs/catalogue_manifest.json"
    original = p.read_text()
    m = json.loads(original)
    m["any_check_failed"] = True
    p.write_text(json.dumps(m))
    try:
        assert fin(fin_mod, tree, "--allow-partial") == 1
    finally:
        p.write_text(original)


def test_a_missing_reference_or_mismatch_blocks_a_real_freeze(fin_mod):
    ent = lambda st: {"verification": {"status": st}}
    entries = {"a": ent("ok"), "b": ent("reported"), "c": ent("no_reference"), "d": ent("MISMATCH")}
    assert fin_mod.status_problems(entries, allow_partial=False) == ["c: verification status 'no_reference'", "d: verification status 'MISMATCH'"]
    assert fin_mod.status_problems(entries, allow_partial=True) == ["d: verification status 'MISMATCH'"]


def _load_registry_module(root):
    spec = importlib.util.spec_from_file_location("build_registry_for_test", str(REPO / "Models/tools/build_registry.py"))
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    br.ROOT = root
    br.MODELS = root / "Models"
    return br


@needs_repo
def test_registry_saved_round2_rows(tree, fin_mod, monkeypatch):
    br = _load_registry_module(tree)
    fz = json.loads((tree / "Models/round2_shared_clumps_2026-11-27/FROZEN.json").read_text())
    (tree / "Runs").mkdir(exist_ok=True)
    (tree / "Runs/evidence.json").write_text("{}")
    b = br.Builder()
    ent = fz["models"]["r2_catalogue_own_presence_random_forest"]
    b.saved_round2(model_id="r2_catalogue_own_presence_random_forest", family="random_forest", task="presence", cohort="own",
                   source_path="Runs/evidence.json", entry=ent, notes="n.")
    assert not b.errors and len(b.rows) == 1
    r = b.rows[0]
    assert r["round"] == "2" and r["status"] == "validation_only" and r["storage"] == "git" and r["models_path"] == ent["models_path"]
    assert r["sha256"] == ent["files"][ent["models_path"]]["sha256"] and int(r["bytes"]) == ent["files"][ent["models_path"]]["bytes"]
    # above 5 MiB -> release asset set (and the tree check then demands a .gitignore entry)
    monkeypatch.setattr(br, "BIG_BYTES", 1000)
    b2 = br.Builder()
    b2.saved_round2(model_id="x", family="random_forest", task="presence", cohort="own", source_path="Runs/evidence.json", entry=ent, notes="n.")
    assert b2.rows[0]["storage"] == "release-2026-11-29"
    # a file changed after the freeze is an error and no row is produced
    f = tree / ent["models_path"]
    original = f.read_bytes()
    f.write_bytes(original + b"\0")
    try:
        b3 = br.Builder()
        b3.saved_round2(model_id="x", family="random_forest", task="presence", cohort="own", source_path="Runs/evidence.json", entry=ent, notes="n.")
        assert b3.errors and not b3.rows and "changed since FROZEN.json" in b3.errors[0]
    finally:
        f.write_bytes(original)
    # missing source evidence
    b4 = br.Builder()
    b4.saved_round2(model_id="x", family="random_forest", task="presence", cohort="own", source_path="Runs/nope.json", entry=ent, notes="n.")
    assert any("missing evidence file" in e for e in b4.errors)


@needs_repo
def test_registry_flag_needs_frozen_json_and_default_is_unchanged(tmp_path):
    br = _load_registry_module(tmp_path)
    with pytest.raises(SystemExit, match="FROZEN.json"):
        br.load_round2_frozen()
    r = subprocess.run([sys.executable, str(REPO / "Models/tools/build_registry.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout          # without the flag the committed registry still verifies
    assert "round2-saved" in (REPO / "Models/tools/build_registry.py").read_text()
