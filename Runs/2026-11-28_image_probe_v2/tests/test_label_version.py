"""The label-version switch of image probe v2 (v3.2 default, v3.1 for round-2 comparison) and its fail-closed enforcement.

(a) v3.2 mode reads the v3.2 label files (sample B, buffer 0, train presence-eligible clumps 10,863; v3.1: 10,835) and keeps the
    arrays / manifest / splits / ids in the dataset run;
(b) tampering with a receipt, a label file, an export or a fit makes it fail, including the silent fallback (label root left on the
    v3.1 directory);
(c) pinned upstream files (the original loader, the dataset run's constants) are unchanged and never used for presence labels.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aggregate_v2 as AG
import fit_probe_v2 as FP
import v2_data as D
import v2_labels as LB
import v2_lib as V
import v2_upstream as UP

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V32 = "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/catalogue_inputs"
V31 = "Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs"
META = RUN / "outputs" / "export_meta_v3_2"            # manifest + labels + index of the real v3.2 export (the arrays are not in the repository)


def presence_eligible(src, sample="B", buffer=0, part="train"):
    ids, _ = D.load_ids_rows(src, sample, buffer, part)
    return int(D.load_labels(src, sample, buffer, part, ids)["eligible_presence"].sum())


# ---------------------------------------------------------------------------------------------------------------------------- (a)
def test_the_config_switch_is_v3_2_and_it_is_the_only_one():
    cfg = json.loads((RUN / "configs/rerun_config.json").read_text())
    assert cfg["label_version"] == "v3.2" and LB.resolve_label_version(cfg) == "v3.2"
    assert LB.resolve_label_version(cfg, "v3.1") == "v3.1" and LB.VERSIONS == ("v3.2", "v3.1")
    with pytest.raises(LB.LabelReceiptError, match="no 'label_version'"):
        LB.resolve_label_version({"tasks": []})                                  # no silent default
    with pytest.raises(LB.LabelReceiptError):
        LB.resolve_label_version({"label_version": "v3.3"})
    import ast
    for path in sorted((RUN / "scripts").glob("*.py")):                          # the label root is named in v2_labels (and the ids path in v2_data) only
        tree = ast.parse(path.read_text())
        doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
               and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant)}
        names = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc
                 and re.search(r"(^|/)catalogue_inputs(/|$)", n.value)]
        assert not names or path.name in ("v2_labels.py", "v2_data.py"), (path.name, names)


def test_default_data_source_reads_the_v3_2_label_files_and_the_dataset_run_for_everything_else():
    src = D.DataSource()
    assert src.label_version == "v3.2" and src.run == UP.DATA_RUN and UP.DATA_RUN_REL == "Runs/2026-11-27_image_cutouts_v2"
    assert src.y_path("B", 0, "train") == ROOT / V32 / "B" / "y_train_buffer_0arcmin.csv"
    assert src.ids_path("B", 0, "train") == ROOT / V31 / "B" / "ids_train_buffer_0arcmin.csv"          # ids files are byte-identical; they stay in the dataset run
    assert "splits" in src.split_path("B", 0, "train").parts and UP.DATA_RUN in src.split_path("B", 0, "train").parents
    assert src.arrays == UP.DATA_RUN / "outputs" / "arrays" and src.manifest_path == UP.DATA_RUN / "outputs" / "cutout_manifest.csv"
    for sample in ("A", "B"):                                                    # the ids files of the two label runs are the same bytes
        for part in D.PARTS:
            a = UP.sha256_file(ROOT / V32 / sample / f"ids_{part}_buffer_0arcmin.csv")
            assert a == UP.sha256_file(ROOT / V31 / sample / f"ids_{part}_buffer_0arcmin.csv")


def test_v3_2_mode_loads_v3_2_files_and_v3_1_mode_the_old_ones():
    """Sample B, buffer 0, train presence-eligible clumps: 10,863 (v3.2) against 10,835 (v3.1); validation 2,759 against 2,754."""
    s32 = D.DataSource()
    s31 = D.DataSource(labels=LB.LabelSource.for_version("v3.1"))
    assert (presence_eligible(s32), presence_eligible(s31)) == (10863, 10835)
    assert (presence_eligible(s32, part="validation"), presence_eligible(s31, part="validation")) == (2759, 2754)
    assert (presence_eligible(s32, "A"), presence_eligible(s31, "A")) == (10815, 10787)
    ids, _ = D.load_ids_rows(s32, "B", 0, "train")
    l32, l31 = D.load_labels(s32, "B", 0, "train", ids), D.load_labels(s31, "B", 0, "train", ids)
    changed = np.flatnonzero(~((l32.presence == l31.presence) | (l32.presence.isna() & l31.presence.isna())))
    assert len(changed) == 28 and l31.presence.iloc[changed].isna().all() and (l32.presence.iloc[changed] == 1).all()   # null -> 1, 28 clumps
    for t in ("binary_class", "mean_class"):                                      # the class tasks do not move
        assert l32[t].equals(l31[t]) and l32[f"eligible_{t}"].equals(l31[f"eligible_{t}"])
    t32 = D.load_sample_table(s32, "B", 0)
    assert int(t32[t32.partition == "train"].eligible_presence.sum()) == 10863


def test_receipts_equal_the_assembly_summaries_and_the_files_on_disk():
    for version in LB.VERSIONS:
        r = LB.RECEIPTS[version]
        for sample in ("A", "B"):
            summary = ROOT / r["root_rel"] / sample / "assembly_summary.json"
            assert LB.sha256_file(summary) == r["assembly_summary_sha256"][sample]
            out = json.loads(summary.read_text())["output_sha256"]
            for buffer in (0, 1, 5):
                for part in ("train", "validation"):
                    name = f"y_{part}_buffer_{buffer}arcmin.csv"
                    assert out[name] == r["y_sha256"][(sample, buffer)][part] == LB.sha256_file(ROOT / r["root_rel"] / sample / name), (version, sample, name)
    assert LB.RECEIPTS["v3.2"]["y_sha256"][("B", 0)]["train"] != LB.RECEIPTS["v3.1"]["y_sha256"][("B", 0)]["train"]
    assert set(LB.RECEIPTS["v3.2"]["export_labels_sha256"]) == set(LB.RECEIPTS["v3.1"]["export_labels_sha256"]) == {"B:0", "A:0", "B:1", "B:5"}
    assert not set(LB.RECEIPTS["v3.2"]["export_labels_sha256"].values()) & set(LB.RECEIPTS["v3.1"]["export_labels_sha256"].values())


def test_the_real_v3_2_export_meta_has_the_v3_2_labels():
    man = json.loads((META / "export_manifest.json").read_text())
    assert man["label_version"] == "v3.2" and man["dry_run"] is False and set(man["partitions"]) == {"train", "validation"}
    by = {(s["sample"], s["buffer"]): s for s in man["samples"]}
    assert by[("B", 0)]["presence_eligible"] == {"train": 10863, "validation": 2759} and by[("A", 0)]["presence_eligible"] == {"train": 10815, "validation": 2728}
    assert by[("B", 1)]["presence_eligible"]["train"] == 10847 and by[("B", 5)]["presence_eligible"]["train"] == 10794
    for (S, b) in by:
        assert LB.sha256_file(META / f"b{b}" / f"{S}_labels.csv") == LB.RECEIPTS["v3.2"]["export_labels_sha256"][f"{S}:{b}"] == man["files_written"][f"b{b}/{S}_labels.csv"]["sha256"]
        assert LB.verify_export_pair(META, S, b, "v3.2")
    # relative to the 2026-11-28 (v3.1) dry run: only the presence columns of 28 train and 5 validation clumps changed, null -> 1
    old = pd.read_csv(RUN / "outputs/export_dry_run/b0/B_labels.csv")
    new = pd.read_csv(META / "b0/B_labels.csv")
    assert new.clump_id.equals(old.clump_id)
    for c in ("binary_class", "eligible_binary_class", "mean_class", "eligible_mean_class"):
        assert new[c].equals(old[c]), c
    diff = new[~((new.presence == old.presence) | (new.presence.isna() & old.presence.isna()))]
    assert len(diff) == 33 and (diff.presence == 1).all() and old.loc[diff.index, "presence"].isna().all() and diff.eligible_presence.all() and not old.loc[diff.index, "eligible_presence"].any()


def test_the_real_export_has_no_clump_outside_train_and_validation():
    """The export index lists train and validation clumps only: none of its clump ids belongs to any other section of the dataset
    (clump id and section only are read from arrays/index.csv; no label or geometry of the other section is used)."""
    idx = pd.read_csv(UP.DATA_RUN / "outputs/arrays/index.csv", usecols=["clump_id", "section", "pmw_glon_deg"])
    other = set(idx.clump_id[~idx.section.isin(D.PARTS)])
    assert len(other) > 1000
    for (S, b) in (("B", 0), ("A", 0), ("B", 1), ("B", 5)):
        ix = pd.read_csv(META / f"b{b}" / f"{S}_index.csv")
        lab = pd.read_csv(META / f"b{b}" / f"{S}_labels.csv")
        assert set(ix.partition) == {"train", "validation"} and ix.clump_id.is_unique and not set(ix.clump_id) & other and not set(lab.clump_id) & other
        assert (ix.pmw_glon_deg < 47.0).all() and ix.clump_id.equals(lab.clump_id)
        sec = idx.set_index("clump_id").loc[ix.clump_id, "section"].to_numpy()
        assert (sec == ix.partition.to_numpy()).all()
    man = json.loads((META / "export_manifest.json").read_text())
    assert man["test_discipline"]["partitions_opened"] == ["train", "validation"] and man["test_discipline"]["n_clumps_l_ge_47_in_export"] == 0


# ---------------------------------------------------------------------------------------------------------------------------- (b)
def test_a_tampered_receipt_hash_makes_the_label_load_fail(monkeypatch):
    src = D.DataSource()
    ids, _ = D.load_ids_rows(src, "B", 0, "train")
    D.load_labels(src, "B", 0, "train", ids)                                       # fine
    monkeypatch.setitem(LB.RECEIPTS["v3.2"]["y_sha256"], ("B", 0), {"train": "0" * 64, "validation": "0" * 64})
    with pytest.raises(LB.LabelReceiptError, match="the receipt says"):
        D.load_labels(src, "B", 0, "train", ids)


def test_a_tampered_presence_count_makes_the_label_load_fail(monkeypatch):
    src = D.DataSource()
    ids, _ = D.load_ids_rows(src, "B", 0, "train")
    monkeypatch.setitem(LB.RECEIPTS["v3.2"]["presence_eligible"], ("B", 0, "train"), 10835)        # the v3.1 number
    with pytest.raises(LB.LabelReceiptError, match="presence-eligible"):
        D.load_labels(src, "B", 0, "train", ids)


def test_an_edited_label_file_is_refused(tmp_path):
    root = tmp_path / "labels" / "B"
    root.mkdir(parents=True)
    f = root / "y_train_buffer_0arcmin.csv"
    shutil.copy(ROOT / V32 / "B" / f.name, f)
    src = D.DataSource(labels=LB.LabelSource("v3.2", tmp_path / "labels", True))
    ids, _ = D.load_ids_rows(src, "B", 0, "train")
    D.load_labels(src, "B", 0, "train", ids)                                       # an identical copy passes
    lines = f.read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if ",1," in l and i > 3)
    lines[k] = lines[k].replace(",1,", ",0,", 1)
    f.write_text("\n".join(lines) + "\n")
    with pytest.raises(LB.LabelReceiptError, match="the receipt says"):
        D.load_labels(src, "B", 0, "train", ids)


def test_the_silent_fallback_to_the_v3_1_directory_is_caught():
    """The way the old code worked: y files read from <dataset run>/outputs/catalogue_inputs (v3.1).  Asking for v3.2 labels while the
    label root is still the v3.1 directory fails on the label file's hash."""
    stale = LB.LabelSource("v3.2", UP.DATA_RUN / "outputs" / "catalogue_inputs", True)
    src = D.DataSource(labels=stale)
    ids, _ = D.load_ids_rows(src, "B", 0, "train")
    with pytest.raises(LB.LabelReceiptError, match="the receipt says"):
        D.load_labels(src, "B", 0, "train", ids)
    # and the other way round: v3.1 asked, v3.2 directory
    with pytest.raises(LB.LabelReceiptError):
        D.load_labels(D.DataSource(labels=LB.LabelSource("v3.1", ROOT / V32, True)), "B", 0, "train", ids)


@pytest.fixture()
def meta_export(tmp_path):
    d = tmp_path / "export"
    shutil.copytree(META, d)
    return d


def test_the_export_check_accepts_the_right_version_only(meta_export):
    for S, b in (("B", 0), ("A", 0), ("B", 1), ("B", 5)):
        assert LB.verify_export_pair(meta_export, S, b, "v3.2")
        with pytest.raises(LB.LabelReceiptError, match="label_version"):
            LB.verify_export_pair(meta_export, S, b, "v3.1")
    f = meta_export / "b0" / "B_labels.csv"
    f.write_text(f.read_text().replace(",1.0,", ",0.0,", 1))
    with pytest.raises(LB.LabelReceiptError, match="differs from the export manifest"):
        LB.verify_export_pair(meta_export, "B", 0, "v3.2")
    man = json.loads((meta_export / "export_manifest.json").read_text())
    man["files_written"]["b0/B_labels.csv"]["sha256"] = LB.sha256_file(f)
    (meta_export / "export_manifest.json").write_text(json.dumps(man))
    with pytest.raises(LB.LabelReceiptError, match="receipt of label_version v3.2"):             # edited file + edited manifest: still not the pinned labels
        LB.verify_export_pair(meta_export, "B", 0, "v3.2")
    (meta_export / "export_manifest.json").unlink()
    with pytest.raises(LB.LabelReceiptError, match="no export_manifest"):
        LB.verify_export_pair(meta_export, "A", 0, "v3.2")


def test_the_fit_workspace_and_the_aggregation_refuse_an_export_or_fit_of_another_version(meta_export, tmp_path):
    ws = FP.Workspace(tmp_path / "w", "v3.2")
    ws.export = meta_export
    ws.meta("B", 0)                                                                # the right version loads
    wrong = FP.Workspace(tmp_path / "w2", "v3.1")
    wrong.export = meta_export
    with pytest.raises(LB.LabelReceiptError, match="label_version"):
        wrong.meta("B", 0)
    with pytest.raises(LB.LabelReceiptError, match="label_version"):
        AG.group_meta(meta_export, "B", 0, "v3.1")
    assert AG.group_meta(meta_export, "B", 0, "v3.2")[1].shape[0] == len(pd.read_csv(meta_export / "b0" / "B_index.csv"))
    fits = tmp_path / "fits"
    fits.mkdir()
    (fits / "x.json").write_text(json.dumps({"label_version": "v3.1", "spec": {}, "grid": []}))
    with pytest.raises(LB.LabelReceiptError, match="label_version"):
        AG.load_fits(fits, False, "v3.2")
    (fits / "x.json").write_text(json.dumps({"spec": {}, "grid": []}))              # a fit without the key is refused too
    with pytest.raises(LB.LabelReceiptError):
        AG.load_fits(fits, False, "v3.2")


# ---------------------------------------------------------------------------------------------------------------------------- (c)
def test_pinned_upstream_files_are_unchanged_and_the_original_loader_is_never_used_for_labels():
    assert len(UP.verify_all()) == len(UP.PINS)                                    # incl. model_input_v2.py (the loader) and normalization_constants.json
    import ast
    n_calls = 0
    for path in sorted((RUN / "scripts").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "load_inputs":
                n_calls += 1
                kw = {k.arg: k.value for k in node.keywords}
                assert isinstance(kw.get("task"), ast.Constant) and kw["task"].value is None, (path.name, node.lineno)   # never a task: its labels are v3.1
    assert n_calls >= 1                                                           # (build_export_v2's parity check reads ids and arrays only)
    assert UP.PINS["Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py"].startswith("da22f8b0")
    assert UP.verify("Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json")        # constants use no labels: unchanged
