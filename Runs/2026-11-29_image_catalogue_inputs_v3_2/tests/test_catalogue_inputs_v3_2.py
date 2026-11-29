"""Tests of the image-sample catalogue inputs with the v3.2 presence labels.

Value-level checks read TRAIN and VALIDATION files only.  For the test partition the tests compare file hashes (never label
content).  Run them after ``build_catalogue_inputs_v3_2.py`` and ``shared_cohort_impact.py`` have published ``outputs/``.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_catalogue_inputs_v3_2 as BC  # noqa: E402
import shared_cohort_impact as SC  # noqa: E402

A3 = BC.A3()
A2 = A3.A2()
OUT = BC.RUN / "outputs"
SAMPLES = BC.SAMPLES
NON_TEST = ("train", "validation")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return A2.read_csv(path)


@pytest.fixture(scope="module")
def labels():
    labels31, labels32, changed, hashes, config = A3.read_label_tables()
    return {"v31": labels31, "v32": labels32, "changed": changed}


# ----------------------------------------------------------------------------------------------------------------------
# synthetic: the base-sample gate is fail-closed
# ----------------------------------------------------------------------------------------------------------------------
def make_base(root, sample="A"):
    folder = root / "outputs/catalogue_inputs" / sample
    folder.mkdir(parents=True)
    (root / "outputs/splits" / sample).mkdir(parents=True)
    hashes = {}
    for stem in BC.stems():
        for prefix in BC.PREFIXES:
            path = folder / f"{prefix}_{stem}.csv"
            path.write_text(f"clump_id\n{prefix}{stem}\n")
            hashes[path.name] = sha(path)
    split = root / "outputs/splits" / sample / "train_buffer_0arcmin.csv"
    split.write_text("clump_id\n1\n")
    (folder / "assembly_summary.json").write_text(json.dumps({
        "output_sha256": hashes, "split_exports_sha256": {split.name: sha(split)}}))
    return folder


def test_base_sample_gate_accepts_an_intact_sample_and_rejects_drift(tmp_path, monkeypatch):
    folder = make_base(tmp_path)
    monkeypatch.setattr(BC, "IMG_OUT", tmp_path / "outputs")
    assert set(BC.verify_base_sample("A")["output_sha256"]) == {f"{p}_{s}.csv" for s in BC.stems() for p in BC.PREFIXES}
    (folder / "y_train_buffer_0arcmin.csv").write_text("clump_id\nchanged\n")
    with pytest.raises(ValueError, match="hash drift"):
        BC.verify_base_sample("A")


@pytest.mark.parametrize("damage, message", [
    (lambda folder: (folder / "X_train_buffer_0arcmin.csv").unlink(), "unexpected files"),
    (lambda folder: (folder / "extra.csv").write_text("x"), "unexpected files"),
])
def test_base_sample_gate_rejects_missing_and_extra_files(tmp_path, monkeypatch, damage, message):
    folder = make_base(tmp_path)
    monkeypatch.setattr(BC, "IMG_OUT", tmp_path / "outputs")
    damage(folder)
    with pytest.raises(ValueError, match=message):
        BC.verify_base_sample("A")


def test_base_sample_gate_rejects_a_changed_split_export(tmp_path, monkeypatch):
    make_base(tmp_path)
    monkeypatch.setattr(BC, "IMG_OUT", tmp_path / "outputs")
    (tmp_path / "outputs/splits/A/train_buffer_0arcmin.csv").write_text("clump_id\n2\n")
    with pytest.raises(ValueError, match="hash drift"):
        BC.verify_base_sample("A")


def test_pinned_assembly_v3_files_are_the_ones_on_disk():
    assert sha(BC.ASM3_RUN / "scripts/build_assembly_v3.py") == BC.A3_BUILDER_SHA256
    assert sha(BC.ASM3_OUT / "assembly_summary.json") == BC.A3_SUMMARY_SHA256
    assert BC.verify_assembly_v3_outputs()["status"] == "passed"


# ----------------------------------------------------------------------------------------------------------------------
# real outputs
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sample", SAMPLES)
def test_every_file_matches_its_recorded_hash_and_the_unchanged_files_equal_the_base(sample):
    folder = OUT / "catalogue_inputs" / sample
    summary = json.loads((folder / "assembly_summary.json").read_text())
    base = json.loads((BC.IMG_OUT / "catalogue_inputs" / sample / "assembly_summary.json").read_text())
    assert set(summary["output_sha256"]) == set(base["output_sha256"]) and len(summary["output_sha256"]) == 54
    assert {p.name for p in folder.iterdir()} == set(summary["output_sha256"]) | {"assembly_summary.json"}
    for name, expected in summary["output_sha256"].items():
        assert sha(folder / name) == expected
        if name.split("_")[0] in ("X", "ids", "cutouts") or name.startswith("X_core"):
            assert expected == base["output_sha256"][name], name
    assert summary["split_exports_sha256"] == base["split_exports_sha256"]
    assert summary["base_catalogue_inputs"]["output_sha256"] == base["output_sha256"]


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("section", NON_TEST)
@pytest.mark.parametrize("buffer", [0, 1, 5])
def test_train_validation_changes_are_only_the_listed_null_to_one_transitions(labels, sample, section, buffer):
    stem = f"{section}_buffer_{buffer}arcmin"
    base_dir, new_dir = BC.IMG_OUT / "catalogue_inputs" / sample, OUT / "catalogue_inputs" / sample
    old, new = read(base_dir / f"y_{stem}.csv"), read(new_dir / f"y_{stem}.csv")
    ids = read(new_dir / f"ids_{stem}.csv").clump_id
    assert old.clump_id.equals(new.clump_id) and old.clump_id.equals(ids) and list(old.columns) == list(new.columns)
    for cell in A2.CELLS:
        p = f"cell_{cell}__"
        for column in old.columns:
            if column.startswith(p) and column[len(p):] not in (A2.PRESENCE, A2.S3, "eligible_presence"):
                assert old[column].equals(new[column]), column
        moved = old[p + A2.PRESENCE].ne(new[p + A2.PRESENCE])
        assert set(old.clump_id[moved]) == set(ids) & labels["changed"][cell]
        assert old.loc[moved, p + A2.PRESENCE].eq("").all() and new.loc[moved, p + A2.PRESENCE].eq("1").all()
        assert (old[p + A2.S3].ne(new[p + A2.S3]) == moved).all() and new.loc[moved, p + A2.S3].eq("1").all()
        assert (old[p + "eligible_presence"].ne(new[p + "eligible_presence"]) == moved).all()
        assert new.loc[moved, p + "eligible_presence"].eq("True").all()
        assert new[p + A2.PRESENCE].tolist() == labels["v32"][cell].loc[new.clump_id, A2.PRESENCE].tolist()
    old_d, new_d = read(base_dir / f"diagnostics_{stem}.csv"), read(new_dir / f"diagnostics_{stem}.csv")
    assert list(new_d.columns[: len(old_d.columns)]) == list(old_d.columns)
    assert list(new_d.columns[len(old_d.columns):]) == [f"cell_{c}__{k}" for c in A2.CELLS for k in A3.CC_COUNTS]
    for cell in A2.CELLS:
        for column in old_d.columns:
            if column.startswith(f"cell_{cell}__") and not column.endswith(A2.REASON):
                assert old_d[column].equals(new_d[column]), column
        for column in A3.CC_COUNTS:
            assert new_d[f"cell_{cell}__{column}"].tolist() == labels["v32"][cell].loc[new_d.clump_id, column].tolist()


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("stem", [f"{s}_buffer_{b}arcmin" for b in (0, 1, 5) for s in NON_TEST])
def test_rows_shared_with_assembly_v3_are_identical_in_y_diagnostics_and_features(sample, stem):
    new_dir = OUT / "catalogue_inputs" / sample
    ids_s, ids_a = read(new_dir / f"ids_{stem}.csv").clump_id, read(BC.ASM3_OUT / f"ids_{stem}.csv").clump_id
    common = ids_s[ids_s.isin(set(ids_a))].tolist()
    assert len(common) >= 0.99 * len(ids_s)           # B and C add a few new rows under the image footprint
    for prefix in ("y", "diagnostics"):
        s = A2.keyed(read(new_dir / f"{prefix}_{stem}.csv"), stem)
        a = A2.keyed(read(BC.ASM3_OUT / f"{prefix}_{stem}.csv"), stem)
        assert list(s.columns) == list(a.columns) and s.loc[common].equals(a.loc[common])


@pytest.mark.parametrize("sample", SAMPLES)
def test_summary_counts_equal_the_files_and_withhold_test_counts(sample):
    folder = OUT / "catalogue_inputs" / sample
    summary = json.loads((folder / "assembly_summary.json").read_text())
    for stem, entry in summary["rows_by_partition"].items():
        if stem.startswith("test_"):
            assert set(entry) == {"rows", "test_label_counts"}
            continue
        y = read(folder / f"y_{stem}.csv")
        for cell in A2.CELLS:
            p = f"cell_{cell}__"
            v = entry["targets"][f"cell_{cell}_presence"]["v3_2"]
            assert (v["one"], v["zero"], v["null"]) == (int(y[p + A2.PRESENCE].eq("1").sum()), int(y[p + A2.PRESENCE].eq("0").sum()),
                                                         int(y[p + A2.PRESENCE].eq("").sum()))
            assert v["eligible"] == int(y[p + "eligible_presence"].eq("True").sum())
            assert entry["targets"][f"cell_{cell}_binary_class"]["eligible"] == int(y[p + "eligible_binary_class"].eq("True").sum())
            gained = entry["presence_changes"][cell]["presence_null_to_1"]
            assert v["eligible"] - entry["targets"][f"cell_{cell}_presence"]["v3_1"]["eligible"] == gained


def test_membership_reports_are_train_validation_only_and_consistent():
    table = pd.read_csv(OUT / "transition_clumps_in_image_samples_train_validation.csv")
    reasons = pd.read_csv(OUT / "transition_clumps_not_in_image_samples_train_validation.csv")
    assert set(table.partition) == set(NON_TEST) and set(reasons.partition) <= set(NON_TEST)
    assert (table.in_image_sample + table.not_in_image_sample == table.transition_clumps_in_partition_by_centre_rule).all()
    assert (table.gain_presence_eligibility == table.in_image_sample).all()
    assert (table.presence_eligible_v3_2 - table.presence_eligible_v3_1 == table.gain_presence_eligibility).all()
    assert (table.presence_null_v3_1 - table.presence_null_v3_2 == table.gain_presence_eligibility).all()
    grouped = reasons.groupby(["cell", "sample", "buffer_arcmin", "partition"]).n.sum()
    for _, row in table[table.not_in_image_sample > 0].iterrows():
        assert grouped[(row.cell, row["sample"], row.buffer_arcmin, row.partition)] == row.not_in_image_sample
    assert reasons.n.sum() == table.not_in_image_sample.sum()


def test_transition_clumps_in_the_partition_sections_do_not_exceed_the_v3_2_totals(labels):
    table = pd.read_csv(OUT / "transition_clumps_in_image_samples_train_validation.csv")
    for cell, changed in labels["changed"].items():
        per_partition = table[(table.cell == cell) & (table.buffer_arcmin == 0) & (table["sample"] == "C")]
        assert per_partition.transition_clumps_in_partition_by_centre_rule.sum() <= len(changed)


def test_shared_cohort_reports_reproduce_the_published_membership_and_add_only_presence_positives():
    impact = pd.read_csv(OUT / "shared_cohort_impact_train_validation.csv")
    assert set(impact.partition) == set(NON_TEST) and set(impact["sample"]) == {"B", "A"}
    assert (impact.shared_removed == 0).all()
    assert (impact[impact.task != "presence"].shared_added == 0).all()
    pres = impact[impact.task == "presence"]
    assert (pres.shared_v3_2 - pres.shared_v3_1 == pres.shared_added).all() and (pres.shared_added > 0).all()
    assert (pres.shared_positives_v3_2 - pres.shared_positives_v3_1 == pres.shared_added).all()
    published = pd.read_csv(SC.CATRERUN / "outputs/shared_sets/membership.csv", dtype=str)
    new = pd.read_csv(OUT / "shared_membership_v3_2.csv", dtype=str)
    assert list(new.columns) == list(published.columns) and set(new.partition) == set(NON_TEST)
    for (sample, task, partition), group in published.groupby(["sample", "task", "partition"], sort=False):
        mine = new[(new["sample"] == sample) & (new.task == task) & (new.partition == partition)].clump_id.tolist()
        old = group.clump_id.tolist()
        if task == "presence":
            assert set(old) <= set(mine) and [c for c in mine if c in set(old)] == old
        else:
            assert mine == old
    assert len(new) == len(published) + int(pres.shared_added.sum())
    funnel = pd.read_csv(OUT / "shared_cohort_transition_funnel_train_validation.csv")
    assert (funnel.enter_shared_presence_cohort == pres.set_index(["sample", "partition"]).loc[
        list(zip(funnel["sample"], funnel.partition))].shared_added.to_numpy()).all()


def test_scripts_do_not_name_or_read_the_held_out_partition_in_the_reports():
    cohort = (BC.RUN / "scripts/shared_cohort_impact.py").read_text()
    assert '"test"' not in cohort and "'test'" not in cohort and "allow_test" not in cohort
    master = BC.read_master_non_test([])
    assert set(master.spatial_section) == set(NON_TEST)
    assert len(master) > 14000


def test_builder_prints_only_a_status_line():
    source = (BC.RUN / "scripts/build_catalogue_inputs_v3_2.py").read_text()
    prints = [l.strip() for l in source.splitlines() if l.strip().startswith("print(")]
    assert len(prints) == 2 and all("status" in l for l in prints)


def test_test_files_exist_and_were_only_hashed():
    for sample in SAMPLES:
        summary = json.loads((OUT / "catalogue_inputs" / sample / "assembly_summary.json").read_text())
        for b in (0, 1, 5):
            for prefix in ("y", "diagnostics", "X", "X_core", "ids", "cutouts"):
                name = f"{prefix}_test_buffer_{b}arcmin.csv"
                assert sha(OUT / "catalogue_inputs" / sample / name) == summary["output_sha256"][name]


def test_rebuilding_in_a_fresh_directory_reproduces_every_output_byte(tmp_path):
    fresh = tmp_path / "outputs"
    summary = BC.assemble(fresh)
    published = json.loads((OUT / "build_summary.json").read_text())
    assert summary == published
    for path in sorted(fresh.rglob("*")):
        if path.is_file():
            assert path.read_bytes() == (OUT / path.relative_to(fresh)).read_bytes(), path.relative_to(fresh)
    # the cohort report on the fresh build reproduces the published report files
    result = SC.run(fresh)
    for name, digest in result["files_sha256"].items():
        assert digest == sha(OUT / name), name
