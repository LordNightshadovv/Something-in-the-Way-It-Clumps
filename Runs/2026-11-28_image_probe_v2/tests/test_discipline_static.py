"""Test discipline: static scan of every script and test, and the guards of the data access layer.

Mirrors ``test_scripts_do_not_unlock_or_open_test_files`` of image_probe_v1.  The forbidden fragments are built by concatenation so
that this file does not contain them either.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import v2_data as D

RUN = Path(__file__).resolve().parents[1]
HELD = "te" + "st"


def _files():
    fs = sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py")) + sorted((RUN / "tests_gpu").glob("*.py"))
    assert len(fs) >= 20
    return fs


def test_scripts_do_not_unlock_or_open_test_files():
    for p in _files():
        t = p.read_text()
        assert re.search(r"allow_" + HELD + r"\s*=\s*True", t) is None, p
        assert ("allow_" + HELD) not in t, p                                 # the keyword is not used at all
        for frag in ("y_" + HELD, "ids_" + HELD, HELD + "_buffer", "X_" + HELD, "cutouts_" + HELD, "labels_" + HELD):
            assert frag not in t, (p, frag)
        assert re.search("diagnostics_" + "(train|validation|" + HELD + ")", t) is None, p
        assert re.search(r"load_inputs\([^)]*[\"']" + HELD + "[\"']", t) is None, p
        assert re.search(r"[\"']" + HELD + r"[\"']", t) is None or p.name in ("synth.py", "conftest.py"), p      # the section name as a literal only in the synthetic builder


def test_only_train_and_validation_are_ever_named_as_partitions():
    assert D.PARTS == ("train", "validation")
    src = D.DataSource()
    for part in (HELD, "all", "", "Train"):
        with pytest.raises(D.PartitionLocked):
            D.guard_part(part)
        for fn in (src.ids_path, src.y_path, src.split_path):
            with pytest.raises(D.PartitionLocked):
                fn("B", 0, part)
    for part in D.PARTS:
        assert D.guard_part(part) == part
        assert src.ids_path("B", 0, part).name == f"ids_{part}_buffer_0arcmin.csv"


def test_loader_style_row_lookup_refuses_a_held_out_partition():
    with pytest.raises(D.PartitionLocked):
        D.load_ids_rows(D.DataSource(), "B", 0, HELD)


def test_files_that_span_all_sections_are_filtered_at_read_time(tmp_path):
    n = 3000
    df = pd.DataFrame({"clump_id": np.arange(n), "section": np.array(["train", "validation", HELD] * (n // 3)), "x": np.arange(n)})
    df.to_csv(tmp_path / "t.csv", index=False)
    got = D.read_nontest(tmp_path / "t.csv", ["clump_id", "x"], chunksize=250)
    assert set(got.section) == {"train", "validation"} and len(got) == 2000
    assert not got.clump_id.isin(df.clump_id[df.section == HELD]).any()


def test_real_dry_run_manifest_and_dataset_show_no_held_out_clump():
    man = json.loads((RUN / "outputs/export_dry_run/export_manifest.json").read_text())
    td = man["test_discipline"]
    assert td["partitions_opened"] == ["train", "validation"] and td["n_clumps_l_ge_47_in_export"] == 0 and td["max_glon_deg_over_export"] < 47.0
    for s in man["samples"]:
        assert s["max_glon_deg"] < 47.0 and s["n_clumps_l_ge_47"] == 0
        for p, r in s["loader_parity_v1"].items():
            assert p in ("train", "validation") and r["X_bitwise_equal_to_original_loader"] and r["ids_equal"] and r["rows_equal"]
    for b, sample in ((0, "B"), (0, "A"), (1, "B"), (5, "B")):
        ix = pd.read_csv(RUN / f"outputs/export_dry_run/b{b}/{sample}_index.csv")
        assert set(ix.partition) == {"train", "validation"} and (ix.pmw_glon_deg < 47.0).all() and ix.clump_id.is_unique
