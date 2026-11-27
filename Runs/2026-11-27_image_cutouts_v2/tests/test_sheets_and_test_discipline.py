"""Sheet selection (pure function), and the test-partition discipline of this run's code and outputs."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cutouts_v2_lib as C
import make_sheets_v2 as MS

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def synthetic_candidates(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    cid = 1
    for split, lo, hi, n in (("train", 17.0, 47.0, 4000), ("validation", 10.0, 17.0, 1500)):
        for _ in range(n):
            rows.append((cid, split, rng.uniform(lo, hi), rng.choice(["presence0", "binary0", "binary1", "unlabelled"],
                                                                      p=[.6, .13, .09, .18])))
            cid += 1
    return pd.DataFrame(rows, columns=["clump_id", "split", "pmw_glon_deg", "label_group"])


def test_representative_selection_counts_strata_and_determinism():
    cand = synthetic_candidates()
    a = MS.select_representative(cand)
    b = MS.select_representative(cand)
    assert a.equals(b)
    assert len(a) == 100 and a.clump_id.is_unique
    assert set(a.label_group) == {"presence0", "binary0", "binary1"}
    cells = a.groupby(["split", "lon_bin", "label_group"]).size()
    assert len(cells) == 18 and cells.min() == 5 and cells.max() == 6 and (cells == 6).sum() == 10
    assert set(a.split) == {"train", "validation"}
    m = a.merge(cand, on="clump_id")
    assert (m.label_group_x == m.label_group_y).all() and (m.pmw_glon_deg < 47).all()


def test_selection_changes_with_seed():
    cand = synthetic_candidates()
    assert not MS.select_representative(cand, seed=1).clump_id.equals(MS.select_representative(cand, seed=2).clump_id)


def test_sheet_seed_is_the_requested_one():
    assert C.SEED_SHEETS == 20261127


def test_sheet_key_and_flag_lists_hold_only_train_and_validation(out_dir):
    key = pd.read_csv(out_dir / "sheets" / "KEY_unblinded.csv")
    assert (key.pmw_glon_deg < 47.0).all() and set(key.section) <= {"train", "validation"}
    assert key.clump_id.is_unique
    assert (key.sheet_set == "rep").sum() == 100
    man = pd.read_csv(out_dir / "cutout_manifest.csv").set_index("clump_id")
    assert (man.loc[key.clump_id, "section"] != "test").all()


def test_no_script_reads_a_test_label_file_for_analysis():
    """Only the assembly writer path (catalogue_assembly / build_catalogue_inputs) may mention y_test; no script opens
    a test y_ file by name, and the loader refuses the test partition."""
    allowed = {"catalogue_assembly.py", "build_catalogue_inputs.py"}
    pat = re.compile(r"y_test|y_\{?part\}?|test_buffer.*y_")
    for p in SCRIPTS.glob("*.py"):
        text = p.read_text()
        if p.name in allowed:
            continue
        for m in re.finditer(r"""(read_csv|open)\([^)]*y_test""", text):
            pytest.fail(f"{p.name} opens a test y_ file: {m.group(0)}")
    # model_input_v2 refuses the test partition unless explicitly allowed
    import model_input_v2 as MI
    with pytest.raises(MI.TestPartitionLocked):
        MI.load_inputs("A", 0, "test")


def test_normalization_script_reads_only_the_training_export():
    text = (SCRIPTS / "fit_normalization.py").read_text()
    assert 'f"train_buffer_{b}arcmin.csv"' in text
    assert "validation_buffer" not in text and "test_buffer" not in text


def test_determinism_check_passed(out_dir):
    import json
    r = json.loads((out_dir / "determinism_check.json").read_text())
    assert r["passed"] and r["n_rebuilt"] == 200 and r["fits_bit_identical"] == 200 and r["manifest_rows_identical"] == 200
    assert r["sections_of_rebuilt_clumps"].get("test", 0) > 0


def test_all_scripts_parse_and_disable_bytecode():
    for p in SCRIPTS.glob("*.py"):
        ast.parse(p.read_text())
        assert "sys.dont_write_bytecode = True" in p.read_text()
