"""Structure of the generated notebook and companion archive (no execution, no torch)."""
import hashlib
import json
import re
import zipfile

import pytest

from conftest import PACKAGE

nbformat = pytest.importorskip("nbformat")
NOTEBOOK = PACKAGE / "Fusion_heldout_inference.ipynb"
ARCHIVE = PACKAGE / "fusion_test_inputs.zip"


@pytest.fixture(scope="module")
def cells():
    return nbformat.read(NOTEBOOK, as_version=4).cells


def inference_cells(cells):
    """Code cells between the 'Load the frozen inference code' heading and the next heading."""
    start = next(i for i, c in enumerate(cells) if c.source.startswith("## 2. Load the frozen inference code"))
    out = []
    for c in cells[start + 1 :]:
        if c.cell_type != "code":
            break
        out.append(c.source)
    return out


def test_inference_is_embedded_verbatim(cells):
    assert "".join(inference_cells(cells)) == (PACKAGE / "scripts/inference.py").read_text()


def test_output_root_is_never_reassigned(cells):
    others = [c.source for c in cells if c.cell_type == "code" and c.source not in inference_cells(cells)]
    for source in others:
        assert not re.search(r"^\s*(O|ROOT|root)\s*=[^=]", source, flags=re.M), source
    # sub-folders are passed to report(); the validation gate resets its flag first
    gate = next(s for s in others if "validation_gate_passed=False" in s)
    assert gate.lstrip().startswith("validation_gate_passed=False")
    assert "report(task,r,p,'validation',VAL_DIR)" in gate
    test = next(s for s in others if "if RUN_TEST:" in s)
    assert "report(task,r,p,'test',TEST_DIR)" in test


def test_notebook_pins_the_current_archive(cells):
    if not ARCHIVE.exists():
        pytest.skip("companion archive not built")
    pinned = re.search(r"expected_archive = '([0-9a-f]{64})'", next(c.source for c in cells if "expected_archive" in c.source))
    h = hashlib.sha256()
    with open(ARCHIVE, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    assert pinned.group(1) == h.hexdigest()


def test_every_archive_member_is_in_the_manifest_and_verifies():
    if not ARCHIVE.exists():
        pytest.skip("companion archive not built")
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert set(z.namelist()) - {"manifest.json"} == set(manifest)
        for name, digest in manifest.items():
            h = hashlib.sha256()
            with z.open(name) as f:
                for chunk in iter(lambda: f.read(4 << 20), b""):
                    h.update(chunk)
            assert h.hexdigest() == digest, name
