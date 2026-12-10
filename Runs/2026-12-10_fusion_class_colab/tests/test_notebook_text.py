"""The committed notebook: generated from the committed bundle, pinned hash, required statements, presence parity of the shared code, gates before fits."""
import ast
import json
import re
import zipfile
from pathlib import Path

import nbformat
import pytest

import build_inputs as BI
import build_notebook as BN
import nbtools
from conftest import RUN, ROOT

BUNDLE = RUN / BI.BUNDLE_NAME
PRESENCE_BUILD = ROOT / "Runs/2026-12-06_fusion_colab/scripts/build_notebook.py"


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def test_committed_notebook_is_what_the_generator_produces_from_the_committed_bundle(real_notebook):
    fresh = json.loads(nbformat.writes(BN.make_notebook(BUNDLE)))
    assert [(c["cell_type"], nbtools.source(c)) for c in fresh["cells"]] == [(c["cell_type"], nbtools.source(c)) for c in real_notebook["cells"]]
    assert fresh["metadata"] == real_notebook["metadata"]
    nbformat.validate(nbformat.reads(json.dumps(real_notebook), as_version=4))
    assert all(c.get("outputs", []) == [] and c.get("execution_count") is None for c in real_notebook["cells"] if c["cell_type"] == "code"), "the notebook must be committed unexecuted"


def test_the_notebook_pins_the_sha256_of_the_embedded_bundle(real_notebook):
    setup = next(s for s in nbtools.code_cells(real_notebook) if "Wrong companion archive" in s)
    digest = re.search(r"[0-9a-f]{64}", setup).group(0)
    assert digest == BI.sha256_file(BUNDLE) == json.loads((RUN / "bundle_receipt.json").read_text())["bundle_sha256"]
    form = nbtools.code_cells(real_notebook)[0]
    assert form.startswith("#@title") and "week11_fusion_class_inputs.zip" in form
    import base64

    payload = "".join(re.findall(r"'([A-Za-z0-9+/=]+)'", form.split("embedded_bundle = (", 1)[1].split("\n)", 1)[0]))
    assert base64.b64decode(payload) == BUNDLE.read_bytes()


def test_expected_values_in_the_notebook_are_the_stated_reference_values(real_notebook):
    exp = nbtools.constant(real_notebook, "EXPECTED")
    assert exp == BN.REAL_EXPECTED
    assert (exp["embedding_rows"], exp["embedding_dim"]) == (12111, 7680)
    assert exp["binary_class"]["image_log_loss"] == 0.5433366527 and exp["binary_class"]["catalogue_log_loss"] == 0.5615314993
    assert exp["mean_class"]["image_rmse"] == 0.4136974884 and exp["mean_class"]["catalogue_rmse"] == 0.4186219009 and exp["mean_class"]["catalogue_mae"] == 0.3801351908
    assert (exp["binary_class"]["grid_index"], exp["mean_class"]["grid_index"]) == (15, 17)
    assert (exp["binary_class"]["lambda"], exp["mean_class"]["lambda"]) == (3.16227766, 31.6227766)
    assert (exp["binary_class"]["n_train"], exp["binary_class"]["n_validation"], exp["mean_class"]["n_train"], exp["mean_class"]["n_validation"]) == (2199, 436, 2199, 436)


def test_intro_states_the_scope_caveats_and_the_one_deviation(real_notebook):
    intro = nbtools.markdown_cells(real_notebook)[0].lower()
    for phrase in ("validation only", "exploratory", "no held-out partition is accessed", "already chose the penalties", "also select the neural checkpoints",
                   "different rounds", "round-3", "round-2", "lgbm_frozen", "centred", "binary class", "mean class", "20261206t100444685357z/frozen_fusion.npz",
                   "fusion_class_runs", "not like-for-like", "2,199", "436"):
        assert phrase in intro, phrase
    sec4 = next(m for m in nbtools.markdown_cells(real_notebook) if m.startswith("## 4."))
    assert "training-mean-centred target" in sec4 and "9 batches" in sec4 and "maximum, 50" in sec4


def test_all_code_cells_parse_for_python_3_9_and_use_no_gpu_only_calls(real_notebook):
    for src in nbtools.code_cells(real_notebook):
        ast.parse(src, feature_version=(3, 9))
    body = "\n".join(nbtools.code_cells(real_notebook)[1:])
    assert ".cuda(" not in body and "cuda:0" not in body


def test_no_model_is_fitted_before_the_gates_cell(real_notebook):
    cells = real_notebook["cells"]
    gate = nbtools.cell_containing(real_notebook, "embedding_sha = sha256(embedding_path)")
    first_fit = min(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "fit_linear(t," in nbtools.source(c))
    assert gate < first_fit
    for c in cells[:gate + 1]:
        if c["cell_type"] == "code":
            s = nbtools.source(c)
            assert ".fit(" not in s.replace("def fit_linear", "") and "train_mlp(" not in s and "optimizer.step" not in s
    gate_src = nbtools.source(cells[gate])
    for needle in ("assert", "EXPECTED[t][\"n_train\"]", "image_log_loss", "catalogue_log_loss", "image_rmse", "catalogue_rmse", "atol=1e-5", "atol=1e-6", "joined.partition == joined.embed_partition"):
        assert needle in gate_src, needle


def test_shared_code_is_the_presence_code():
    """Snippets that must be identical to the presence fusion notebook (whitespace-insensitive)."""
    presence = squash(PRESENCE_BUILD.read_text())
    mine = squash("\n".join(nbtools.code_cells(nbtools.load())))
    for snippet in ("np.sign(raw[k])*np.log1p(np.abs(raw[k]))", "median=logged.iloc[tr].median()", "assertmedian.notna().all()", "filled=logged.fillna(median)", "center=filled.iloc[tr].mean()",
                    "scale=filled.iloc[tr].std(ddof=0).replace(0,1)", "raw=joined[features].astype(float).replace([np.inf,-np.inf],np.nan)", "forkinfeatures[:12]",
                    "np.random.default_rng(seed+epoch).permutation(len(tr))", "optimizer.zero_grad(set_to_none=True)", "loss.backward()", "optimizer.step()",
                    "model.load_state_dict(best_state)", "torch.save(best_state,", "best_state=copy.deepcopy(model.state_dict())", "model.train()", "model.eval()",
                    "ifnotnp.isfinite(val):", "random.seed(seed)", "np.random.seed(seed)", "torch.manual_seed(seed)", "torch.cuda.manual_seed_all(seed)",
                    "assertnp.isfinite(cat).all()andnp.isfinite(image).all()", "np.quantile("):
        assert snippet in presence, f"presence no longer contains {snippet!r}"
        assert snippet in mine, f"{snippet!r} missing from the class notebook"
    assert "[.025,.975]" in presence and "[0.025,0.975]" in mine          # the same 95% quantiles (black writes .025 as 0.025)
    assert "weight_decay=.0001" in presence and nbtools.constant(nbtools.load(), "MLP")["weight_decay"] == 0.0001


def test_outputs_go_to_a_new_timestamped_local_folder_with_one_subfolder_per_task(real_notebook):
    setup = next(s for s in nbtools.code_cells(real_notebook) if "Wrong companion archive" in s)
    assert "Path('/content/fusion_class_runs')" in setup.replace('"', "'") and "%Y%m%dT%H%M%S%fZ" in setup and "run_dir.mkdir(parents=True)" in setup
    assert "TASKS = [" in setup and "binary_class" in setup and "mean_class" in setup
    assert "google.colab" not in setup, "the setup cell no longer touches Colab (no Drive mount)"


def test_the_notebook_never_uses_google_drive(real_notebook):
    for c in real_notebook["cells"]:
        text = nbtools.source(c)
        for forbidden in ("drive.mount", "MyDrive", "/content/drive", "google.colab import drive", "google.colab.drive"):
            assert forbidden not in text, (forbidden, text[:80])
        if not text.startswith("#@title"):                                    # (the base64 payload could contain any letters)
            assert not re.search(r"drive", text, re.IGNORECASE), text[:80]


def test_the_frozen_embedding_comes_from_a_file_picker_by_default_with_a_path_option(real_notebook):
    assert nbtools.constant(real_notebook, "EMBEDDING_SOURCE") == "upload"
    assert isinstance(nbtools.constant(real_notebook, "EMBEDDING_PATH"), str)
    i = nbtools.cell_containing(real_notebook, "EMBEDDING_SOURCE = ")
    src = nbtools.source(real_notebook["cells"][i])
    for needle in ("files.upload()", "del uploaded", "embedding_path.write_bytes(", "len(upload_names) != 1", ".endswith(\".npz\")", "already on the session disk; skipping the upload",
                   "== expected_embedding_sha", 'elif EMBEDDING_SOURCE == "path":', "UPLOAD ONE FILE: frozen_fusion.npz (373 MB)", "On the Mac:", "Choose files"):
        assert needle in src, needle
    assert src.index("UPLOAD ONE FILE") < src.index("files.upload()"), "the instructions are printed before the picker opens"
    assert 'UPLOAD_TARGET = Path("/content/' in src
    # the picker is the only upload, the zip download is the last cell and the only download
    body = "\n".join(nbtools.code_cells(real_notebook)[1:])
    assert body.count("files.upload()") == 1 and body.count("files.download(") == 1
    assert nbtools.source(real_notebook["cells"][-1]).count("files.download(") == 1 and real_notebook["cells"][-1]["cell_type"] == "code"
    # picker cell: after the bundle is restored, before the gates cell; the SHA-256 gate itself is unchanged
    gate = nbtools.cell_containing(real_notebook, "embedding_sha = sha256(embedding_path)")
    assert nbtools.cell_containing(real_notebook, "Wrong companion archive") < i < gate
    assert squash('assert (embedding_sha == provenance["embedding_sha256"]), "Unexpected frozen embedding file"') in squash(nbtools.source(real_notebook["cells"][gate]))


def test_the_mac_location_printed_before_the_picker_is_where_the_embedding_is(real_notebook):
    printed = nbtools.constant(real_notebook, "EMBEDDING_ON_MAC")
    assert printed == BN.EMBEDDING_ON_MAC and printed.endswith("frozen_fusion.npz") and not printed.startswith("/Users")
    real = BI.SOURCES["embedding"]
    assert printed.endswith("Astro x AI/" + real.relative_to(ROOT).as_posix())
    if ROOT.is_relative_to(Path.home()):
        assert Path(printed).expanduser() == real
    assert printed in nbtools.markdown_cells(real_notebook)[0]


def test_every_absolute_path_in_the_notebook_is_a_local_content_path(real_notebook):
    for src in nbtools.code_cells(real_notebook):
        if src.startswith("#@title"):
            continue
        tree = ast.parse(src)
        pieces = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}          # f-string pieces ('/' between two names) are not paths
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in pieces and node.value.startswith("/") and len(node.value) > 1 and not re.search(r"\s", node.value):
                assert node.value.startswith("/content/"), node.value
            if isinstance(node, ast.JoinedStr) and isinstance(node.values[0], ast.Constant) and node.values[0].value.startswith("/"):                 # f"/content/..." (the zip path)
                assert node.values[0].value.startswith("/content/"), node.values[0].value
    last = nbtools.source(real_notebook["cells"][-1])
    assert 'f"/content/fusion_class_outputs_{run_dir.name}.zip"' in last and "zipfile.ZIP_DEFLATED" in last


def test_bundle_zip_is_what_the_notebook_extracts():
    with zipfile.ZipFile(BUNDLE) as z:
        assert sorted(z.namelist()) == sorted(["class_rows.csv", "head_binary_class.npz", "head_mean_class.npz", "receipt.json", "provenance.json"])
