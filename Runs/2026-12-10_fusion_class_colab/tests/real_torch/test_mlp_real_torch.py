"""The notebook's neural cells against REAL PyTorch.  Run in an environment that has torch + numpy + pytest (no pandas / scikit-learn needed):

    cd Runs/2026-12-10_fusion_class_colab
    /Users/vold/opt/anaconda3/envs/logos/bin/python -m pytest --noconftest -p no:cacheprovider tests/real_torch -q

Skipped (not failed) where torch is missing or is the numpy stand-in.  Synthetic arrays only; nothing here touches project data.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if getattr(torch, "STANDIN", False):
    pytest.skip("torch is the numpy stand-in", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlp_checks as C  # noqa: E402
import nbtools  # noqa: E402


@pytest.fixture()
def ns(tmp_path):
    return C.make_ns(nbtools.load(), torch, tmp_path)


def test_real_torch_version_is_reported():
    print("torch", torch.__version__)
    assert torch.__version__


def test_mean_class_target_is_centred_and_prediction_adds_the_offset_back(ns):
    C.check_mean_class_target_is_centred_and_prediction_adds_the_offset_back(ns, torch)


def test_the_offset_uses_training_labels_only(ns):
    C.check_the_offset_uses_training_labels_only(ns, torch)


def test_binary_class_uses_bce_with_logits_and_returns_probabilities(ns):
    C.check_binary_class_uses_bce_with_logits_and_returns_probabilities(ns, torch)


def test_patience_stops_six_epochs_after_the_best_and_max_epoch_warns(ns):
    C.check_patience_stops_six_epochs_after_the_best_and_max_epoch_warns(ns, torch)


def test_epoch_permutation_seeding_and_determinism(ns, monkeypatch):
    C.check_epoch_permutation_seeding_and_determinism(ns, torch, monkeypatch)


def test_checkpoint_is_the_best_epoch_not_the_last(ns):
    C.check_checkpoint_is_the_best_epoch_not_the_last(ns, torch)


def test_hyperparameters_are_the_presence_values():
    nb = nbtools.load()
    assert nbtools.constant(nb, "MLP") == dict(hidden=16, lr=0.001, weight_decay=0.0001, batch_size=256, max_epochs=50, patience=6, min_delta=1e-6)


def test_the_network_has_the_presence_architecture(ns):
    ns["MLP"]["max_epochs"] = 1
    C.run(ns, torch, "binary_class", max_epochs=1)
    state = torch.load(ns["out"]["binary_class"] / "image_mlp_seed42.pt")
    assert list(state) == ["0.weight", "0.bias", "2.weight", "2.bias"]
    d = ns["X"].shape[1]
    assert tuple(state["0.weight"].shape) == (16, d) and tuple(state["2.weight"].shape) == (1, 16)
