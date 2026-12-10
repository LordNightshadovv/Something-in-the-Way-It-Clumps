"""The notebook's neural cells on the numpy stand-in for torch (plumbing; the same checks run against real torch in `real_torch/`)."""
import pytest

import mlp_checks as C
import nbtools
import standin_torch as S


@pytest.fixture()
def torch_standin():
    torch = S.install()
    yield torch
    S.uninstall()


@pytest.fixture()
def ns(real_notebook, torch_standin, tmp_path):
    return C.make_ns(real_notebook, torch_standin, tmp_path)


def test_mean_class_target_is_centred_and_prediction_adds_the_offset_back(ns, torch_standin):
    C.check_mean_class_target_is_centred_and_prediction_adds_the_offset_back(ns, torch_standin)


def test_the_offset_uses_training_labels_only(ns, torch_standin):
    C.check_the_offset_uses_training_labels_only(ns, torch_standin)


def test_binary_class_uses_bce_with_logits_and_returns_probabilities(ns, torch_standin):
    C.check_binary_class_uses_bce_with_logits_and_returns_probabilities(ns, torch_standin)


def test_patience_stops_six_epochs_after_the_best_and_max_epoch_warns(ns, torch_standin):
    C.check_patience_stops_six_epochs_after_the_best_and_max_epoch_warns(ns, torch_standin)


def test_epoch_permutation_seeding_and_determinism(ns, torch_standin, monkeypatch):
    C.check_epoch_permutation_seeding_and_determinism(ns, torch_standin, monkeypatch)


def test_checkpoint_is_the_best_epoch_not_the_last(ns, torch_standin):
    C.check_checkpoint_is_the_best_epoch_not_the_last(ns, torch_standin)


def test_hyperparameters_are_the_presence_values(real_notebook):
    assert nbtools.constant(real_notebook, "MLP") == dict(hidden=16, lr=0.001, weight_decay=0.0001, batch_size=256, max_epochs=50, patience=6, min_delta=1e-6)
    assert nbtools.constant(real_notebook, "SEEDS") == [42, 17, 103]
    assert nbtools.constant(real_notebook, "BOOTSTRAP") == dict(draws=2000, seed=42)
