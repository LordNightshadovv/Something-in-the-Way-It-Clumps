"""Optional P1 sensitivity mode: exclude presence==0 clumps with N_classified==0 (and, separately, N_eligible_non_excess==0)."""
import numpy as np
import pandas as pd
import pytest

import tfc_cohort as K
import tfc_common as C


def toy():
    return pd.DataFrame({
        "clump_id": list("abcdefgh"), "y": [0, 0, 0, 0, 1, 1, 0, 1],
        "N_classified": [0, 0, 3, 2, 0, 4, 1, 2],
        "N_eligible_non_excess": [0, 2, 0, 1, 0, 0, 0, 3],
    })


def test_masks_hit_only_zero_labelled_clumps_with_an_empty_evidence_base():
    f = toy()
    nc = K.p1_exclusion_mask(f, "n_classified")
    ne = K.p1_exclusion_mask(f, "n_eligible_non_excess")
    assert f.clump_id[nc].tolist() == ["a", "b"]                 # y=0 and N_classified==0 (the y=1 row 'e' is kept)
    assert f.clump_id[ne].tolist() == ["a", "c", "g"]
    assert not K.p1_exclusion_mask(f, "none").any()


def test_apply_keeps_everything_else_and_resets_the_index():
    f = toy()
    out = K.apply_p1(f, "n_classified")
    assert out.clump_id.tolist() == ["c", "d", "e", "f", "g", "h"] and out.index.tolist() == list(range(6))
    assert K.apply_p1(f, "none") is f
    assert K.apply_p1(f, "n_eligible_non_excess").y.sum() == 3


def test_counts():
    c = K.p1_counts(toy())
    assert c["excluded_n_classified"] == 2 and c["excluded_n_eligible_non_excess"] == 3
    assert c["rate_before"] == pytest.approx(3 / 8) and c["rate_after_n_classified"] == pytest.approx(3 / 6)
    assert c["excluded_n_classified_share_of_negatives"] == pytest.approx(2 / 5)


def test_errors():
    with pytest.raises(ValueError):
        K.p1_exclusion_mask(toy(), "bogus")
    with pytest.raises(ValueError):
        K.p1_exclusion_mask(toy(), "n_classified", task="binary_class")
    with pytest.raises(KeyError):
        K.p1_exclusion_mask(toy().drop(columns="N_classified"), "n_classified")
    bad = toy()
    bad.loc[0, "N_classified"] = np.nan
    with pytest.raises(ValueError):
        K.p1_exclusion_mask(bad, "n_classified")


def test_real_bundle_counts_on_train_and_validation():
    """Row counts recorded by 00_audit_inputs.py (train / validation only), shared cohorts B and A."""
    expected = {("B", "train"): (562, 623), ("B", "validation"): (131, 143),
                ("A", "train"): (558, 618), ("A", "validation"): (126, 137)}
    for (sample, part), (n_cls, n_elig) in expected.items():
        f = K.shared_frame(sample, "presence", part)
        assert K.p1_exclusion_mask(f, "n_classified").sum() == n_cls
        assert K.p1_exclusion_mask(f, "n_eligible_non_excess").sum() == n_elig
        assert len(K.shared_frame(sample, "presence", part, p1_mode="n_classified")) == len(f) - n_cls
        # the mode only ever removes rows labelled 0
        removed = f[K.p1_exclusion_mask(f, "n_classified")]
        assert (removed.y == 0).all() and (removed.N_classified == 0).all()
    ids = pd.concat([K.load_bundle_frame("presence", p).clump_id for p in C.PARTITIONS])
    assert ids.is_unique
