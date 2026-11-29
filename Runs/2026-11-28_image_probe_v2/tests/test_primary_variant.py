"""The primary background variant of image probe v2 (2026-11-29): ``allsub`` is the primary variant, ``v1`` and ``nosub`` stay as
comparisons.  The config key is resolved in ONE place and fails closed; the plan, the README and the provenance say so.  The aggregation
and the fit sidecars are tested on the synthetic pipeline in ``test_pipeline_synthetic.py``.
"""
import json
import re
from pathlib import Path

import pytest

import run_all as RA
import v2_labels as LB
import v2_lib as V
import v2_norm as N

RUN = Path(__file__).resolve().parents[1]
SESSION = "0e292da3-fc25-47b4-8541-9c6bec4d61b9"


def cfg_of(**tiers):
    return {"primary_variant": "allsub", "tiers": tiers}


GOOD = cfg_of(core={"variants": ["v1", "allsub", "nosub"], "control_variants": ["v1", "allsub", "nosub"]},
              ln_ablation={"variants": ["v1", "allsub"]}, buffer={"variants": ["allsub", "nosub"]}, empty={"samples": ["B"]})


# ------------------------------------------------------------------------------------------------ the config and the resolver
def test_the_config_makes_allsub_primary_and_keeps_v1_and_nosub():
    cfg = json.loads((RUN / "configs/rerun_config.json").read_text())
    assert cfg["primary_variant"] == "allsub" == LB.resolve_primary_variant(cfg) == LB.resolve_primary_variant()
    assert LB.comparison_variants("allsub") == ("v1", "nosub") and RA.DECIDED_PRIMARY == "allsub"
    assert "primary_variant" in cfg["_comment"] and cfg["_primary_variant_comment"].count("2026-11-29") == 1
    specs = V.enumerate_specs(cfg)
    assert len(specs) == 540 and len(V.extraction_jobs(specs)) == 44                       # nothing was removed or added
    for v in ("v1", "allsub", "nosub"):
        assert any(s.variant == v and s.family == "cnn" for s in specs), v               # all three variants stay in the run
        assert any(s.variant == v and s.family == "control" for s in specs), v
    for name, t in cfg["tiers"].items():                                                   # the primary variant is in every tier that has variants
        for key in LB.VARIANT_KEYS:
            if t.get(key):
                assert "allsub" in t[key], (name, key)


def test_the_known_variants_are_the_ones_of_the_pipeline():
    assert LB.KNOWN_VARIANTS == V.VARIANTS == tuple(N.VARIANT_ORDER)


def test_the_resolver_accepts_every_known_variant_that_all_tiers_list():
    for v in LB.KNOWN_VARIANTS:
        every = {"variants": list(LB.KNOWN_VARIANTS), "control_variants": list(LB.KNOWN_VARIANTS)}
        assert LB.resolve_primary_variant({"primary_variant": v, "tiers": {"core": every, "x": {"variants": list(LB.KNOWN_VARIANTS)}}}) == v
    assert LB.resolve_primary_variant(GOOD) == "allsub"
    assert LB.comparison_variants("v1") == ("allsub", "nosub") and LB.comparison_variants("nosub") == ("v1", "allsub")


def test_a_missing_primary_variant_is_an_error_not_a_default(tmp_path):
    with pytest.raises(LB.PrimaryVariantError, match="no 'primary_variant'"):
        LB.resolve_primary_variant({"tiers": GOOD["tiers"]})
    with pytest.raises(LB.PrimaryVariantError, match="no 'primary_variant'"):
        LB.resolve_primary_variant({})
    cfg = json.loads((RUN / "configs/rerun_config.json").read_text())
    del cfg["primary_variant"]
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(LB.PrimaryVariantError, match="no 'primary_variant'"):
        LB.resolve_primary_variant(config_path=path)
    cfg["primary_variant"] = "v1"
    path.write_text(json.dumps(cfg))
    assert LB.resolve_primary_variant(config_path=path) == "v1"                         # read from the given path


@pytest.mark.parametrize("bad", ["", "ALLSUB", "all_sub", "v2", "none", "v3.2", None, 1, ["allsub"], {"allsub": 1}])
def test_an_invalid_primary_variant_is_an_error(bad):
    with pytest.raises(LB.PrimaryVariantError, match="must be one of"):
        LB.resolve_primary_variant({**GOOD, "primary_variant": bad})
    with pytest.raises(LB.PrimaryVariantError, match="must be one of"):
        LB.check_primary_variant(bad)
    with pytest.raises(LB.PrimaryVariantError):
        LB.comparison_variants(bad)


def test_a_primary_variant_that_a_tier_with_variants_does_not_list_is_an_error():
    missing_variants = cfg_of(core={"variants": ["v1", "allsub", "nosub"]}, ln_ablation={"variants": ["v1", "nosub"]})
    with pytest.raises(LB.PrimaryVariantError, match=r"ln_ablation\.variants"):
        LB.resolve_primary_variant(missing_variants)
    missing_controls = cfg_of(core={"variants": ["v1", "allsub", "nosub"], "control_variants": ["v1", "nosub"]})
    with pytest.raises(LB.PrimaryVariantError, match=r"core\.control_variants"):
        LB.resolve_primary_variant(missing_controls)
    both = cfg_of(a={"variants": ["v1"]}, b={"control_variants": ["nosub"]})
    with pytest.raises(LB.PrimaryVariantError) as e:
        LB.resolve_primary_variant(both)
    assert "a.variants" in str(e.value) and "b.control_variants" in str(e.value)               # every offending tier is named
    for v in ("v1", "nosub"):                                                                 # the shipped config with another primary that a tier lacks
        cfg = json.loads((RUN / "configs/rerun_config.json").read_text())
        cfg["primary_variant"] = v
        if v == "nosub":
            with pytest.raises(LB.PrimaryVariantError, match="ln_ablation"):
                LB.resolve_primary_variant(cfg)                                              # ln_ablation and rep_ablation list v1 and allsub only
        else:
            assert LB.resolve_primary_variant(cfg) == "v1"


def test_a_config_without_any_variant_list_cannot_name_a_primary_variant():
    with pytest.raises(LB.PrimaryVariantError, match="no tier"):
        LB.resolve_primary_variant({"primary_variant": "allsub", "tiers": {"t": {"samples": ["B"]}}})
    with pytest.raises(LB.PrimaryVariantError, match="no tier"):
        LB.resolve_primary_variant({"primary_variant": "allsub"})


def test_the_comparison_orientation_is_primary_first():
    assert LB.norm_comparisons("allsub") == [("allsub", "v1", "norm_allsub_minus_v1"), ("allsub", "nosub", "norm_allsub_minus_nosub"),
                                             ("nosub", "v1", "norm_nosub_minus_v1")]
    assert LB.norm_comparisons("v1") == [("v1", "allsub", "norm_v1_minus_allsub"), ("v1", "nosub", "norm_v1_minus_nosub"),
                                         ("nosub", "allsub", "norm_nosub_minus_allsub")]
    for p in LB.KNOWN_VARIANTS:
        c = LB.norm_comparisons(p)
        assert len(c) == 3 and [a for a, _, _ in c[:2]] == [p, p] and {x for a, b, _ in c for x in (a, b)} == set(LB.KNOWN_VARIANTS)
        assert len({n for _, _, n in c}) == 3


def test_only_v2_labels_reads_the_config_key():
    for path in sorted((RUN / "scripts").glob("*.py")):
        text = path.read_text()
        hits = re.findall(r"""(?:cfg|config)\s*(?:\[\s*["']primary_variant["']\s*\]|\.get\(\s*["']primary_variant["'])""", text)
        assert (not hits) or path.name == "v2_labels.py", (path.name, hits)


# ------------------------------------------------------------------------------------------------ plan, README, provenance
def test_the_plan_states_the_decision_and_matches_the_generator():
    cfg = V.load_config(RUN / "configs/rerun_config.json")
    plan = (RUN / "outputs/PLAN.md").read_text()
    assert plan == RA.render_plan(cfg, "$EXPORT", "$FITS")
    for needle in ("## Primary background variant", "**`primary_variant` = `allsub`**", "Decision of the user, 2026-11-29", "PRIMARY variant",
                   "image probe v1 and rounds 1-2", "`nosub` (no band subtracted) stays as a comparison the user chose to keep",
                   "540 configurations", "`norm_allsub_minus_v1`, `norm_allsub_minus_nosub`, `norm_nosub_minus_v1`", "is_primary_variant",
                   "Side-by-side primary (allsub) vs comparison variants (M1)", "allsub - v1, allsub - nosub, nosub - v1"):
        assert needle in plan, needle
    assert "differs from the decision of record" not in plan
    assert "still has to confirm" not in plan and "has still to confirm" not in plan


def test_the_plan_flags_a_primary_variant_that_differs_from_the_decision_of_record():
    cfg = V.load_config(RUN / "configs/rerun_config.json")
    cfg["primary_variant"] = "v1"
    cfg["tiers"] = {k: t for k, t in cfg["tiers"].items() if k in ("core", "buffer")}
    plan = RA.render_plan(cfg, "$EXPORT", "$FITS")
    assert "**`primary_variant` = `v1`**" in plan and "differs from the decision of record of 2026-11-29 (`allsub`)" in plan
    assert "norm_v1_minus_allsub" in plan and "`v1` (primary)" in plan


def test_the_plan_revision_history_records_the_primary_variant_decision():
    last = RA.PLAN_AUTHORSHIP[-1]
    assert last.startswith("Revision history:") and SESSION in last and "allsub marked primary; nosub kept (user decision)" in last
    assert "claude-opus-5-5" in last and "effort requested xhigh, not verified" in last


def test_the_readme_states_the_decision_and_no_longer_asks_for_the_confirmation_of_nosub():
    text = (RUN / "README.md").read_text()
    for needle in ("## Primary background variant (2026-11-29, user decision)", "`allsub` is the primary background variant",
                   "`v1` (BKGVAL subtracted at 70 + 160 um only) is the link to image probe v1 and rounds 1-2",
                   "`nosub` (no band subtracted) is a comparison the user chose to keep", "norm_allsub_minus_v1", "norm_allsub_minus_nosub",
                   "norm_nosub_minus_v1", "is_primary_variant", "resolve_primary_variant", "540 configurations", "PrimaryVariantError"):
        assert needle in text, needle
    assert "still has to confirm" not in text and "user still has to confirm" not in text
    rev = text.split("## Revision history")[1]
    assert "2026-11-29, a further Claude Sonnet subagent" in rev and SESSION in rev and "allsub marked primary; nosub kept (user decision)" in rev
    header = "\n".join(text.splitlines()[:12])
    assert "allsub marked primary; nosub kept (user decision)" in header and SESSION in header and "claude-opus-5-5" in header


def test_the_saved_provenance_records_the_primary_variant():
    prov = json.loads((RUN / "provenance.json").read_text())
    assert prov["primary_variant"] == "allsub" and prov["comparison_variants"] == ["v1", "nosub"]
    import make_provenance_probe_v2 as MP
    assert "primary_variant" in MP.__doc__
