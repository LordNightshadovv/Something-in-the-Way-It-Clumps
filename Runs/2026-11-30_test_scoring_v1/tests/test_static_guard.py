#!/usr/bin/env python3
"""Static and behavioural checks of the test-mode guards (no partition file is opened; run on the Mac: python -B tests/test_static_guard.py).

Static:   the held-out access flag and held-out file names appear only where the design allows (ts_common's path-existence helper, the guarded
          export loader flag of 01, the guarded loader call of 04); no other script names a held-out file.
Behaviour: test mode is refused for the real (DRAFT, uncommitted) plan; with a synthetic committed non-DRAFT plan the guards accept only the
          matching authorised SHA, only a fresh output directory, and refuse a second run into the same directory (score once).
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
SCRIPTS = RUN / "scripts"
sys.path.insert(0, str(SCRIPTS))
import ts_common as ts

ALLOW = {"01_export_test.py": 1, "04_score_catalogue.py": 1}          # files that may contain the access flag, and how many times
NAME_RE = re.compile(r"(ids|y|X|X_core|cutouts|diagnostics|split)_test_buffer|test_buffer_|frozen_test|[\"']test[\"']")
SELF = Path(__file__).name


def test_static():
    for p in sorted(SCRIPTS.glob("*.py")):
        txt = p.read_text()
        n_flag = len(re.findall(r"allow_test", txt))
        assert n_flag == ALLOW.get(p.name, 0), f"{p.name}: access flag occurs {n_flag} times, allowed {ALLOW.get(p.name, 0)}"
        for i, line in enumerate(txt.splitlines(), 1):
            if NAME_RE.search(line):
                assert p.name == "ts_common.py" and ("PARTITIONS" in line or '== "test"' in line or "partition" in line), f"{p.name}:{i}: held-out literal {line.strip()}"
    # the held-out file names are spelled by string construction in exactly one place
    assert "te\" + \"st" in (SCRIPTS / "ts_common.py").read_text()


def _args(**kw):
    import argparse
    d = dict(partition="test", authorised_plan_sha=None, out=None, plan=None, guard_receipt=None)
    d.update(kw)
    return argparse.Namespace(**d)


def test_real_plan_refused():
    plan, sha = ts.load_plan()
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "never"
        try:
            ts.start(_args(authorised_plan_sha=sha, out=out), "x")
        except ts.TestRefused as e:
            assert "DRAFT" in str(e) or "not committed" in str(e)
        else:
            raise AssertionError("test mode was not refused for the DRAFT, uncommitted plan")
        assert not out.exists()


def test_guards_with_synthetic_plan():
    plan, _ = ts.load_plan()
    plan = dict(plan, status="APPROVED 2026-12-01")
    orig = ts.plan_git_state
    with tempfile.TemporaryDirectory() as t:
        pp = Path(t) / "plan.json"
        pp.write_text(json.dumps(plan))
        sha = ts.sha256_file(pp)
        ts.plan_git_state = lambda path=None: {"plan": "x", "last_commit": "abc", "tracked": True, "working_tree_equals_head": True,
                                               "status_field": plan["status"], "status_has_DRAFT": False}
        try:
            out = Path(t) / "run1"
            for bad in (None, "0" * 64):                                           # missing / wrong authorised sha
                try:
                    ts.start(_args(authorised_plan_sha=bad, out=out, plan=pp), "x")
                except ts.TestRefused:
                    assert not out.exists()
                else:
                    raise AssertionError("accepted a missing / wrong authorised sha")
            ctx = ts.start(_args(authorised_plan_sha=sha, out=out, plan=pp), "x")
            assert out.is_dir() and (out / ts.SCORE_ONCE_LOCK).is_file() and ctx.is_test and ctx.plan_sha == sha
            try:
                ts.start(_args(authorised_plan_sha=sha, out=out, plan=pp), "x")      # second run into the same directory
            except ts.TestRefused as e:
                assert "already exists" in str(e)
            else:
                raise AssertionError("a second test run into an existing directory was accepted")
            ts.plan_git_state = lambda path=None: {"plan": "x", "last_commit": "abc", "tracked": True, "working_tree_equals_head": False,
                                                   "status_field": "ok", "status_has_DRAFT": False}   # modified since commit
            try:
                ts.start(_args(authorised_plan_sha=sha, out=Path(t) / "run2", plan=pp), "x")
            except ts.TestRefused as e:
                assert "differs from HEAD" in str(e)
            else:
                raise AssertionError("accepted a plan that differs from HEAD")
        finally:
            ts.plan_git_state = orig


def test_scripts_refuse_test_mode():
    plan, sha = ts.load_plan()
    with tempfile.TemporaryDirectory() as t:
        for name in ("01_export_test.py", "02_extract.py", "03_score_image.py", "04_score_catalogue.py", "05_metrics_bootstrap.py"):
            out = Path(t) / name
            extra = {"02_extract.py": ["--export-dir", t], "03_score_image.py": ["--export-dir", t, "--features-dir", t],
                     "05_metrics_bootstrap.py": ["--preds-dir", t, "--index-dir", t]}.get(name, [])
            cmd = [sys.executable, "-B", str(SCRIPTS / name), "--partition", "test", "--authorised-plan-sha", sha, "--out", str(out)] + extra
            if name == "04_score_catalogue.py":
                cmd += ["--phase", "build_inputs"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode != 0 and not out.exists(), f"{name} did not refuse test mode (rc {r.returncode}): {r.stderr[-300:]}"
            assert "test mode refused" in r.stderr, f"{name}: refusal message missing: {r.stderr[-300:]}"


def test_paths_only():
    plan, _ = ts.load_plan()
    ex = ts.partition_paths_exist(plan)
    assert ex and all(ex.values()), ex


def test_run_script_static():
    """Static reading of run_test.sh (never executed here): the test path is score-once safe and complete.
    (a) every step's --out is fresh and distinct, under $WORK (Mac) or $HOME/$PT10_ROOT (pt10); (b) every pt10 python step gets the authorisation sha and the
    receipt; (c) the pre-flight refusals and step 0 (receipt) precede every step that touches partition data; (d) the rsync list covers what the pt10 steps read."""
    raw = (RUN / "run_test.sh").read_text()
    joined = raw.replace("\\\n", " ")
    code = "\n".join(l for l in joined.splitlines() if not l.lstrip().startswith("#"))
    # (a)
    outs = [o.strip('"').replace("\\$", "$") for o in re.findall(r"--out\s+(\"[^\"]*\"|\S+)", code)]
    assert len(outs) == len(set(outs)) >= 8, outs
    assert all(o.startswith("$WORK/") or o.startswith("$HOME/$PT10_ROOT/") for o in outs), outs
    assert not {"$WORK/s3_image", "$WORK/s4_catalogue_pt10", "$HOME/$PT10_ROOT/s4_build", "$HOME/$PT10_ROOT/export"} & set(outs)      # rsync targets, no step's --out
    assert "$WORK/export" in outs and "$HOME/$PT10_ROOT/s3_image" in outs and "$HOME/$PT10_ROOT/s2_extract" in outs and "$HOME/$PT10_ROOT/s4_catalogue_pt10" in outs
    # (b)
    pt10_py = [l for l in code.splitlines() if "ssh pt10" in l and ".py " in l]
    assert len(pt10_py) == 3, pt10_py
    for l in pt10_py:
        assert "${AUTH[*]" in l and "${RECEIPT_ARG[*]" in l and "--partition $PART" in l, l
    assert "--authorised-plan-sha \"$SHA\"" in code and "RECEIPT_ARG=(--guard-receipt" in code
    # (c)
    i_abort, i_mkdir, i_receipt = code.index("ABORT before step 0"), code.index('mkdir -p "$WORK"'), code.index("issue-receipt")
    assert i_abort < i_mkdir < i_receipt, (i_abort, i_mkdir, i_receipt)
    for name in ("01_export_test.py", "02_extract.py", "03_score_image.py", "04_score_catalogue.py", "05_metrics_bootstrap.py"):
        assert code.index(name) > i_receipt, name
    assert code.index("verify-freezes") > i_receipt and code.index("verify-freezes") < code.index("01_export_test.py")
    assert 'ssh pt10 "mkdir $PT10_ROOT"' in code and "astro-test-scoring-$STAMP" in code            # test mode: no -p, fresh date-time default
    assert not any("receipt.json" in l and "rsync" in l and "|| true" in l for l in code.splitlines()), "a failing receipt rsync must abort the run"
    # (d)
    block = code[code.index("rsync -a --relative"):code.index('"pt10:$PT10_ROOT/" )')]
    need = [ts.PLAN_REL, ts.R2_FROZEN, ts.R3_IMG_FROZEN, ts.R3_CAT_FROZEN, ts.R3_IMG_HEADS, ts.R2_IMG_HEADS, ts.IMG_V2 / "scripts", ts.IMG_V1 / "scripts",
            ts.TFC / "scripts", ts.R2SAVE / "scripts/r2s_common.py", ts.ROOT / "Runs/2026-11-21_week9_maruccia/scripts/model.py", ts.RUN / "scripts"]
    for n in need:
        rel = str(n.relative_to(ts.ROOT)) if isinstance(n, Path) else n
        assert rel in block, f"not shipped to pt10: {rel}"
    assert '--files-from=MODEL_FILES.txt' in code and "rsync -a inputs MODEL_HASHES.json" in code and 'rsync -a "$WORK/receipt.json"' in code


if __name__ == "__main__":
    for f in (test_static, test_real_plan_refused, test_guards_with_synthetic_plan, test_scripts_refuse_test_mode, test_paths_only, test_run_script_static):
        f()
        print("ok", f.__name__)
