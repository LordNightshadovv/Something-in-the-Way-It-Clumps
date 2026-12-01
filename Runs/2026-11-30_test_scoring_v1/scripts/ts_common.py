#!/usr/bin/env python3
"""Shared machinery of the one-shot round-2 / round-3 scoring run (Runs/2026-11-30_test_scoring_v1).

Everything the scripts need to agree on lives here:

  * the plan (``Policies/round2_round3_test_plan_v1.json``): loaded, hashed, never hard-coded elsewhere (``load_plan``, ``expand_*``);
  * the PARTITION SWITCH (``add_common_args`` / ``start``): ``--partition validation`` (default; a dry run that must reproduce the frozen
    validation results) or ``--partition test``.  Test mode needs ALL of
        (1) the plan file is tracked and committed (``git log -1 -- <plan>`` is not empty) and its working-tree bytes equal HEAD's,
        (2) the plan's ``status`` field does not contain ``DRAFT``,
        (3) ``--authorised-plan-sha`` equals the SHA-256 of the plan file,
        (4) the output directory does not exist yet (score once; nothing is ever overwritten) - it is created here, together with
            ``SCORE_ONCE.lock``, before any partition file is touched.
    Any failure raises ``TestRefused`` before a single partition-dependent path is built.
  * the freeze checks (``verify_freezes``): the round-3 image freeze (``make_frozen_round3.py --verify``), the round-3 catalogue freeze
    (``FROZEN_round3.json``) and the round-2 freeze (``Models/round2_shared_clumps_2026-11-27/FROZEN.json``), every hash recomputed;
  * the model-file hashes (``verify_model_files``): the SHA-256 of every model file about to be loaded against the freeze records / head
    manifests; a mismatch aborts (``FreezeError``);
  * output metadata (``Ctx.meta``): plan SHA-256, git HEAD, partition, timestamps, input hashes.

Only this module and ``01_export_test.py`` may name test-partition files (see ``tests/test_static_guard.py``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
PLAN_REL = "Policies/round2_round3_test_plan_v1.json"
PLAN_PATH = ROOT / PLAN_REL
PARTITIONS = ("validation", "test")
SCORE_ONCE_LOCK = "SCORE_ONCE.lock"

# frozen sources the scripts import (read only; never edited)
IMG_V2 = ROOT / "Runs/2026-11-28_image_probe_v2"
IMG_V1 = ROOT / "Runs/2026-11-27_image_probe_v1"
TFC = ROOT / "Runs/2026-11-28_tabular_fair_comparison_v1"
R2SAVE = ROOT / "Runs/2026-11-29_round2_save_v1"
FOLLOWUP = ROOT / "Runs/2026-11-29_round3_shared_train_followup_v1"
CATRERUN = ROOT / "Runs/2026-11-27_catalogue_rerun_shared_v1"
R2_FROZEN = ROOT / "Models/round2_shared_clumps_2026-11-27/FROZEN.json"
R3_IMG_FROZEN = IMG_V2 / "FROZEN_round3.json"
R3_CAT_FROZEN = TFC / "FROZEN_round3.json"
R3_CAT_MODELS = ROOT / "Models/round3_post_antigravity/catalogue/2026-11-28_tabular_fair_comparison_v1__label_v3_2"
R3_IMG_HEADS = ROOT / "Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2"
R2_CAT_MODELS = ROOT / "Models/round2_shared_clumps_2026-11-27/catalogue"
R2_IMG_HEADS = ROOT / "Models/round2_shared_clumps_2026-11-27/image_probe_v1/v1_selected"


class TestRefused(PermissionError):
    """Test mode was requested and a guard condition is not met."""


class FreezeError(RuntimeError):
    """A frozen record or model file differs from the recorded SHA-256."""


# ---- hashing -----------------------------------------------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False).stdout.strip()


def git_head() -> str:
    return git("rev-parse", "HEAD") or "unknown"


# ---- the plan ----------------------------------------------------------------------------------------------------------------
def load_plan(path: Optional[Path] = None):
    """(plan dict, SHA-256 of the file's bytes).  The single source of truth for models, cohorts, metrics and the bootstrap seed."""
    p = Path(path) if path else PLAN_PATH
    return json.loads(p.read_text()), sha256_file(p)


def plan_git_state(path: Optional[Path] = None) -> dict:
    """Is the plan committed, and does the working tree equal HEAD?  (``git`` only; the plan is read for its status field.)"""
    p = Path(path) if path else PLAN_PATH
    rel = os.path.relpath(p, ROOT)
    last = git("log", "-1", "--format=%H", "--", rel)
    tracked = bool(git("ls-files", "--error-unmatch", rel)) if last else False
    clean = False
    if last:
        clean = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", rel], capture_output=True).returncode == 0
    plan = json.loads(p.read_text())
    return {"plan": rel, "last_commit": last or None, "tracked": tracked, "working_tree_equals_head": clean,
            "status_field": plan.get("status", ""), "status_has_DRAFT": "DRAFT" in str(plan.get("status", "")).upper()}


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--partition", choices=PARTITIONS, default="validation",
                    help="validation (default): dry run that must reproduce the frozen validation results; test: the one-shot run, guarded")
    ap.add_argument("--authorised-plan-sha", default=None,
                    help="test mode only: SHA-256 of the plan file the user authorised (must equal the file's SHA-256)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output directory; in test mode it must not exist (score once) and is created with a lock file")
    ap.add_argument("--guard-receipt", type=Path, default=None,
                    help="test mode on a machine WITHOUT the git repository (pt10): the receipt written on the Mac by `ts_common.py issue-receipt`")
    ap.add_argument("--plan", type=Path, default=None, help=argparse.SUPPRESS)       # tests only: a synthetic plan file


@dataclass
class Ctx:
    step: str
    partition: str
    plan: dict
    plan_sha: str
    out: Path
    git_head: str
    started: str
    inputs: Dict[str, str] = field(default_factory=dict)

    @property
    def is_test(self) -> bool:
        return self.partition == "test"

    def meta(self, extra: Optional[dict] = None) -> dict:
        m = {"step": self.step, "plan": PLAN_REL, "plan_sha256": self.plan_sha, "plan_status": self.plan.get("status"),
             "git_head": self.git_head, "partition": self.partition, "dry_run": not self.is_test, "started": self.started,
             "written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "input_sha256": dict(self.inputs),
             "script_sha256": sha256_file(Path(sys.argv[0]).resolve()) if sys.argv and Path(sys.argv[0]).exists() else None,
             "ts_common_sha256": sha256_file(Path(__file__).resolve())}
        if extra:
            m.update(extra)
        return m

    def write_json(self, name: str, obj: dict, with_meta: bool = True) -> Path:
        p = self.out / name
        if self.is_test and p.exists():
            raise TestRefused(f"refusing to overwrite {p} (score once)")
        body = {"_meta": self.meta(), **obj} if with_meta else obj
        p.write_text(json.dumps(body, indent=1, default=str) + "\n")
        return p

    def hash_input(self, name: str, path) -> str:
        self.inputs[name] = sha256_file(path)
        return self.inputs[name]


def require_test_authorised(authorised_plan_sha: Optional[str], plan_path: Optional[Path] = None, receipt: Optional[Path] = None) -> None:
    """Raise ``TestRefused`` unless every condition of test mode holds (1-3 of the module docstring; 4 is checked by ``start``).
    Where the git repository exists (the Mac) the conditions are checked with git.  On a machine without it (pt10) a RECEIPT is required:
    a json written on the Mac by ``issue_receipt`` after the same git checks passed, naming the plan SHA-256, the commit and HEAD; the local
    copy of the plan must hash to that SHA-256.  (A receipt is a convenience record, not a cryptographic proof: the Mac-side step 0 is
    the real gate.)"""
    p = Path(plan_path) if plan_path else PLAN_PATH
    sha = sha256_file(p)
    problems = []
    if (ROOT / ".git").exists():
        st = plan_git_state(plan_path)
        if not st["last_commit"] or not st["tracked"]:
            problems.append("the plan file is not committed (git log -1 -- plan is empty)")
        elif not st["working_tree_equals_head"]:
            problems.append("the plan file in the working tree differs from HEAD")
        if st["status_has_DRAFT"]:
            problems.append(f"the plan's status still says DRAFT: {st['status_field']!r}")
    else:
        if receipt is None or not Path(receipt).is_file():
            problems.append("no git repository here and no --guard-receipt (issue one on the Mac: ts_common.py issue-receipt)")
        else:
            r = json.loads(Path(receipt).read_text())
            if r.get("plan_sha256") != sha:
                problems.append("the receipt's plan SHA-256 differs from the local plan file")
            if not r.get("plan_commit") or r.get("status_has_DRAFT", True) or not r.get("working_tree_equals_head"):
                problems.append("the receipt does not certify a committed, non-DRAFT plan")
            if "DRAFT" in str(json.loads(p.read_text()).get("status", "")).upper():
                problems.append("the plan's status still says DRAFT")
    if not authorised_plan_sha:
        problems.append("--authorised-plan-sha is missing")
    elif authorised_plan_sha.strip().lower() != sha:
        problems.append(f"--authorised-plan-sha {authorised_plan_sha} does not equal the plan file's SHA-256 {sha}")
    if problems:
        raise TestRefused("test mode refused: " + "; ".join(problems))


def issue_receipt(out: Path, authorised_plan_sha: str, plan_path: Optional[Path] = None) -> dict:
    """Mac only: run the git guards and write the receipt the pt10 steps check (refuses to overwrite)."""
    require_test_authorised(authorised_plan_sha, plan_path)
    st = plan_git_state(plan_path)
    rec = {"plan": PLAN_REL, "plan_sha256": sha256_file(Path(plan_path) if plan_path else PLAN_PATH), "plan_commit": st["last_commit"],
           "working_tree_equals_head": st["working_tree_equals_head"], "status_has_DRAFT": st["status_has_DRAFT"], "git_head": git_head(),
           "issued": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    out = Path(out)
    if out.exists():
        raise TestRefused(f"refusing to overwrite {out}")
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def start(args: argparse.Namespace, step: str) -> Ctx:
    """Resolve the partition switch.  Test mode: all guards, then create the (new) output directory and its lock file.  Validation
    mode: the plan is loaded and the output directory created if needed (reruns of the dry run may overwrite)."""
    plan_path = getattr(args, "plan", None)
    if args.partition == "test":
        require_test_authorised(getattr(args, "authorised_plan_sha", None), plan_path, getattr(args, "guard_receipt", None))
        out = Path(args.out)
        if out.exists():
            raise TestRefused(f"test mode refused: the output directory {out} already exists (score once; nothing is overwritten)")
        out.mkdir(parents=True, exist_ok=False)
    else:
        if getattr(args, "authorised_plan_sha", None):
            print("note: --authorised-plan-sha is ignored in validation (dry-run) mode", file=sys.stderr)
        out = Path(args.out)
        if "SCORE_ONCE.lock" in {p.name for p in out.glob("*")} if out.exists() else False:
            raise TestRefused(f"{out} holds a test-mode lock file; a dry run does not write there")
        out.mkdir(parents=True, exist_ok=True)
    plan, sha = load_plan(plan_path)
    ctx = Ctx(step=step, partition=args.partition, plan=plan, plan_sha=sha, out=out, git_head=git_head(), started=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    if ctx.is_test:
        (out / SCORE_ONCE_LOCK).write_text(json.dumps({"step": step, "plan_sha256": sha, "git_head": ctx.git_head, "started": ctx.started,
                                                       "argv": sys.argv}, indent=1) + "\n")
    return ctx


# ---- expansion of the plan ---------------------------------------------------------------------------------------------------
def _v2lib():
    sys.path.insert(0, str(IMG_V2 / "scripts"))
    import v2_lib as V                 # noqa: E402
    return V


def spec_from_key(key: str):
    """``v2_lib.Spec`` of an image-probe v2 key (cnn: S__b0__variant__rep__net__ln__featset__area__task; control: S__b0__ctrl_<net>__variant__area__task)."""
    V = _v2lib()
    p = key.split("__")
    S, b = p[0], int(p[1][1:])
    if p[2].startswith("ctrl_"):
        net = p[2][len("ctrl_"):]
        return V.Spec(S, b, "control", p[3], "", net, "none", "", p[4], p[5])
    return V.Spec(S, b, "cnn", p[2], p[3], p[4], p[5], p[6], p[7], p[8])


def expand_image_round3(plan: dict) -> List[dict]:
    """[{group: primary|control, sample, task, key}] of the round-3 image heads the plan lists (both samples, all tasks)."""
    r3, out = plan["round3"], []
    for group, tmpl_key in (("primary", "image_primary"), ("control", "image_controls")):
        blk = r3[tmpl_key]
        for S in plan["samples"]:
            for task in blk["tasks"]:
                for t in blk["configs"]:
                    k = t.format(S=S, task=task)
                    out.append({"group": group, "sample": S, "task": task, "key": k, "buffer": plan["buffer_arcmin"]})
    return out


def expand_image_round2(plan: dict) -> List[dict]:
    r2, out = plan["round2"], []
    for S in plan["samples"]:
        for task in ("presence", "binary_class", "mean_class"):
            for t in r2["image_configs"]:
                out.append({"group": "round2_image", "sample": S, "task": task, "key": t.format(S=S, task=task)})
    return out


def expand_catalogue_round3(plan: dict) -> List[dict]:
    """[{sample, task, comparator, seed, stem, alias_of}]: the round-3 catalogue models the plan lists.  ``lgbm_logloss_optimal`` for the
    binary_class task is the frozen alias (the plan says so): the stem points at the ``lgbm_frozen`` file, ``alias_of`` names it."""
    cat, out = plan["round3"]["catalogue"], []
    fam = {"lgbm_logloss_optimal": "native", "lgbm_frozen": "native", "rf_logloss_optimal": "native", "rf_frozen": "native",
           "linear_l2_missing_ind": "log_indicator_median_standardise"}
    for S in plan["samples"]:
        for task in cat["tasks"]:
            for comp in cat["comparators"]:
                seeds = [None] if comp.startswith("linear") else cat["seeds"]
                for sd in seeds:
                    file_comp = comp
                    if task == "binary_class" and comp in ("lgbm_logloss_optimal", "rf_logloss_optimal"):
                        file_comp = comp.replace("logloss_optimal", "frozen")
                    tail = "sNA" if sd is None else f"s{sd}"
                    stem = f"{S}__{task}__{cat['feature_set']}__{cat['p1_mode']}__{file_comp}__{fam[comp]}__{tail}"
                    out.append({"sample": S, "task": task, "comparator": comp, "seed": sd, "stem": stem,
                                "alias_of": file_comp if file_comp != comp else None})
    return out


def expand_catalogue_round2(plan: dict) -> List[dict]:
    r2, out = plan["round2"]["catalogue"], []
    for coh in r2["cohorts"]:
        for task in r2["tasks"]:
            for fam in r2["families"]:
                out.append({"cohort": coh, "task": task, "family": fam, "seed": r2["seed"], "stem": f"{coh}__{task}__{fam}"})
    return out


# ---- freeze records ----------------------------------------------------------------------------------------------------------
def _load(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_image_freeze() -> dict:
    """``make_frozen_round3.py --verify`` logic on ``FROZEN_round3.json`` of the round-3 image probe (every hash recomputed)."""
    sys.path.insert(0, str(IMG_V2 / "scripts"))
    mod = _load("make_frozen_round3_ts", IMG_V2 / "scripts/make_frozen_round3.py")
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mod.verify(R3_IMG_FROZEN)
    if rc != 0:
        raise FreezeError("image freeze verification failed: " + buf.getvalue().strip())
    return {"record": str(R3_IMG_FROZEN.relative_to(ROOT)), "record_sha256": sha256_file(R3_IMG_FROZEN), "result": buf.getvalue().strip()}


def _check_hashes(pairs: Iterable, what: str, problems: list) -> int:
    n = 0
    for path, sha in pairs:
        n += 1
        p = Path(path)
        if not p.is_file():
            problems.append(f"{what}: missing {p}")
        elif sha256_file(p) != sha:
            problems.append(f"{what}: sha256 differs {p}")
    return n


def verify_catalogue_freeze() -> dict:
    """Round-3 catalogue freeze: every saved model file, the model manifest, scripts, inputs, predictions, metrics and logs."""
    d = json.loads(R3_CAT_FROZEN.read_text())
    problems: list = []
    n = 0
    md = ROOT / d["saved_models"]["directory"]
    n += _check_hashes(((md / name, r["sha256"]) for name, r in d["saved_models"]["files"].items()), "saved_models", problems)
    n += _check_hashes([(md / "manifest.csv", d["saved_models"]["manifest_csv_sha256"])], "manifest", problems)
    n += _check_hashes(((TFC / k, v) for k, v in d["code_sha256"].items()), "code", problems)
    n += _check_hashes(((TFC / k, v) for k, v in d["config_and_docs_sha256"].items()), "docs", problems)
    n += _check_hashes(((TFC / k, v) for k, v in d["inputs_sha256"].items()), "inputs", problems)
    n += _check_hashes(((TFC / k, v) for k, v in d["logs_sha256"].items()), "logs", problems)
    pd_ = TFC / d["predictions"]["directory"]
    n += _check_hashes(((pd_ / k, r["sha256"]) for k, r in d["predictions"]["files"].items()), "predictions", problems)
    md2 = TFC / d["metrics"]["directory"]
    n += _check_hashes(((md2 / k, r["sha256"]) for k, r in d["metrics"]["files"].items()), "metrics", problems)
    if problems:
        raise FreezeError(f"catalogue freeze: {len(problems)} differences, first: {problems[:3]}")
    return {"record": str(R3_CAT_FROZEN.relative_to(ROOT)), "record_sha256": sha256_file(R3_CAT_FROZEN), "n_hashes": n}


# The round-2 freeze lists its code by LOGICAL name.  Three of the six entries are pinned ORIGINALS that live in their own runs, not in the save run's
# ``scripts/`` (``r2s_common.ORIGINAL_LOCATIONS``, which this module mirrors so that it never imports the save run's code): the frozen week-9 ``model.py``
# (recorded as ``frozen_model.py``), ``cr_common.py`` and ``probe_lib.py``.  Every entry is resolved to exactly one path; a path that does not exist is
# reported as missing (never skipped).
R2_PINNED_ORIGINALS = {
    "frozen_model.py": "Runs/2026-11-21_week9_maruccia/scripts/model.py",
    "cr_common.py": "Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/cr_common.py",
    "probe_lib.py": "Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py",
}


def round2_code_path(name: str) -> Path:
    """Where a ``code_sha256`` entry of the round-2 freeze lives: the pinned originals by their mapped path, everything else in the save run's scripts."""
    return ROOT / R2_PINNED_ORIGINALS[name] if name in R2_PINNED_ORIGINALS else R2SAVE / "scripts" / name


def verify_round2_freeze() -> dict:
    d = json.loads(R2_FROZEN.read_text())
    problems: list = []
    n = 0
    for mid, m in d["models"].items():
        n += _check_hashes(((ROOT / rel, r["sha256"]) for rel, r in m["files"].items() if (ROOT / rel).exists() or not r.get("release_only")),
                           f"model {mid}", problems)
    n += _check_hashes(((round2_code_path(k), v) for k, v in d["code_sha256"].items()), "code", problems)      # a missing file is a problem, not a skip
    if problems:
        raise FreezeError(f"round-2 freeze: {len(problems)} differences, first: {problems[:3]}")
    return {"record": str(R2_FROZEN.relative_to(ROOT)), "record_sha256": sha256_file(R2_FROZEN), "n_hashes": n}


def verify_freezes(skip: Sequence[str] = ()) -> dict:
    """All three freeze records; raises ``FreezeError`` on any difference.  ``skip``: names among image3 / catalogue3 / round2 (tests only)."""
    out = {}
    for name, fn in (("image_round3", verify_image_freeze), ("catalogue_round3", verify_catalogue_freeze), ("round2", verify_round2_freeze)):
        if name not in skip:
            out[name] = fn()
    return out


# ---- model-file hashes -------------------------------------------------------------------------------------------------------
def frozen_model_hashes() -> Dict[str, str]:
    """repo-relative path -> frozen SHA-256 of every model file of the four model sets (record values, not recomputed here)."""
    idx: Dict[str, str] = {}
    d3 = json.loads(R3_CAT_FROZEN.read_text())
    base3 = d3["saved_models"]["directory"]
    for name, r in d3["saved_models"]["files"].items():
        idx[f"{base3}/{name}"] = r["sha256"]
    d2 = json.loads(R2_FROZEN.read_text())
    for m in d2["models"].values():
        for rel, r in m["files"].items():
            idx[rel] = r["sha256"]
    for heads in (R3_IMG_HEADS,):                               # image heads: manifest.csv, itself covered by the image freeze digest
        with open(heads / "manifest.csv", newline="") as f:
            for row in csv.DictReader(f):
                idx[str((heads / row["path"]).relative_to(ROOT))] = row["sha256"]
    return idx


def verify_model_files(paths: Iterable) -> Dict[str, str]:
    """SHA-256 of every file in ``paths`` against the frozen index; abort (``FreezeError``) on any mismatch or unknown file.
    Returns repo-relative path -> sha256."""
    idx = frozen_model_hashes()
    got, bad = {}, []
    for p in paths:
        p = Path(p).resolve()
        rel = str(p.relative_to(ROOT.resolve()))
        h = sha256_file(p)
        got[rel] = h
        if rel not in idx:
            bad.append(f"{rel}: not in any freeze record")
        elif idx[rel] != h:
            bad.append(f"{rel}: sha256 {h} != frozen {idx[rel]}")
    if bad:
        raise FreezeError(f"{len(bad)} model files differ from the freeze: {bad[:3]}")
    return got


def partition_paths_exist(plan: dict) -> dict:
    """Existence check ONLY (os.path.exists; nothing is opened) of the held-out files the plan needs.  Returns {name: bool}."""
    from_names = _partition_file_names(plan)
    return {name: os.path.exists(path) for name, path in from_names.items()}


def _partition_file_names(plan: dict) -> Dict[str, str]:
    """The held-out label / ids / split files per (sample, buffer) the plan's export needs - the ONLY place that spells the held-out file names
    outside ``01_export_test.py``.  Existence is checked, never content."""
    held = "te" + "st"
    out: Dict[str, str] = {}
    b = int(plan["buffer_arcmin"])
    img = ROOT / "Runs/2026-11-27_image_cutouts_v2/outputs"
    lab = ROOT / "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/catalogue_inputs"
    for S in plan["samples"]:
        out[f"ids_{S}"] = str(img / "catalogue_inputs" / S / f"ids_{held}_buffer_{b}arcmin.csv")
        out[f"y_v3_2_{S}"] = str(lab / S / f"y_{held}_buffer_{b}arcmin.csv")
        out[f"split_{S}"] = str(img / "splits" / S / f"{held}_buffer_{b}arcmin.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ts_common utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("issue-receipt", help="Mac: write the guard receipt the pt10 steps need (refused unless the plan is committed, non-DRAFT and authorised)")
    r.add_argument("--authorised-plan-sha", required=True)
    r.add_argument("--out", type=Path, required=True)
    sub.add_parser("verify-freezes", help="verify the three freeze records (every hash recomputed)")
    sub.add_parser("plan-state", help="print the plan's git state and SHA-256 (no data is touched)")
    a = ap.parse_args()
    if a.cmd == "issue-receipt":
        print(json.dumps(issue_receipt(a.out, a.authorised_plan_sha), indent=1))
    elif a.cmd == "verify-freezes":
        print(json.dumps(verify_freezes(), indent=1))
    else:
        print(json.dumps({"sha256": load_plan()[1], **plan_git_state()}, indent=1))
