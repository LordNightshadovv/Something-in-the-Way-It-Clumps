#!/usr/bin/env python3
"""A2, Mac, light: run the FROZEN tabular pipeline's ``03_aggregate.py`` with the shared-train refits and the own-train probes as ``--external``
comparators, writing into THIS run (``--out-dir``), never into the frozen run's outputs.

Per cohort (A, B) x task (presence, binary class) the external entries are the same ten configurations twice:
  ``image_probe_v2 shared-train <variant> <net> <featset>``  the refits of this run (shared-train cohort, like for like with the catalogue)
  ``image_probe_v2 own-train <variant> <net> <featset>``     the frozen round-3 probes (their own, larger training set; penalty chosen on their own
                                                             validation clumps), restricted to the shared-validation clumps
(CNN: allsub x {resnet18, convnext_tiny} x {field, field_target}; controls bright_ell and bright_field of allsub, v1, nosub.)
The frozen run's files are only read (SHA-256 against its manifest); mean class is not supported by the tabular harness (presence and binary
class only), so it is compared in ``04_bootstrap_paired.py``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import st_lib as S

RUN = S.RUN
OWN_HOOK = S.PROBE_RUN / "outputs/external_hook"
OWN_MANIFEST = OWN_HOOK / "external_hook_manifest.json"
TAB_AGG = S.TAB_RUN / "scripts/03_aggregate.py"
HOOK_TASKS = ("presence", "binary_class")


def own_columns() -> list:
    """The ten own-train columns that match the refits: allsub CNNs and the brightness controls of the three variants."""
    cols = [f"allsub__{n}__{f}" for n in S.NETS for f in S.FEATSETS]
    cols += [f"{v}__{c}" for v in S.VARIANTS for c in S.CONTROLS]
    return cols


def external_args(shared_dir: Path) -> list:
    man = json.loads(OWN_MANIFEST.read_text())
    args = []
    for sm in S.SAMPLES:
        for task in HOOK_TASKS:
            own = OWN_HOOK / f"image_probe_v2__{sm}_{task}_validation.csv"
            if S.sha256_file(own) != man["files"][own.name]["sha256"]:
                raise SystemExit(f"{own}: sha256 differs from the frozen external_hook_manifest.json")
            sh = shared_dir / f"image_probe_v2_shared_train__{sm}_{task}_validation.csv"
            for c in own_columns():
                label = c.replace("__", " ")
                args.append(f"{sm}/{task}:image_probe_v2 shared-train {label}={sh}:{c}")
                args.append(f"{sm}/{task}:image_probe_v2 own-train {label}={own}:{c}")
    return args


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shared-hook", type=Path, default=RUN / "outputs/external_hook_shared_train")
    ap.add_argument("--out-dir", type=Path, default=RUN / "outputs/results_v3_2_shared_vs_own_train")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    if S.TAB_RUN.resolve() in a.out_dir.resolve().parents or a.out_dir.resolve() == S.TAB_RUN.resolve():
        raise SystemExit("--out-dir must not be inside the frozen tabular run")
    cmd = [a.python, "-B", str(TAB_AGG), "--label-version", S.LABEL_VERSION, "--out-dir", str(a.out_dir)]
    for e in external_args(a.shared_hook):
        cmd += ["--external", e]
    n_ext = (len(cmd) - 7) // 2
    (a.out_dir.parent / "aggregate_command.json").write_text(json.dumps({"argv": cmd[:7], "n_external": n_ext, "external": cmd[8::2]}, indent=1))
    print("running 03_aggregate.py with", n_ext, "external comparators ->", a.out_dir)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
