"""One-shot validation + test scoring of the FROZEN TabPFN v2 configurations.

Refuses to run unless FROZEN.json exists and every recorded hash (this script, the shared
helpers, the project loader, the selection trials, both checkpoints) still matches. It is the
only script that asks the loader for the test partition. It writes nothing if outputs/metrics.csv
already exists, so the held-out scoring happens once.

    python Runs/2026-11-26_tabpfn_v2/scripts/score_frozen.py [--root DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def check_frozen(frozen: dict, root: Path, out: Path) -> None:
    recorded = frozen["sha256"]
    for name, expected in recorded["scripts"].items():
        if common.sha256_file(common.HERE / name) != expected:
            raise SystemExit(f"Script changed since freeze: {name}")
    if common.sha256_file(root / common.LOADER_RELATIVE) != recorded["project_loader_data.py"]:
        raise SystemExit("Project loader changed since freeze")
    if common.sha256_file(out / "selection_trials.csv") != recorded["outputs/selection_trials.csv"]:
        raise SystemExit("selection_trials.csv changed since freeze")
    for task, info in recorded["checkpoints"].items():
        if common.verify_checkpoint(task)["sha256"] != info["sha256"]:
            raise SystemExit(f"Checkpoint changed since freeze: {task}")


def summarize(per_seed: dict[int, dict]) -> tuple[dict, dict]:
    frame = pd.DataFrame(per_seed).T
    return frame.mean(axis=0).to_dict(), frame.std(axis=0, ddof=1).to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=common.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=common.RUN_DIR / "outputs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    frozen_path = common.RUN_DIR / "FROZEN.json"
    if not frozen_path.exists():
        raise SystemExit("FROZEN.json is missing: select and freeze before touching test.")
    frozen = json.loads(frozen_path.read_text())
    check_frozen(frozen, args.root, args.out)
    if (args.out / "metrics.csv").exists():
        raise SystemExit("outputs/metrics.csv exists: held-out scoring was already done.")

    rows, report, timing_rows = [], {}, []
    for task in common.TASKS:
        selected = frozen["selected"][task]
        config = {k: selected[k] for k in ("config", "n_estimators", "context", "ignore_pretraining_limits")}
        Xtr, ytr, idtr, _ = common.load(args.root, task, "train")
        Xva, yva, idva, _ = common.load(args.root, task, "validation")
        Xte, yte, idte, meta_te = common.load(args.root, task, "test")
        sets = [set(idtr), set(idva), set(idte)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise SystemExit("Overlapping clump IDs across partitions")
        splits = {"validation": (Xva, yva, idva), "test": (Xte, yte, idte)}
        print(f"[{task}] {config['config']}: train {len(Xtr)}, validation {len(Xva)}, test {len(Xte)}", flush=True)

        per_seed = {name: {} for name in splits}
        predictions = {name: {} for name in splits}
        for seed in common.SEEDS:
            preds, timing = common.fit_predict(
                task, config, seed, Xtr, ytr,
                {name: parts[0] for name, parts in splits.items()}, args.device)
            timing_rows.append({"task": task, "seed": seed, **timing})
            for name, (_, y, _) in splits.items():
                per_seed[name][seed] = common.metrics_for(task, y, preds[name])
                predictions[name][seed] = preds[name]
            print(f"[{task}] seed {seed}: " + ", ".join(
                f"{n} {common.primary_metric(task)}={per_seed[n][seed][common.primary_metric(task)]:.4f}"
                for n in splits) + f" fit {timing['fit_s']:.1f}s", flush=True)

        report[task] = {"config": config, "rows": {"train": len(Xtr), **{n: len(p[0]) for n, p in splits.items()}},
                        "test_input_sha256": meta_te["input_sha256"], "splits": {}}
        for name, (_, y, ids) in splits.items():
            constant = common.constant_prediction(task, ytr, len(y))
            baseline = common.metrics_for(task, y, constant)
            mean, sd = summarize(per_seed[name])
            report[task]["splits"][name] = {
                "tabpfn_v2": {"per_seed": {str(s): m for s, m in per_seed[name].items()},
                              "mean": mean, "sd": sd},
                "constant": baseline,
                "constant_value": float(constant[0]),
            }
            for seed, metrics in per_seed[name].items():
                rows.append({"task": task, "split": name, "model": "tabpfn_v2", "seed": str(seed), **metrics})
            rows.append({"task": task, "split": name, "model": "tabpfn_v2", "seed": "mean", **mean})
            rows.append({"task": task, "split": name, "model": "tabpfn_v2", "seed": "sd", **sd})
            rows.append({"task": task, "split": name, "model": "constant", "seed": "none", **baseline})

            frame = pd.DataFrame({"clump_id": ids.astype(str), "y": y.to_numpy()})
            for seed in common.SEEDS:
                if task == "regression":
                    frame[f"raw_seed{seed}"] = predictions[name][seed]
                    frame[f"pred_seed{seed}"] = np.clip(predictions[name][seed], *common.CLIP)
                else:
                    frame[f"prob_seed{seed}"] = predictions[name][seed]
            frame["constant"] = constant
            frame.to_csv(args.out / f"predictions_{task}_{name}.csv", index=False)

    pd.DataFrame(rows).to_csv(args.out / "metrics.csv", index=False)
    common.save_json(args.out / "metrics.json", report)
    timing = pd.DataFrame(timing_rows)
    timing["total_s"] = timing[[c for c in timing.columns if c.endswith("_s")]].sum(axis=1)
    timing.to_csv(args.out / "timing.csv", index=False)
    print(f"Total fit+predict wall-clock: {timing.total_s.sum():.1f} s")


if __name__ == "__main__":
    main()
