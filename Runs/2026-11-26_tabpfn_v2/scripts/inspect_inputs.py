"""Row counts and finite-value check of the TRAIN and VALIDATION feature matrices (no labels used).

TabPFN rejects +/-inf; the loader's log-flux colours can produce them. This reports NaN and
infinity counts per feature for every task so any needed handling is decided before selection.

    python Runs/2026-11-26_tabpfn_v2/scripts/inspect_inputs.py [--root DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=common.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=common.RUN_DIR / "outputs" / "input_check.json")
    args = parser.parse_args()
    report = {}
    for task in common.TASKS:
        report[task] = {}
        for partition in ("train", "validation"):
            X, y, ids, meta = common.load(args.root, task, partition)
            values = X.to_numpy(dtype=float)
            report[task][partition] = {
                "rows": len(X), "features": list(X.columns),
                "nan_by_feature": {c: int(v) for c, v in X.isna().sum().items()},
                "inf_by_feature": {c: int(v) for c, v in zip(X.columns, np.isinf(values).sum(axis=0))},
                "rows_with_any_nan": int(X.isna().any(axis=1).sum()),
                "loader_input_sha256": meta["input_sha256"],
            }
            print(task, partition, len(X), "inf total:", int(np.isinf(values).sum()),
                  "nan total:", int(X.isna().sum().sum()), flush=True)
    common.save_json(args.out, report)


if __name__ == "__main__":
    main()
