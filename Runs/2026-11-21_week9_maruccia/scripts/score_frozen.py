"""Restore selected cell D estimators, verify validation replay, then score held-out data."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from run import ROOT, digest, disjoint, load_split, new_directory, save_json, score


def main(snapshot, output):
    manifest = json.loads((snapshot / "SHA256.json").read_text())
    for name, expected in manifest.items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    if digest(Path(__file__).with_name("data.py")) != manifest["scripts/data.py"]:
        raise ValueError("Use the frozen data loader.")
    restored = []
    for sweep in ("cell_D_sweep_v1", "cell_D_presence_v1"):
        base = snapshot / sweep
        receipt = json.loads((base / "sweep.json").read_text())
        for key, selected in receipt["selected"].items():
            task = key.split("_", 1)[0]
            config = dict(cell="D", buffer=0, feature_set="base", task=task)
            train = load_split(ROOT, "train", **config)
            val = load_split(ROOT, "validation", **config)
            model = joblib.load(base / (key + ".joblib"))
            seed = selected["model"]["seed"]
            saved = pd.read_csv(base / f"{key}_{selected['setting']}_{seed}.csv", dtype={"clump_id":"string"})
            if not saved.clump_id.equals(val[2]):
                raise ValueError("Validation IDs differ from frozen selection")
            np.testing.assert_allclose(saved.observed, val[1])
            np.testing.assert_allclose(saved.predicted, model.predict(val[0]), atol=1e-8)
            if task != "regression":
                np.testing.assert_allclose(saved.probability_class_1, model.predict_proba(val[0])[:, 1], atol=1e-8)
            restored.append((key, config, model, train, val))
    with new_directory(output) as staged:
        report = {"frozen_manifest_sha256":digest(snapshot / "SHA256.json"), "models":{}}
        for key, config, model, train, val in restored:
            test = load_split(ROOT, "test", allow_test=True, **config)
            disjoint(train, test)
            disjoint(val, test)
            entry = {"validation_rows":len(val[1]), "test_rows":len(test[1]), "test_input":test[-1]}
            for name, split in (("validation",val),("test",test)):
                entry[name] = score(model, split, staged / f"{key}_{name}.csv", config["task"])
            report["models"][key] = entry
        save_json(staged / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.snapshot, args.output)
