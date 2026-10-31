from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import yaml
from astropy.coordinates import SkyCoord
import astropy.units as u

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
cfg = yaml.safe_load((RUN / "matching_config_g3.yaml").read_text())
def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()
original = json.loads((RUN / "original_sha256.json").read_text())
for path, expected in original.items():
    assert digest(path) == expected, f"Historical file changed: {path}"
outputs = {}
for path in sorted((RUN / "crossmatch").rglob("*.parquet")):
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows:
        next(pf.iter_batches(batch_size=8, columns=pf.schema.names[:2]))
    outputs[str(path.relative_to(RUN))] = pf.metadata.num_rows
lookup = {}
for name, spec in cfg["surveys"].items():
    df = pd.read_parquet(RUN / "crossmatch/unique_survey_detections" / (spec["slug"]+".parquet"),
                         columns=[spec["id"], spec["ra"], spec["dec"]])
    assert df[spec["id"]].is_unique and len(df) == spec["expected_unique"]
    df.index = df[spec["id"]].astype(str)
    lookup[name] = df
accepted = pd.read_parquet(RUN / "crossmatch/provisionally_accepted_associations.parquet")
diagnostics = pd.read_csv(RUN / "crossmatch/threshold_diagnostics.csv")
controls = pd.read_csv(RUN / "crossmatch/chance_match_diagnostics.csv")
assert len(diagnostics) == len(cfg["pairs"]) * len(cfg["thresholds_arcsec"])
assert len(controls) == len(diagnostics) * len(cfg["control_shifts_arcsec"])
expected_shifts = {tuple(s) for s in cfg["control_shifts_arcsec"]}
for _, rows in controls.groupby(["pair","radius_arcsec"]):
    assert set(zip(rows.shift_east_arcsec, rows.shift_north_arcsec)) == expected_shifts
    assert len(rows) == len(expected_shifts)
separation_errors = []
pair_counts = {}
for pair, rule in cfg["proposed_pair_policy"].items():
    subset = accepted[accepted.pair == pair]
    diagnostic = diagnostics[(diagnostics.pair == pair) & (diagnostics.radius_arcsec == rule["radius_arcsec"])].iloc[0]
    assert len(subset) == diagnostic.strict_primary_primary_reciprocal
    assert (subset.separation_arcsec <= rule["radius_arcsec"]).all()
    assert subset.mutual_nearest.all() and not subset.possible_blend.any()
    assert not subset.left_candidate_only_outside_ellipse.any() and not subset.right_candidate_only_outside_ellipse.any()
    assert subset.left_source_id.is_unique and subset.right_source_id.is_unique
    left, right = pair.split("__")
    samples = subset.iloc[np.linspace(0, len(subset)-1, min(20,len(subset)), dtype=int)]
    ls, rs = cfg["surveys"][left], cfg["surveys"][right]
    l = lookup[left].loc[samples.left_source_id.astype(str)]
    r = lookup[right].loc[samples.right_source_id.astype(str)]
    sep = SkyCoord(l[ls["ra"]].to_numpy()*u.deg,l[ls["dec"]].to_numpy()*u.deg).separation(
        SkyCoord(r[rs["ra"]].to_numpy()*u.deg,r[rs["dec"]].to_numpy()*u.deg)).arcsec
    err = np.abs(sep-samples.separation_arcsec.to_numpy())
    assert np.all(err < 1e-7)
    separation_errors.extend(err.tolist())
    pair_counts[pair] = len(subset)
review = json.loads((ROOT / "Reviews/2026-10-20_g3_manual_clump_review/validation.json").read_text())
assert review["status"] == "passed"
manifest = json.loads((ROOT / "Reviews/2026-10-20_g3_manual_clump_review/image_manifest.json").read_text())
for entry in manifest:
    assert digest(entry["path"]) == entry["sha256"]
web_checks = {}
for name in ["javascript_validation.json", "link_validation.json", "http_validation.json"]:
    check = json.loads((ROOT / "Reviews/2026-10-20_g3_manual_clump_review" / name).read_text())
    assert check["status"] == "passed"
    web_checks[name] = check
result = {"status":"passed", "historical_files_sha256_unchanged":len(original),
          "run_script_sha256":{str(p.relative_to(RUN)):digest(p) for p in sorted((RUN / "scripts").glob("*.py"))},
          "configuration_sha256":digest(RUN / "matching_config_g3.yaml"),
          "parquet_readbacks":outputs, "accepted_pairs":pair_counts,
          "threshold_diagnostic_rows":len(diagnostics), "shifted_control_rows":len(controls),
          "cached_image_sha256_checks":len(manifest),
          "independent_separations_checked":len(separation_errors),
          "max_separation_error_arcsec":max(separation_errors),
          "review_validation":review,
          "web_checks":web_checks,
          "browser_QA":"Static HTML/JS and local HTTP checked separately; no rendered browser QA claimed."}
(RUN / "final_validation.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
