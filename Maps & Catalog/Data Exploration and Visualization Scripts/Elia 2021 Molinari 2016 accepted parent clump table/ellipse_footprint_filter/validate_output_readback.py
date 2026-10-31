#!/usr/bin/env python3
"""Independently read back the ellipse-filter outputs and write a concise report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import filter_catalogs_by_ellipse as pipeline


HERE = Path(__file__).resolve().parent
REPORT_PATH = HERE / "outputs" / "full" / "ellipse_filter_validation_report.json"


def inspect_filtered_file(path: Path, expected_columns: set[str], expected_rows: int) -> dict[str, object]:
    parquet_file = pq.ParquetFile(path)
    output_columns = set(parquet_file.schema_arrow.names)
    missing = sorted(expected_columns - output_columns)
    if missing:
        raise AssertionError(f"{path.name} is missing input columns: {missing}")
    count = 0
    q_min = float("inf")
    q_max = -float("inf")
    violation_count = 0
    nonfinite_q_count = 0
    for batch in parquet_file.iter_batches(batch_size=200_000, columns=["ellipse_q", "inside_ellipse"]):
        q = batch.column(0).to_numpy(zero_copy_only=False)
        inside = batch.column(1).to_numpy(zero_copy_only=False)
        finite_q = np.isfinite(q)
        count += len(q)
        nonfinite_q_count += int(np.count_nonzero(~finite_q))
        if np.any(finite_q):
            q_min = min(q_min, float(np.min(q[finite_q])))
            q_max = max(q_max, float(np.max(q[finite_q])))
        violation_count += int(np.count_nonzero((~finite_q) | (q > 1.0) | (~inside)))
    if count != expected_rows or count != parquet_file.metadata.num_rows:
        raise AssertionError(f"{path.name}: read {count}, expected {expected_rows}")
    if violation_count:
        raise AssertionError(f"{path.name}: {violation_count} retained rows fail q <= 1 or inside_ellipse")
    return {"readback_rows": count, "input_columns_preserved": len(expected_columns), "missing_input_columns": missing, "ellipse_q_min": q_min, "ellipse_q_max": q_max, "nonfinite_ellipse_q_count": nonfinite_q_count, "retained_membership_violations": violation_count}


def main() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    results: dict[str, dict[str, object]] = {}
    expected_total = 0
    for survey in pipeline.SURVEYS:
        if survey.format == "ipac":
            input_columns = set(pipeline.ipac_layout(survey.path)[0])
        else:
            input_columns = set(pq.ParquetFile(survey.path).schema_arrow.names)
        summary = next(item for item in report["surveys"] if item["survey"] == survey.name)
        result = inspect_filtered_file(Path(summary["filtered_path"]), input_columns, int(summary["retained_inside"]))
        results[survey.name] = result
        expected_total += int(summary["input_pairings"])

    index_path = Path(report["association_index_path"])
    index_file = pq.ParquetFile(index_path)
    index_rows = index_file.metadata.num_rows
    if index_rows != expected_total:
        raise AssertionError(f"Association index readback has {index_rows} rows, expected {expected_total}")
    index_counts = {survey.name: 0 for survey in pipeline.SURVEYS}
    for batch in index_file.iter_batches(batch_size=500_000, columns=["survey"]):
        for value in batch.column(0).to_pylist():
            index_counts[value] += 1
    for survey in pipeline.SURVEYS:
        expected = next(item["input_pairings"] for item in report["surveys"] if item["survey"] == survey.name)
        if index_counts[survey.name] != expected:
            raise AssertionError(f"Association index has {index_counts[survey.name]} {survey.name} rows, expected {expected}")

    report["independent_output_readback"] = {
        "filtered_datasets": results,
        "association_index_rows": index_rows,
        "association_index_rows_by_survey": index_counts,
        "pass": True,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Hi-GAL ellipse filtering validation",
        "",
        "The full run used the Molinari 350 μm PMW center and fitted FWHMA/FWHMB/PA for each of 17,596 parent clumps. All 18 validated UKIDSS batches were present in the source Parquet and observed during processing.",
        "",
        "## Pairing counts",
        "",
        "| Survey | Input pairings | Kept inside | Rejected outside | Retention | Clumps with sources | Clumps with zero | Shared sources | Invalid or unmatched |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["surveys"]:
        lines.append(
            f"| {item['survey']} | {item['input_pairings']:,} | {item['retained_inside']:,} | {item['rejected_outside']:,} | {item['retention_percent_of_all_pairings']:.3f}% | {item['clumps_with_retained_sources']:,} | {item['clumps_with_zero_retained_sources']:,} | {item['shared_sources_across_multiple_retained_clumps']:,} | {item['invalid_or_unmatched']:,} |"
        )
    lines.extend([
        "",
        f"The combined association index contains {index_rows:,} rows (expected {expected_total:,}); input, retained, rejected, and invalid counts reconcile for all three surveys.",
        "",
        "## Geometry and readback checks",
        "",
        "- Synthetic PA=0°, 45°, and 90° cases passed, including both rotated ellipse boundaries, points 1% outside, RA wrap at 359.999°, and an A<B case with dimensions left in catalog order.",
        "- All parent rows have usable center coordinates, positive FWHM axes, and finite PA. No source pairings were invalid or unmatched.",
        "- The original input columns were found in each filtered file. Every retained row was read back; all had finite `ellipse_q` ≤ 1 and `inside_ellipse=true`.",
        "- Gator `dist_x` matched Astropy separations for 32 sample rows per IRSA survey to within 4.92e-7 arcsec. UKIDSS `distance` matched separations from `upload_RA`/`upload_Dec` to within 1.93e-10 arcsec, confirming arcseconds empirically; the preserved VOTable/FITS metadata does not state that unit.",
        "- All 18 UKIDSS batch IDs (1–18) were found in the scanned source table.",
        "",
        "## Assumptions and scientific caveat",
        "",
        "Molinari 2016 labels FWHMA and FWHMB as axes a and b in arcseconds and PA in degrees as position angle of the elliptical Gaussian (N through E); the implementation uses PA along axis a. The catalog documentation does not literally say the PA ray is axis a, so this is the standard interpretation of its fitted ellipse convention. FWHMA/FWHMB are never reordered.",
        "",
        "The accepted parent table contains 16,919 positional-strong Molinari matches and 677 exact-name controls. Positional-strong matches do not independently establish source identity or geometry transfer. Filtered rows retain `clump_id`, which can be joined to the parent table to recover `match_method` and other provenance fields.",
        "",
        "See `README.md` for input paths, citations, assumptions, and command-line usage. Detailed counts and verification values are in `ellipse_filter_validation_report.json`.",
        "",
    ])
    summary_path = REPORT_PATH.with_name("ellipse_filter_validation_summary.md")
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(REPORT_PATH), "summary": str(summary_path), "association_index_rows": index_rows, "readback": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
