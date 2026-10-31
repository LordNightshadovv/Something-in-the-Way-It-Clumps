#!/usr/bin/env python3
"""Profile 350 um FWHMA sizes in the Molinari et al. (2016) Hi-GAL catalog."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

MPL_CACHE = Path("/private/tmp/higalpmw-matplotlib-cache")
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(MPL_CACHE))
os.environ.setdefault("FONTCONFIG_CACHE", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[3]
CATALOG = (
    ROOT
    / "Maps & Catalog"
    / "Catalogs"
    / "HI-GAL CSC (Molinari 2016)"
    / "J_A+A_591_A149_higalpmw.fits"
)
OUT = Path(__file__).resolve().parent / "outputs"


def decode(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("ascii", errors="replace").strip()
    return str(value).strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with fits.open(CATALOG, memmap=True) as hdul:
        table_hdu = hdul[1]
        data = table_hdu.data
        names = set(data.names)
        required = {
            "FWHMA", "FWHMB", "Name", "Source", "rowid", "RAJ2000", "DEJ2000",
            "fitst", "Constr", "Guess", "Group", "Ncomp", "Clump", "NCont",
            "Chi2O", "Xwin", "Ywin",
        }
        missing = required.difference(names)
        if missing:
            raise ValueError(f"Required catalog fields are absent: {sorted(missing)}")
        all_rows = len(data)
        major = np.asarray(data["FWHMA"], dtype=float)
        minor = np.asarray(data["FWHMB"], dtype=float)
        valid = np.isfinite(major) & (major > 0)
        indices = np.flatnonzero(valid)
        x = major[valid]
        axis_valid = valid & np.isfinite(minor) & (minor > 0)
        axis_indices = np.flatnonzero(axis_valid)
        longest_axis = np.maximum(major, minor)
        longest_x = longest_axis[axis_valid]
        if not x.size:
            raise ValueError("No finite, positive FWHMA values found")

        # NumPy's default linear (Hyndman-Fan type 7) interpolation is explicit here.
        q1, med, q3 = (float(v) for v in np.quantile(x, [0.25, 0.50, 0.75], method="linear"))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        non_outlier = x[(x >= lower_fence) & (x <= upper_fence)]
        upper_mask = x > upper_fence
        lower_mask = x < lower_fence
        upper_idx = indices[upper_mask]
        sorted_order = np.argsort(major[upper_idx])[::-1]
        upper_idx = upper_idx[sorted_order]
        lower_whisker = float(np.min(non_outlier))
        upper_whisker = float(np.max(non_outlier))

        axis_q1, axis_med, axis_q3 = (
            float(v) for v in np.quantile(longest_x, [0.25, 0.50, 0.75], method="linear")
        )
        axis_iqr = axis_q3 - axis_q1
        axis_lower_fence = axis_q1 - 1.5 * axis_iqr
        axis_upper_fence = axis_q3 + 1.5 * axis_iqr
        axis_non_outlier = longest_x[
            (longest_x >= axis_lower_fence) & (longest_x <= axis_upper_fence)
        ]
        axis_upper_mask = longest_x > axis_upper_fence
        axis_upper_idx = axis_indices[axis_upper_mask]
        axis_upper_idx = axis_upper_idx[np.argsort(longest_axis[axis_upper_idx])[::-1]]
        axis_largest_non_outlier = float(np.max(axis_non_outlier))

        percentile_levels = [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 99.99]
        percentile_values = np.quantile(x, np.array(percentile_levels) / 100.0, method="linear")

        def text_column(field: str) -> list[str]:
            return [decode(v) for v in data[field]]

        names_col = text_column("Name")
        sources_col = text_column("Source")
        guesses_col = text_column("Guess")
        groups_col = text_column("Group")
        fit_status = np.asarray(data["fitst"], dtype=int)
        constraints = np.asarray(data["Constr"], dtype=int)
        ncomp = np.asarray(data["Ncomp"], dtype=int)
        clump = np.asarray(data["Clump"], dtype=int)
        ncont = np.asarray(data["NCont"], dtype=int)
        chi2o = np.asarray(data["Chi2O"], dtype=float)
        xwin = np.asarray(data["Xwin"], dtype=int)
        ywin = np.asarray(data["Ywin"], dtype=int)
        minor_finite = np.isfinite(minor)
        axis_inverted = minor_finite & (major < minor)
        axis_ratio = np.full(all_rows, np.nan)
        ratio_valid = minor_finite & (major > 0) & (minor > 0)
        axis_ratio[ratio_valid] = major[ratio_valid] / minor[ratio_valid]

        # The requested FWHMA-only safe radius is rounded to 5 arcsec, then
        # widened if needed to cover the numerically longer fitted axis among
        # the FWHMA non-outlier population.
        fwhma_radius_rounded = float(math.ceil((upper_whisker / 2.0) / 5.0) * 5.0)
        longest_non_outlier = longest_axis[indices[(~upper_mask) & axis_valid[indices]]]
        longest_nonoutlier_radius = float(np.max(longest_non_outlier) / 2.0)
        common_radius = float(math.ceil(longest_nonoutlier_radius / 5.0) * 5.0)
        over_55_nonoutlier_idx = indices[(~upper_mask) & axis_valid[indices] & (longest_axis[indices] > 110.0)]
        requires_larger_radius_idx = indices[axis_valid[indices] & (longest_axis[indices] / 2.0 > common_radius)]
        requires_larger_radius_idx = requires_larger_radius_idx[
            np.argsort(longest_axis[requires_larger_radius_idx])[::-1]
        ]

        def source_identity(i: int) -> dict:
            return {
                "catalog_rowid": int(data["rowid"][i]),
                "source_id": sources_col[i],
                "designation": names_col[i],
            }

        invalid_records = []
        for i in np.flatnonzero(~valid):
            invalid_records.append({
                **source_identity(int(i)),
                "FWHMA_arcsec": float(major[i]),
                "FWHMB_arcsec": float(minor[i]),
                "e_FWHMA_arcsec": float(data["e_FWHMA"][i]),
                "e_FWHMB_arcsec": float(data["e_FWHMB"][i]),
                "fitst": int(fit_status[i]),
                "Constr": int(constraints[i]),
                "Guess": guesses_col[i],
                "Ncomp": int(ncomp[i]),
                "Chi2O": float(chi2o[i]) if np.isfinite(chi2o[i]) else None,
            })

        def selected_counter(values, row_idx):
            return dict(sorted(Counter(str(values[i]) for i in row_idx).items()))

        def row_record(i: int, rank: int | None = None, rank_field: str = "descending_FWHMA_rank") -> dict:
            fwhm = float(major[i])
            row = {
                "catalog_rowid": int(data["rowid"][i]),
                "source_id": sources_col[i],
                "designation": names_col[i],
                "ra_j2000_deg": float(data["RAJ2000"][i]),
                "dec_j2000_deg": float(data["DEJ2000"][i]),
                "FWHMA_arcsec": fwhm,
                "half_FWHMA_search_radius_arcsec": fwhm / 2.0,
                "FWHMB_arcsec": float(minor[i]) if np.isfinite(minor[i]) else None,
                "longer_fitted_axis_arcsec": float(longest_axis[i]) if np.isfinite(longest_axis[i]) else None,
                "half_longer_axis_search_radius_arcsec": float(longest_axis[i] / 2.0) if np.isfinite(longest_axis[i]) else None,
                "FWHMA_over_FWHMB": float(axis_ratio[i]) if np.isfinite(axis_ratio[i]) else None,
                "fitst": int(fit_status[i]),
                "Constr": int(constraints[i]),
                "Constr4_catalog_higher_unreliability": bool(constraints[i] == 4),
                "exceeds_55_arcsec_FWHMA_radius": bool(fwhm / 2.0 > 55.0),
                "exceeds_recommended_common_radius": bool(longest_axis[i] / 2.0 > common_radius),
                "Guess": guesses_col[i],
                "Group": groups_col[i],
                "Ncomp": int(ncomp[i]),
                "Clump": int(clump[i]),
                "NCont": int(ncont[i]),
                "Chi2O": float(chi2o[i]) if np.isfinite(chi2o[i]) else None,
                "Xwin_half_width_pix": int(xwin[i]),
                "Ywin_half_width_pix": int(ywin[i]),
                "axis_a_smaller_than_axis_b": bool(axis_inverted[i]),
            }
            if rank is not None:
                row[rank_field] = rank
            tags = []
            if fit_status[i] == 0:
                tags.append("fit convergence failed (fitst=0)")
            elif fit_status[i] == 3:
                tags.append("maximum fit iterations reached (fitst=3)")
            elif fit_status[i] == 4:
                tags.append("fit problem due to initial guess (fitst=4)")
            if constraints[i] == 4:
                tags.append("Constr=4: catalog says source flux has higher unreliability because centre/size reached fit limit")
            if axis_inverted[i]:
                tags.append("FWHMA less than FWHMB")
            if fit_status[i] == 2:
                tags.append("fit converged with initial accuracy set too low")
            if fwhm >= 119.0:
                tags.append("near-120-arcsec tail; inspect fit/image context")
            row["review_flags"] = "; ".join(tags)
            return row

        qstats = {
            f"p{str(level).replace('.', '_')}": float(value)
            for level, value in zip(percentile_levels, percentile_values)
        }
        # FWHMA and FWHMB are the catalog's named axes a and b, but a is not
        # numerically the longer axis for every row. Keep the requested FWHMA
        # profile and separately profile max(a,b) for major-axis/radius safety.
        axis_percentiles = np.quantile(longest_x, np.array(percentile_levels) / 100.0, method="linear")
        axis_qstats = {
            f"p{str(level).replace('.', '_')}": float(value)
            for level, value in zip(percentile_levels, axis_percentiles)
        }
        summary = {
            "catalog": str(CATALOG.relative_to(ROOT)),
            "catalog_reference": "Molinari et al. 2016, CDS/VizieR J/A+A/591/A149, higalpmw",
            "catalog_table_rows": all_rows,
            "valid_source_definition": "finite and strictly positive FWHMA",
            "valid_source_count": int(x.size),
            "invalid_FWHMA_count": int((~valid).sum()),
            "invalid_FWHMA_nonfinite_count": int((~np.isfinite(major)).sum()),
            "invalid_FWHMA_zero_count": int((major == 0).sum()),
            "invalid_FWHMA_negative_count": int((major < 0).sum()),
            "fwhma_column": "FWHMA",
            "fwhma_unit": "arcsec",
            "fwhma_metadata_definition": "Full width at half maximum of source along axis a of fitted elliptical Gaussian, as determined by fitting engine",
            "major_axis_column_caveat": "The metadata defines FWHMA along axis a and FWHMB along axis b, but does not guarantee FWHMA is numerically the larger width. In the local catalog FWHMA < FWHMB for 58,425 valid rows (36.1%). Thus FWHMA-only statistics are reported as requested; max(FWHMA,FWHMB) is separately reported as the numeric longer-axis measure.",
            "quartile_method": "NumPy quantile method=linear (Hyndman-Fan type 7)",
            "upper_outlier_rule": "FWHMA > Q3 + 1.5 * IQR",
            "Q1_arcsec": q1,
            "median_arcsec": med,
            "Q3_arcsec": q3,
            "IQR_arcsec": iqr,
            "lower_outlier_threshold_arcsec": lower_fence,
            "upper_outlier_threshold_arcsec": upper_fence,
            "lower_outlier_count": int(lower_mask.sum()),
            "upper_outlier_count": int(upper_mask.sum()),
            "largest_non_outlier_FWHMA_arcsec": upper_whisker,
            "largest_non_outlier_half_FWHMA_arcsec": upper_whisker / 2.0,
            "lower_whisker_observed_FWHMA_arcsec": lower_whisker,
            "upper_whisker_observed_FWHMA_arcsec": upper_whisker,
            "minimum_FWHMA_arcsec": float(np.min(x)),
            "maximum_FWHMA_arcsec": float(np.max(x)),
            "percentiles_arcsec": qstats,
            "fit_status_counts_all_valid": selected_counter(fit_status, indices),
            "fit_status_counts_upper_outliers": selected_counter(fit_status, upper_idx),
            "Constr_counts_all_valid": selected_counter(constraints, indices),
            "Constr_counts_upper_outliers": selected_counter(constraints, upper_idx),
            "Constr_counts_top_50_FWHMA_outliers": selected_counter(constraints, upper_idx[:50]),
            "Constr4_higher_unreliability_all_valid_count": int(np.count_nonzero(constraints[indices] == 4)),
            "Constr4_higher_unreliability_upper_outlier_count": int(np.count_nonzero(constraints[upper_idx] == 4)),
            "fitst_counts_top_50_FWHMA_outliers": selected_counter(fit_status, upper_idx[:50]),
            "FWHMA_upper_outliers_at_or_above_119_arcsec_count": int(np.count_nonzero(major[upper_idx] >= 119.0)),
            "exact_maximum_FWHMA_value_count": int(np.count_nonzero(major[valid] == np.max(x))),
            "FWHMA_upper_outliers_at_or_above_119_arcsec_Constr_counts": selected_counter(
                constraints, upper_idx[major[upper_idx] >= 119.0]
            ),
            "invalid_FWHMA_rows": invalid_records,
            "FWHMA_less_than_FWHMB_all_valid_count": int(np.count_nonzero(axis_inverted[indices])),
            "FWHMA_less_than_FWHMB_all_valid_fraction": float(np.count_nonzero(axis_inverted[indices]) / len(indices)),
            "FWHMA_less_than_FWHMB_upper_outlier_count": int(np.count_nonzero(axis_inverted[upper_idx])),
            "nonpositive_or_nonfinite_FWHMB_all_rows_count": int(np.count_nonzero((~minor_finite) | (minor <= 0))),
            "FWHMA_less_than_FWHMB_metadata_note": "FWHMA/FWHMB name the fitted axes a/b, not consistently the numerical major/minor widths; no swapping is performed in FWHMA-only statistics.",
            "longer_fitted_axis_metric": "max(FWHMA,FWHMB) for rows where both widths are finite and positive",
            "longer_fitted_axis_valid_count": int(axis_valid.sum()),
            "longer_fitted_axis_Q1_arcsec": axis_q1,
            "longer_fitted_axis_median_arcsec": axis_med,
            "longer_fitted_axis_Q3_arcsec": axis_q3,
            "longer_fitted_axis_IQR_arcsec": axis_iqr,
            "longer_fitted_axis_lower_outlier_threshold_arcsec": axis_lower_fence,
            "longer_fitted_axis_upper_outlier_threshold_arcsec": axis_upper_fence,
            "longer_fitted_axis_upper_outlier_count": int(axis_upper_mask.sum()),
            "longer_fitted_axis_largest_non_outlier_arcsec": axis_largest_non_outlier,
            "longer_fitted_axis_maximum_arcsec": float(np.max(longest_x)),
            "longer_fitted_axis_minimum_arcsec": float(np.min(longest_x)),
            "longer_fitted_axis_lower_whisker_arcsec": float(np.min(axis_non_outlier)),
            "longer_fitted_axis_upper_whisker_arcsec": axis_largest_non_outlier,
            "longer_fitted_axis_upper_outlier_Constr_counts": selected_counter(constraints, axis_upper_idx),
            "longer_fitted_axis_percentiles_arcsec": axis_qstats,
            "largest_longer_axis_among_FWHMA_non_outliers_arcsec": float(np.max(longest_non_outlier)),
            "largest_non_outlier_half_FWHMA_exact_radius_arcsec": float(upper_whisker / 2.0),
            "rounded_FWHMA_only_common_radius_arcsec": fwhma_radius_rounded,
            "FWHMA_nonoutliers_with_longer_axis_radius_over_55_arcsec_count": int(len(over_55_nonoutlier_idx)),
            "largest_non_outlier_half_longer_axis_exact_radius_arcsec": longest_nonoutlier_radius,
            "recommended_common_radius_arcsec": common_radius,
            "all_valid_sources_requiring_larger_radius_than_recommendation_count": int(len(requires_larger_radius_idx)),
            "upper_FWHMA_outliers_requiring_larger_radius_than_recommendation_count": int(np.count_nonzero(longest_axis[upper_idx] / 2.0 > common_radius)),
            "near_120_arcsec_tail_count": int(np.count_nonzero(major[valid] >= 119.0)),
            "near_120_arcsec_tail_exact_max_repeats": int(np.count_nonzero(major[valid] == np.max(x))),
            "radius_interpretation": "Nominal circular radius is half the full width. The FWHMA-only radius is checked against max(FWHMA,FWHMB); the recommended radius rounds upward to 5 arcsec to cover the numeric longer fitted axis among FWHMA non-outliers.",
            "Constr_interpretation": "Constr records the count of fit parameters at tolerance limits; Constr=4 is specifically documented as higher unreliability when center or sizes reached the fit engine's maximum/minimum. Constr=1–3 alone are not treated as pathological.",
            "near_120_arcsec_caveat": "Values pile up near 120 arcsec, but the catalog does not specify a universal hard cap. Treat this as a review signal, not proof that all near-120 values were clipped.",
        }
        top_fwhma_idx = indices[np.argsort(major[indices])[::-1][:10]]
        top_longest_idx = axis_indices[np.argsort(longest_axis[axis_indices])[::-1][:10]]
        summary["largest_FWHMA_sources"] = [
            row_record(int(i), rank=k + 1) for k, i in enumerate(top_fwhma_idx)
        ]
        summary["largest_numeric_longer_axis_sources"] = [
            row_record(int(i), rank=k + 1, rank_field="descending_longest_axis_rank")
            for k, i in enumerate(top_longest_idx)
        ]

        upper_rows = [row_record(int(i), rank=k + 1) for k, i in enumerate(upper_idx)]
        upper_fields = list(upper_rows[0].keys()) if upper_rows else [
            "catalog_rowid", "source_id", "designation", "FWHMA_arcsec",
            "half_FWHMA_search_radius_arcsec", "fitst", "Constr", "review_flags",
        ]
        with (OUT / "upper_outliers.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=upper_fields)
            writer.writeheader()
            writer.writerows(upper_rows)

        axis_upper_rows = [
            row_record(int(i), rank=k + 1, rank_field="descending_longest_axis_rank")
            for k, i in enumerate(axis_upper_idx)
        ]
        axis_fields = list(axis_upper_rows[0].keys()) if axis_upper_rows else upper_fields
        with (OUT / "longest_fitted_axis_upper_outliers.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=axis_fields)
            writer.writeheader()
            writer.writerows(axis_upper_rows)

        radius_fields = [
            "catalog_rowid", "source_id", "designation", "FWHMA_arcsec", "FWHMB_arcsec",
            "longer_fitted_axis_arcsec", "half_longer_axis_search_radius_arcsec",
            "recommended_common_radius_arcsec", "fitst", "Constr", "Constr4_catalog_higher_unreliability",
        ]
        radius_rows = []
        for i in requires_larger_radius_idx:
            record = row_record(int(i))
            radius_rows.append({
                "catalog_rowid": record["catalog_rowid"],
                "source_id": record["source_id"],
                "designation": record["designation"],
                "FWHMA_arcsec": record["FWHMA_arcsec"],
                "FWHMB_arcsec": record["FWHMB_arcsec"],
                "longer_fitted_axis_arcsec": record["longer_fitted_axis_arcsec"],
                "half_longer_axis_search_radius_arcsec": record["half_longer_axis_search_radius_arcsec"],
                "recommended_common_radius_arcsec": common_radius,
                "fitst": record["fitst"],
                "Constr": record["Constr"],
                "Constr4_catalog_higher_unreliability": record["Constr4_catalog_higher_unreliability"],
            })
        with (OUT / "larger_radius_single_object_searches.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=radius_fields)
            writer.writeheader()
            writer.writerows(radius_rows)

        longer_axis_checks = [
            row_record(int(i), rank=k + 1, rank_field="descending_longest_axis_rank")
            for k, i in enumerate(over_55_nonoutlier_idx)
        ]
        longer_axis_fields = list(longer_axis_checks[0].keys()) if longer_axis_checks else upper_fields
        with (OUT / "nonoutlier_longer_axis_over_55_arcsec.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=longer_axis_fields)
            writer.writeheader()
            writer.writerows(longer_axis_checks)

        # Prioritize only evidence-based fit concerns and a few largest records.
        priority_idx = list(dict.fromkeys([
            *upper_idx[constraints[upper_idx] == 4].tolist(),
            *upper_idx[fit_status[upper_idx] == 3].tolist(),
            *upper_idx[:5].tolist(),
        ]))
        priority_rows = [row_record(int(i)) for i in priority_idx]
        priority_fields = list(priority_rows[0].keys()) if priority_rows else upper_fields
        with (OUT / "priority_tail_review.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=priority_fields)
            writer.writeheader()
            writer.writerows(priority_rows)

        tail_n = min(50, len(upper_idx))
        tail_rows = [row_record(int(i), rank=k + 1) for k, i in enumerate(upper_idx[:tail_n])]
        tail_fields = list(tail_rows[0].keys()) if tail_rows else upper_fields
        with (OUT / "extreme_tail_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=tail_fields)
            writer.writeheader()
            writer.writerows(tail_rows)

        with (OUT / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")

        # Plot uses linear-value quartiles and Tukey whiskers. The left panel
        # makes the central distribution readable; the right shows the full tail.
        fig, (ax_zoom, ax_full) = plt.subplots(1, 2, figsize=(13.4, 5.1), constrained_layout=True)
        all_fliers = x[(x < lower_fence) | (x > upper_fence)].tolist()
        zoom_fliers = x[(x < lower_fence) | ((x > upper_fence) & (x <= upper_fence * 1.25))].tolist()
        stats_full = [{
            "label": "All valid FWHMA",
            "whislo": lower_whisker,
            "q1": q1,
            "med": med,
            "q3": q3,
            "whishi": upper_whisker,
            "fliers": all_fliers,
        }]
        stats_zoom = [{**stats_full[0], "fliers": zoom_fliers}]
        box_options = dict(vert=False, showfliers=True, patch_artist=True,
               boxprops={"facecolor": "#b7d7e8", "edgecolor": "#28536b", "linewidth": 1.4},
               medianprops={"color": "#9d3c27", "linewidth": 2},
               whiskerprops={"color": "#28536b", "linewidth": 1.4},
               capprops={"color": "#28536b", "linewidth": 1.4},
               flierprops={"marker": ".", "markersize": 2.0, "markerfacecolor": "#a44731",
                           "markeredgecolor": "#a44731", "alpha": 0.45})
        ax_zoom.bxp(stats_zoom, **box_options)
        ax_full.bxp(stats_full, **box_options)
        ax_zoom.set_xlim(left=0, right=max(upper_fence * 1.25, upper_whisker * 1.05))
        ax_full.set_xscale("log")
        ax_zoom.set_xlabel("FWHMA (arcsec; linear scale)")
        ax_full.set_xlabel("FWHMA (arcsec; log scale)")
        ax_zoom.set_title("Whisker and near-tail zoom")
        ax_full.set_title("Full valid range")
        for axis in (ax_zoom, ax_full):
            axis.axvline(upper_fence, color="#613e8c", linestyle="--", linewidth=1.2,
                         label=f"Upper fence = {upper_fence:.2f} arcsec")
            axis.grid(axis="x", which="both", alpha=0.22)
            axis.legend(loc="lower right", fontsize=8)
        ax_zoom.set_ylabel("Tukey box plot")
        ax_full.set_yticks([])
        ax_zoom.text(
            0.99, 0.97,
            f"n = {x.size:,}\nQ1 = {q1:.2f}\nMedian = {med:.2f}\nQ3 = {q3:.2f}\n"
            f"IQR = {iqr:.2f}\nUpper outliers = {upper_mask.sum():,}\n"
            f"Largest in whisker = {upper_whisker:.2f} arcsec",
            transform=ax_zoom.transAxes, va="top", ha="right", fontsize=8,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.92,
                  "edgecolor": "#9aaab2"},
        )
        ax_zoom.text(
            0.01, 0.03,
            "Whiskers: observed values inside Q1 − 1.5×IQR and Q3 + 1.5×IQR.",
            transform=ax_zoom.transAxes, va="bottom", ha="left", fontsize=7.5, color="#394b54",
        )
        fig.savefig(OUT / "fwhma_boxplot.png", dpi=200)
        fig.savefig(OUT / "fwhma_boxplot.svg")
        plt.close(fig)

        # Supplemental plot for the numeric longer of the two fitted widths.
        axis_lower_whisker = float(np.min(axis_non_outlier))
        axis_all_fliers = longest_x[
            (longest_x < axis_lower_fence) | (longest_x > axis_upper_fence)
        ].tolist()
        axis_zoom_fliers = longest_x[
            (longest_x < axis_lower_fence)
            | ((longest_x > axis_upper_fence) & (longest_x <= axis_upper_fence * 1.25))
        ].tolist()
        axis_stats = [{
            "label": "Numeric longer fitted axis",
            "whislo": axis_lower_whisker,
            "q1": axis_q1,
            "med": axis_med,
            "q3": axis_q3,
            "whishi": axis_largest_non_outlier,
            "fliers": axis_all_fliers,
        }]
        axis_zoom_stats = [{**axis_stats[0], "fliers": axis_zoom_fliers}]
        fig, (axis_zoom, axis_full) = plt.subplots(1, 2, figsize=(13.4, 5.1), constrained_layout=True)
        axis_zoom.bxp(axis_zoom_stats, **box_options)
        axis_full.bxp(axis_stats, **box_options)
        axis_zoom.set_xlim(left=0, right=max(axis_upper_fence * 1.25, axis_largest_non_outlier * 1.05))
        axis_full.set_xscale("log")
        axis_zoom.set_xlabel("max(FWHMA, FWHMB) (arcsec; linear scale)")
        axis_full.set_xlabel("max(FWHMA, FWHMB) (arcsec; log scale)")
        axis_zoom.set_title("Whisker and near-tail zoom")
        axis_full.set_title("Full valid range")
        for axis in (axis_zoom, axis_full):
            axis.axvline(axis_upper_fence, color="#613e8c", linestyle="--", linewidth=1.2,
                         label=f"Upper fence = {axis_upper_fence:.2f} arcsec")
            axis.grid(axis="x", which="both", alpha=0.22)
            axis.legend(loc="lower right", fontsize=8)
        axis_zoom.set_ylabel("Tukey box plot")
        axis_full.set_yticks([])
        axis_zoom.text(
            0.99, 0.97,
            f"n = {longest_x.size:,}\nQ1 = {axis_q1:.2f}\nMedian = {axis_med:.2f}\n"
            f"Q3 = {axis_q3:.2f}\nIQR = {axis_iqr:.2f}\nUpper outliers = {axis_upper_mask.sum():,}\n"
            f"Largest in whisker = {axis_largest_non_outlier:.2f} arcsec",
            transform=axis_zoom.transAxes, va="top", ha="right", fontsize=8,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.92,
                  "edgecolor": "#9aaab2"},
        )
        axis_zoom.text(
            0.01, 0.97,
            "Box and 1.5×IQR use linear widths.",
            transform=axis_zoom.transAxes, va="top", ha="left", fontsize=7.5, color="#394b54",
        )
        fig.savefig(OUT / "longest_fitted_axis_boxplot.png", dpi=200)
        fig.savefig(OUT / "longest_fitted_axis_boxplot.svg")
        plt.close(fig)

        notes = [
            "# Hi-GAL 350 µm fitted source widths",
            "",
            f"Source file: `{summary['catalog']}` (read-only).",
            f"Catalog rows: {all_rows:,}; finite positive FWHMA values analyzed: {x.size:,}; invalid FWHMA values: {(~valid).sum():,}.",
            "",
            "## Column and unit verification",
            "The exact catalog field analyzed for the requested distribution is `FWHMA` (FITS column 20): `TUNIT20=arcsec`, and its embedded `TCOMM20` defines it as the full width at half maximum along fitted ellipse axis a. The CDS ReadMe gives the same field, unit, and definition for `higalpmw.dat`.",
            f"A catalog semantics issue affects the phrase “major axis”: metadata calls the fields axes a and b, but {summary['FWHMA_less_than_FWHMB_all_valid_count']:,}/{x.size:,} valid sources ({summary['FWHMA_less_than_FWHMB_all_valid_fraction']:.1%}) have FWHMA < FWHMB. So `FWHMA` is the full-width axis-a field, but is not guaranteed to be the numerically longer (major) axis. The requested FWHMA profile is preserved below; the actual numeric longer-axis measure `max(FWHMA,FWHMB)` is profiled separately.",
            "There is a second wording inconsistency in the CDS ReadMe: the SNR-area sentence calls FWHMA/FWHMB “semi-axes,” although their explicit field definitions say full widths. Calculations and nominal search radii follow the explicit full-width field definitions, dividing by 2.",
            "",
            "## Requested FWHMA distribution",
            f"Quartiles use NumPy `quantile(method='linear')` (Hyndman–Fan type 7). Q1 = {q1:.3f} arcsec; median = {med:.3f}; Q3 = {q3:.3f}; IQR = {iqr:.3f}.",
            f"The upper fence is Q3 + 1.5 × IQR = {upper_fence:.3f} arcsec. {upper_mask.sum():,} sources lie above it. Lower fence = {lower_fence:.3f} arcsec; {lower_mask.sum():,} lower outliers. Tukey whiskers end at observed values inside the fences, so the largest non-outlier is {upper_whisker:.3f} arcsec (nominal half-FWHM radius {upper_whisker / 2.0:.3f} arcsec).",
            f"Minimum = {np.min(x):.3f} arcsec; maximum = {np.max(x):.3f} arcsec. Percentiles: "
            + ", ".join(f"P{level:g}={value:.3f}" for level, value in zip(percentile_levels, percentile_values))
            + " arcsec.",
            "The largest FWHMA values and IDs are listed in `summary.json` and the top-50 `extreme_tail_diagnostics.csv`.",
            "",
            "## Numeric longer-axis distribution and search radius",
            f"For a literal major-axis width, I used max(FWHMA,FWHMB) row by row (both widths finite and positive for {longest_x.size:,} sources). Its Q1/median/Q3/IQR are {axis_q1:.3f}/{axis_med:.3f}/{axis_q3:.3f}/{axis_iqr:.3f} arcsec; upper 1.5×IQR fence = {axis_upper_fence:.3f} arcsec with {axis_upper_mask.sum():,} values above; largest non-outlier = {axis_largest_non_outlier:.3f} arcsec; maximum = {np.max(longest_x):.3f} arcsec.",
            f"FWHMA-only non-outliers reach {upper_whisker:.3f}/2 = {upper_whisker / 2.0:.3f} arcsec; rounding that alone to 5 arcsec gives {fwhma_radius_rounded:.0f} arcsec. However, six FWHMA non-outliers have FWHMB above 110 arcsec, so they need >55 arcsec if the longer fitted axis is used. The largest max(FWHMA,FWHMB) among the FWHMA non-outliers is {np.max(longest_non_outlier):.3f} arcsec, requiring {longest_nonoutlier_radius:.3f} arcsec. Recommend a common radius of {common_radius:.0f} arcsec (one arcminute), which covers all valid catalog rows: the largest numeric fitted axis in the catalog is {np.max(longest_x):.3f} arcsec, or {np.max(longest_x) / 2.0:.3f} arcsec radius. Thus {len(requires_larger_radius_idx)} upper FWHMA outliers require a larger single-object radius under the nominal half-width rule.",
            "",
            "## Tail and data-quality findings",
            f"The FWHMA tail contains {summary['near_120_arcsec_tail_count']} sources at or above 119 arcsec; the exact maximum 119.790 arcsec occurs {summary['exact_maximum_FWHMA_value_count']} times. This repeated near-120 arcsec ceiling is suspicious and worth checking against map images/fit windows, but the catalog does not document a universal 120 arcsec cap, so clipping is not proven.",
            f"There are {summary['Constr4_higher_unreliability_upper_outlier_count']} upper outliers with `Constr=4`; the catalog specifically says this value means higher flux unreliability because center/size reached the fit engine's minimum or maximum. Upper-outlier Constr counts are `{summary['Constr_counts_upper_outliers']}`. Constr values 1–3 only count parameters at tolerance limits and are not by themselves treated as pathology. One upper outlier has `fitst=3` (iteration limit); top 50 fit statuses are `{summary['fitst_counts_top_50_FWHMA_outliers']}`. Large values with fitst=1 and Constr below 4 are plausible large-source candidates, not automatically defects.",
            f"One row has invalid negative widths and was excluded: rowid 91131, source `l347_0681`, designation `HIGALPM347.0663-0.4192`; FWHMA={major[~valid][0]:.2f} arcsec, FWHMB={minor[~valid][0]:.2f} arcsec, with uncertainties 7.24 and 3217.53 arcsec. Its positive fitst=1 does not make those widths usable.",
            "The upper-outlier CSV keeps all 769 statistical outliers for review. `priority_tail_review.csv` identifies the eight Constr=4 outliers, the one fitst=3 outlier, and the five largest FWHMA rows. `larger_radius_single_object_searches.csv` contains only sources that exceed the recommended 60 arcsec radius; it has a header and zero data rows because the entire valid catalog is within that nominal half-width.",
            "",
            "",
            "## Files",
            "- `outputs/summary.json`: machine-readable statistics, quantiles, counts, thresholds, fit/axis diagnostics, and radius recommendation.",
            "- `outputs/upper_outliers.csv`: every source above the upper 1.5 × IQR fence, sorted from largest to smallest, including source IDs/designations, coordinates, FWHMA/2 search radius, and review flags.",
            "- `outputs/longest_fitted_axis_upper_outliers.csv`: outliers using max(FWHMA,FWHMB), supplied because the named axes are not numerically ordered consistently.",
            "- `outputs/larger_radius_single_object_searches.csv`: sources needing more than the recommended common radius; header only because the count is zero.",
            "- `outputs/nonoutlier_longer_axis_over_55_arcsec.csv`: six FWHMA non-outliers where FWHMB makes a 55 arcsec radius too small.",
            "- `outputs/priority_tail_review.csv`: fit-status concerns plus the five largest FWHMA entries for targeted review.",
            "- `outputs/extreme_tail_diagnostics.csv`: the 50 largest upper outliers (or all if fewer), with fit and morphology context.",
            "- `outputs/fwhma_boxplot.png` and `.svg`: requested FWHMA box plot with linear zoom and full-range log views; 1.5 × IQR whiskers/fences are computed from linear arcsecond values.",
            "- `outputs/longest_fitted_axis_boxplot.png` and `.svg`: supplemental box plot of max(FWHMA,FWHMB).",
            "- `outputs/analysis_summary.md`: this written interpretation and caveats.",
            "- `analyze_higalpmw_fwhma.py`: reproducible analysis source.",
            "",
            "CDS catalog: https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BA/591/A149?format=html&tex=true",
        ]
        (OUT / "analysis_summary.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print(json.dumps({
        "summary": str(OUT / "summary.json"),
        "outliers": str(OUT / "upper_outliers.csv"),
        "tail": str(OUT / "extreme_tail_diagnostics.csv"),
        "plot": str(OUT / "fwhma_boxplot.png"),
        "valid_count": int(x.size),
        "upper_fence_arcsec": upper_fence,
        "upper_outlier_count": int(upper_mask.sum()),
        "max_non_outlier_arcsec": upper_whisker,
        "max_arcsec": float(np.max(x)),
        "recommended_common_radius_arcsec": summary["recommended_common_radius_arcsec"],
    }, indent=2))


if __name__ == "__main__":
    main()
