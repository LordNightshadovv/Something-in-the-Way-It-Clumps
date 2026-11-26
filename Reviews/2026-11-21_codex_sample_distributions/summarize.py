"""Describe the frozen model-ready v2 sample without fitting or selecting features."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ASSEMBLY = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"
PRESENCE = ROOT / "Runs/2026-11-21_presence_label_v3_1/outputs"
CELLS = "ABCD"
SPLITS = ("train", "validation", "test")
BUFFERS = (0, 1, 5)
TARGET_MASKS = {
    "has_detected_yso": "eligible_presence",
    "mean_class": "eligible_mean_class_regression",
    "binary_class": "eligible_binary_class",
}
REASONS = {
    "null_no_glimpse_wise": "insufficient_evidence_no_glimpse_wise",
    "null_held_candidate_only": "possible_yso_unresolved",
    "null_conflict_only": "conflict",
    "null_held_candidate_and_conflict": "possible_yso_unresolved;conflict",
}
SUPPORT = ("support_1", "support_2", "support_3_to_5", "support_above_5")
HISTOGRAM_EDGES = np.arange(10, 21) / 10
REFERENCE_BINS = (
    ["exactly_1", "(1.0,1.1)"]
    + [f"[{left:.1f},{right:.1f})" for left, right in zip(HISTOGRAM_EDGES[1:], HISTOGRAM_EDGES[2:])]
    + ["exactly_2"]
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    assembly_path = ASSEMBLY / "assembly_summary.json"
    presence_path = PRESENCE / "provenance.json"
    assembly = json.loads(assembly_path.read_text())
    presence = json.loads(presence_path.read_text())
    assert assembly["status"] == "passed"
    assert len(assembly["output_sha256"]) == 54
    expected = {ASSEMBLY / name: digest for name, digest in assembly["output_sha256"].items()}
    expected[presence_path] = assembly["lineage"]["revised_label_input_sha256"][
        str(presence_path.relative_to(ROOT))
    ]
    for cell in CELLS:
        path = PRESENCE / f"cell_{cell}_presence_labels.csv"
        expected[path] = presence["output_hashes_sha256"][str(path.relative_to(ROOT))]
    for path, digest in expected.items():
        if sha256(path) != digest:
            raise ValueError(f"Source SHA-256 mismatch for {path.relative_to(ROOT)}")
    hashes = {str(path.relative_to(ROOT)): digest for path, digest in expected.items()}
    hashes[str(assembly_path.relative_to(ROOT))] = sha256(assembly_path)
    return assembly, hashes


def describe(rows):
    presence = rows["has_detected_yso"]
    mean = rows["mean_class"]
    binary = rows["binary_class"]
    eligible_presence = int(presence.notna().sum())
    composition = mean.notna()
    n_composition = int(composition.sum())
    counts = rows.loc[composition, "N_YSO"]
    assert presence.dropna().isin([0, 1]).all()
    assert counts.gt(0).all()
    assert presence.eq(1).equals(composition)
    assert binary.notna().equals(composition)
    assert mean.dropna().between(1, 2).all()
    assert rows["N_YSO"].equals(rows["N_I"] + rows["N_II"])
    np.testing.assert_allclose(
        mean[composition],
        1 + rows.loc[composition, "N_II"] / counts,
        rtol=0, atol=1e-12,
    )
    np.testing.assert_array_equal(binary[composition], mean[composition].gt(1.5).astype(int))
    reasons = rows["presence_null_reason"]
    assert reasons.notna().equals(presence.isna())
    assert reasons.dropna().isin(REASONS.values()).all()
    one = int(presence.eq(1).sum())
    return {
        "rows": len(rows),
        "presence_0": int(presence.eq(0).sum()),
        "presence_1": one,
        "presence_null": int(presence.isna().sum()),
        "presence_eligible": eligible_presence,
        "presence_positive_fraction_eligible": one / eligible_presence if eligible_presence else np.nan,
        **{key: int(reasons.eq(reason).sum()) for key, reason in REASONS.items()},
        "mean_class_count": n_composition,
        "mean_class_mean": mean.mean(),
        "mean_class_min": mean.min(),
        "mean_class_q1": mean.quantile(0.25),
        "mean_class_median": mean.median(),
        "mean_class_q3": mean.quantile(0.75),
        "mean_class_max": mean.max(),
        "mean_class_exactly_1": int(mean.eq(1).sum()),
        "mean_class_intermediate": int(mean.between(1, 2, inclusive="neither").sum()),
        "mean_class_exactly_2": int(mean.eq(2).sum()),
        "binary_eligible": int(binary.notna().sum()),
        "binary_0": int(binary.eq(0).sum()),
        "binary_1": int(binary.eq(1).sum()),
        "binary_ties_counted_as_0": int(mean.eq(1.5).sum()),
        "support_1": int(counts.eq(1).sum()),
        "support_2": int(counts.eq(2).sum()),
        "support_3_to_5": int(counts.between(3, 5).sum()),
        "support_above_5": int(counts.gt(5).sum()),
    }


def read_partition(assembly, partition, parents):
    ids = pd.read_csv(ASSEMBLY / f"ids_{partition}.csv").set_index("clump_id", verify_integrity=True)
    targets = pd.read_csv(ASSEMBLY / f"y_{partition}.csv").set_index("clump_id", verify_integrity=True)
    diagnostics = pd.read_csv(ASSEMBLY / f"diagnostics_{partition}.csv").set_index(
        "clump_id", verify_integrity=True
    )
    assert ids.index.equals(targets.index) and ids.index.equals(diagnostics.index)
    assert len(ids) == assembly["rows_by_partition"][partition]["rows"]
    for cell in CELLS:
        prefix = f"cell_{cell}__"
        labels = targets.filter(regex=f"^{prefix}").rename(columns=lambda col: col[len(prefix):])
        measures = diagnostics.filter(regex=f"^{prefix}").rename(columns=lambda col: col[len(prefix):])
        for target, mask in TARGET_MASKS.items():
            assert labels[mask].equals(labels[target].notna().rename(mask))
        rows = labels.join(measures)
        parent = parents[cell].loc[ids.index]
        pd.testing.assert_frame_equal(
            rows[parent.columns], parent, check_dtype=False, check_exact=False, rtol=0, atol=1e-12
        )
        yield cell, rows


def select_examples(frame):
    reason = frame["presence_null_reason"]
    found = frame["has_detected_yso"].eq(1)
    cases = {
        "one accepted Class I": found & frame["N_I"].eq(1) & frame["N_YSO"].eq(1),
        "one of each class, binary tie": found & frame["N_I"].eq(1) & frame["N_II"].eq(1),
        "one accepted Class II": found & frame["N_II"].eq(1) & frame["N_YSO"].eq(1),
        "eligible presence zero": frame["has_detected_yso"].eq(0),
        "no GLIMPSE I or AllWISE detection": reason.eq(REASONS["null_no_glimpse_wise"]),
        "qualifying conflict only": reason.eq(REASONS["null_conflict_only"]),
        "held native candidate only": reason.eq(REASONS["null_held_candidate_only"]),
        "three or more accepted candidates": found & frame["N_YSO"].ge(3),
    }
    fields = [
        "split", "has_detected_yso", "eligible_presence", "presence_null_reason",
        "N_I", "N_II", "N_YSO", "mean_class", "eligible_mean_class_regression",
        "binary_class", "eligible_binary_class", "N_YSO_held_native", "N_conflict_entities",
        "N_glimpse_i_associated_detections", "N_allwise_associated_detections",
        "N_ukidss_associated_detections",
    ]
    examples = []
    for name, matches in cases.items():
        example = frame.loc[matches, fields].sort_index().head(1)
        assert len(example) == 1
        examples.append(example.assign(example=name))
    result = pd.concat(examples).reset_index()
    assert result["clump_id"].is_unique
    return result[["example", "clump_id", *fields]].assign(cell="A", buffer_arcmin=0)


def histogram(frame):
    records = []
    for split in SPLITS:
        values = frame.loc[frame["split"].eq(split), "mean_class"].dropna()
        interior, _ = np.histogram(values[values.between(1, 2, inclusive="neither")], HISTOGRAM_EDGES)
        counts = [int(values.eq(1).sum()), *interior, int(values.eq(2).sum())]
        assert sum(counts) == len(values)
        records.extend(
            {"split": split, "bin": name, "clumps": n, "defined_mean_class": len(values),
             "fraction_of_defined_mean": n / len(values)}
            for name, n in zip(REFERENCE_BINS, counts)
        )
    return pd.DataFrame(records)


def plot(summary, distribution):
    # Shared split order/colors in a grouped bar, endpoint histogram, bar and dot plot.
    styles = [
        ("#1F6F5F", "-", "o", ""),
        ("#575B59", "--", "s", "//"),
        ("#828883", ":", "^", ""),
    ]
    ink, muted, grid = "#171717", "#5E6462", "#E4E7E5"
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
        "axes.labelcolor": ink, "axes.edgecolor": "#A7ABA8", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42,
        "hatch.linewidth": 0.65, "savefig.facecolor": "white",
    })
    plot_data = summary.loc[summary["buffer_arcmin"].eq(0)]
    cell_a = plot_data.loc[plot_data["cell"].eq("A")].set_index("split")
    fig, ((presence, mean), (support, cross_cell)) = plt.subplots(2, 2, figsize=(12.2, 8.4))
    fig.subplots_adjust(left=0.084, right=0.973, bottom=0.132, top=0.775, wspace=0.35, hspace=0.60)
    fig.text(0.084, 0.96, "Accepted YSO candidates occur in a minority of clumps",
             fontsize=20, fontweight="semibold", va="top")
    fig.text(0.084, 0.911, "Hi-GAL clumps · model-ready v2 · 0′ buffer shown as a descriptive reference",
             fontsize=11, color=muted, va="top")
    handles = []
    for index, (split, (color, linestyle, marker, hatch)) in enumerate(zip(SPLITS, styles)):
        row = cell_a.loc[split]
        position = (index - 1) * 0.25
        width = 0.23
        counts = row[["presence_0", "presence_1", "presence_null"]].to_numpy(dtype=int)
        bars = presence.bar(np.arange(3) + position, counts / row["rows"], width,
                            color=color, edgecolor=color if not hatch else "white", hatch=hatch)
        presence.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=3, fontsize=8.5)
        values = distribution.loc[distribution["split"].eq(split), "fraction_of_defined_mean"]
        mean.stairs(values, np.r_[0.9, HISTOGRAM_EDGES, 2.1], color=color,
                    linestyle=linestyle, linewidth=1.7, baseline=None)
        support.bar(np.arange(4) + position, row[list(SUPPORT)] / row["mean_class_count"], width,
                    color=color, edgecolor=color if not hatch else "white", hatch=hatch)
        by_cell = plot_data.loc[plot_data["split"].eq(split)].set_index("cell").loc[list(CELLS)]
        cross_cell.scatter(by_cell["presence_positive_fraction_eligible"],
                           np.arange(len(CELLS)) + (index - 1) * 0.22,
                           color=color, marker=marker, s=42)
        handles.append(Line2D([], [], color=color, linestyle=linestyle, marker=marker,
                              label=f"{split.capitalize()} (n={int(row['mean_class_count']):,})"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.076, 0.87), ncol=3,
               frameon=False, title="Split (n = Cell A clumps with defined mean class)",
               alignment="left", handlelength=2.4, columnspacing=2.0, fontsize=10, title_fontsize=9)

    presence.set_title("Presence by split · Cell A", loc="left", fontweight="semibold", pad=9)
    presence.set_xticks(range(3), ("0 · none accepted", "1 · detected", "Null · label withheld"))
    presence.set_ylim(0, 0.9)
    presence.set_yticks(np.arange(0, 0.81, 0.2))
    presence.set_ylabel("Share of all split clumps")
    presence.tick_params(axis="x", labelsize=9)
    mean.set_title("Mean class by split · Cell A", loc="left", fontweight="semibold", pad=9)
    mean.axvline(1, linewidth=0.7, color=grid)
    mean.axvline(2, linewidth=0.7, color=grid)
    mean.set_xlim(0.885, 2.115)
    mean.set_xticks([0.95, 1.25, 1.5, 1.75, 2.05], ("1 exactly", "1.25", "1.5", "1.75", "2 exactly"))
    mean.set_ylim(bottom=0)
    mean.set_xlabel("Mean class (interior bin width 0.1)")
    mean.set_ylabel("Share with defined mean class")
    support.set_title("Accepted candidates per clump · Cell A", loc="left", fontweight="semibold", pad=9)
    support.set_xticks(range(4), ("1", "2", "3–5", "6+"))
    support.set_ylim(0, 1.02)
    support.set_yticks(np.arange(0, 1.01, 0.25))
    support.set_xlabel("Accepted Class I/II candidate count")
    support.set_ylabel("Share with defined mean class")
    for axis in (presence, mean, support):
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", color=grid, linewidth=0.7)

    cross_cell.set_title("Positive prevalence across all cells", loc="left", fontweight="semibold", pad=9)
    cross_cell.set_yticks(np.arange(len(CELLS)), [f"Cell {cell}" for cell in CELLS])
    cross_cell.set_ylim(3.55, -0.55)
    cross_cell.set_xlim(0.165, 0.265)
    cross_cell.set_xticks(np.arange(0.17, 0.27, 0.02))
    cross_cell.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cross_cell.set_xlabel("Presence 1 among eligible clumps (zoomed scale)")
    cross_cell.grid(axis="x", color=grid, linewidth=0.7)
    fig.text(0.084, 0.055, "Presence 0 requires minimum detection evidence. "
             "Presence and mean class use separate eligibility masks.", fontsize=8.5, color=muted)
    fig.savefig(OUT / "sample_distributions.png", dpi=220)
    fig.savefig(OUT / "sample_distributions.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    assembly, hashes = verify_inputs()
    parents = {
        cell: pd.read_csv(PRESENCE / f"cell_{cell}_presence_labels.csv").set_index(
            "clump_id", verify_integrity=True
        )
        for cell in CELLS
    }
    parent_ids = set(parents["A"].index)
    assert len(parent_ids) == assembly["parent_rows"]
    assert all(set(parent.index) == parent_ids for parent in parents.values())
    parent_summary = pd.DataFrame({"cell": cell, **describe(table)} for cell, table in parents.items())

    summaries, reference_rows = [], []
    missingness = pd.DataFrame({"feature": assembly["feature_columns"]})
    missing_fractions = []
    row_counts = {}
    for buffer in BUFFERS:
        in_partitions = set()
        row_counts[str(buffer)] = {}
        for split in SPLITS:
            partition = f"{split}_buffer_{buffer}arcmin"
            for cell, rows in read_partition(assembly, partition, parents):
                stats = describe(rows)
                summaries.append({"cell": cell, "buffer_arcmin": buffer, "split": split, **stats})
                if cell == "A":
                    assert in_partitions.isdisjoint(rows.index)
                    in_partitions.update(rows.index)
                    row_counts[str(buffer)][split] = len(rows)
                    if buffer == 0:
                        reference_rows.append(rows.assign(split=split))
                manifest_stats = assembly["rows_by_partition"][partition]["targets"][f"cell_{cell}_presence"]["v2"]
                assert manifest_stats == {
                    "eligible": stats["presence_eligible"], "null": stats["presence_null"],
                    "one": stats["presence_1"], "zero": stats["presence_0"],
                }
            if buffer == 0:
                features = pd.read_csv(ASSEMBLY / f"X_{partition}.csv")
                assert list(features.columns) == assembly["feature_columns"]
                assert len(features) == row_counts[str(buffer)][split]
                missingness[f"{split}_rows"] = len(features)
                missingness[f"{split}_missing"] = features.isna().sum().to_numpy()
                column = f"{split}_missing_fraction"
                missingness[column] = missingness[f"{split}_missing"] / len(features)
                missing_fractions.append(column)
        row_counts[str(buffer)]["outside_assembly_splits"] = len(parent_ids - in_partitions)
    missingness["max_minus_min_percentage_points"] = 100 * (
        missingness[missing_fractions].max(axis=1) - missingness[missing_fractions].min(axis=1)
    )

    summary = pd.DataFrame(summaries)
    reference = pd.concat(reference_rows, verify_integrity=True)
    distribution = histogram(reference)
    output_tables = {
        "labels_by_cell_buffer_split.csv": summary,
        "labels_full_parent_by_cell.csv": parent_summary,
        "feature_missingness_buffer0.csv": missingness,
        "worked_examples_cell_A_buffer0.csv": select_examples(reference),
        "mean_class_histogram_cell_A_buffer0.csv": distribution,
    }
    for name, table in output_tables.items():
        table.to_csv(OUT / name, index=False, float_format="%.10g")
    plot(summary, distribution)
    receipt = {
        "purpose": "Descriptive sample readback before training",
        "assembly_and_parent_sha256": dict(sorted(hashes.items())),
        "assembly_csvs_verified_against_manifest": 54,
        "parent_label_csvs_verified_against_provenance": 4,
        "checks": [
            "All parent IDs matched across cells",
            "Shared label and diagnostic columns matched the parent by clump ID",
            "Assembly label, mask and row counts reconciled",
            "Each partition retained a unique clump ID and partitions were disjoint within each buffer",
        ],
        "rows_by_buffer_arcmin": row_counts,
        "descriptive_plot_reference": {
            "illustrative_cell": "A", "buffer_arcmin": 0, "prevalence_panel_cells": list(CELLS),
        },
        "definitions": {
            "presence_positive_fraction_eligible": "presence_1 / presence_eligible",
            "binary_ties_counted_as_0": "mean_class == 1.5, included within binary_0",
            "support_counts": "N_YSO bins among clumps with defined mean_class",
            "missingness": "blank predictor cells among all split rows at 0 arcmin",
            "missingness_spread": "maximum minus minimum split missing fraction, in percentage points",
            "example_selection": "lowest numeric clump_id satisfying each category in Cell A, buffer 0",
            "quantiles": "25th, 50th and 75th percentiles with linear interpolation",
        },
        "script_sha256": sha256(Path(__file__)),
        "output_sha256": {
            name: sha256(OUT / name)
            for name in (*output_tables, "sample_distributions.png", "sample_distributions.pdf")
        },
    }
    (OUT / "source_and_output_hashes.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
