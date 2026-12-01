"""Full-coverage spatial plots for notebook presentation, without score shifts.

Figure contract: show the fixed prediction's spatial organization, and show
only prespecified markers that satisfy their recorded PCC thresholds.
Archetype: quantitative grid. All spots are drawn; no spatial crop, subsample,
per-region edits, or significance tests. Spatial coordinates have equal aspect.
Gene maps use separate, labeled full-range colorbars when units differ.
Exports: editable SVG text and 300 dpi PNG previews, using Python only.
"""
from pathlib import Path
import json
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def setup_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.linewidth": 0.8,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def _spatial_axes(axis, xy):
    axis.set_aspect("equal", adjustable="box")
    padding = np.maximum(np.ptp(xy, axis=0) * 0.025, 1e-6)
    axis.set_xlim(float(xy[:, 0].min() - padding[0]), float(xy[:, 0].max() + padding[0]))
    axis.set_ylim(float(xy[:, 1].min() - padding[1]), float(xy[:, 1].max() + padding[1]))
    axis.invert_yaxis()
    axis.set_axis_off()


def _save(fig, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")


def _canonical_label(value):
    if pd.isna(value) or str(value) in {"", "nan", "None", "<MISSING>"}:
        return "Unannotated"
    return str(value).strip().replace(" & ", " and ")


def paper_cluster_colours(inputs, result):
    """Use the manuscript palette and its bijective overlap display mapping."""
    palettes = json.loads((inputs.assets.parent / "paper_colours.json").read_text())
    collection = inputs.config["colour_collection"]
    reference_key = inputs.config["colour_reference_key"]
    anchors = palettes["collections"][collection]
    annotation_colours = {key: value["colour"] for key, value in anchors.items()}
    annotation_colours["Unannotated"] = palettes["missing_colour"]
    reference = np.asarray([_canonical_label(v) for v in result.obs[reference_key]])
    labels = result.obs["SpaMOT_cluster"].astype(str).to_numpy()
    clusters = sorted(set(labels), key=lambda s: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)])
    regions = sorted(set(reference) - {"Unannotated"}, key=lambda s: anchors[s]["display_id"])
    overlap = np.asarray([[np.count_nonzero((reference == region) & (labels == cluster))
                           for cluster in clusters] for region in regions])
    rows, columns = linear_sum_assignment(-overlap)
    matched = {clusters[j]: regions[i] for i, j in zip(rows, columns) if overlap[i, j] > 0}
    next_slot = max(value["display_id"] for value in anchors.values())
    colours, records = {}, []
    for cluster in clusters:
        region = matched.get(cluster)
        if region is not None:
            colour = anchors[region]["colour"]
        else:
            colour = palettes["palette"][next_slot]
            next_slot += 1
        colours[cluster] = colour
        records.append(dict(cluster=cluster, colour=colour, reference_label=region or "Unmatched cluster",
                            n_spots=int((labels == cluster).sum()), collection=collection))
    assert len(set(colours.values())) == len(colours), "Display colours must not merge clusters"
    return annotation_colours, colours, pd.DataFrame(records)


def _categorical_map(axis, xy, values, title, colours, canonical=False):
    values = pd.Series(values).astype("string").fillna("Unannotated")
    if canonical:
        values = values.map(_canonical_label)
    categories = sorted(values.unique(), key=str)
    color_array = [colours[label] for label in values]
    axis.scatter(xy[:, 0], xy[:, 1], c=color_array, s=6, linewidths=0, rasterized=True)
    axis.set_title(title, loc="left", pad=10)
    _spatial_axes(axis, xy)
    handles = [Line2D([], [], marker="o", linestyle="", color=colours[label], markersize=4, label=str(label))
               for label in categories]
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.025),
                ncol=2 if len(categories) < 10 else 3, fontsize=7, columnspacing=0.9, handletextpad=0.3)


def plot_clusters(inputs, result, metrics, output_dir):
    setup_style()
    key = inputs.config["label_key"]
    nplots = 2 if key else 1
    fig, axes = plt.subplots(1, nplots, figsize=(7.2 if key else 4.2, 5.8), squeeze=False)
    xy = np.asarray(result.obsm["spatial"])
    annotation_colours, cluster_colours, mapping = paper_cluster_colours(inputs, result)
    mapping.to_csv(Path(output_dir) / "cluster_colour_mapping.csv", index=False)
    if key:
        _categorical_map(axes[0, 0], xy, result.obs[key], "a  Annotation", annotation_colours, canonical=True)
    _categorical_map(axes[0, -1], xy, result.obs["SpaMOT_cluster"],
                     "b  SpaMOT clusters" if key else "SpaMOT clusters", cluster_colours)
    summary = "  |  ".join(f"{name} = {value:.3f}" for name, value in metrics.iloc[0].items())
    fig.suptitle(inputs.config["plot_title"], fontsize=12, y=0.98)
    fig.text(0.5, 0.91, f"n = {result.n_obs:,} spots   |   {summary}", ha="center", fontsize=9)
    fig.subplots_adjust(top=0.84, bottom=0.27, wspace=0.24)
    _save(fig, Path(output_dir) / "clusters")
    plt.show()
    return fig


def plot_markers(inputs, result, signals, output_dir):
    if not signals:
        return None
    setup_style()
    n = len(signals)
    fig, axes = plt.subplots(2, n, figsize=(max(5.2, n * 2.7), 6.3), squeeze=False)
    xy = np.asarray(result.obsm["spatial"])
    cmap = "viridis"
    for column, item in enumerate(signals):
        for row, (key, label) in enumerate([("measured", item["measured_label"]), ("predicted", item["predicted_label"])]):
            axis = axes[row, column]
            vector = np.asarray(item[key])
            points = axis.scatter(xy[:, 0], xy[:, 1], c=vector, cmap=cmap, s=5,
                                  vmin=float(vector.min()), vmax=float(vector.max()), linewidths=0, rasterized=True)
            prefix = f"{item['feature']}\n" if row == 0 else ""
            axis.set_title(prefix + label, fontsize=8)
            _spatial_axes(axis, xy)
            colorbar = fig.colorbar(points, ax=axis, fraction=0.04, pad=0.02, shrink=0.7)
            colorbar.ax.tick_params(labelsize=7, length=2)
        axes[1, column].text(0.5, -0.06,
                            f"PCC={item['PCC']:.3f}",
                            ha="center", va="top", transform=axes[1, column].transAxes, fontsize=8)
    fig.suptitle(inputs.config["plot_title"] + " | marker genes", fontsize=12)
    fig.text(0.5, 0.02, f"All {result.n_obs:,} spots; separate full-range color scales. PCC uses the labeled measurement scales.",
             ha="center", fontsize=8)
    fig.subplots_adjust(top=0.85, bottom=0.1, wspace=0.38, hspace=0.25)
    _save(fig, Path(output_dir) / "markers")
    plt.show()
    return fig
