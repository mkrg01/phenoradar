"""Observed and imputed traits alongside model predictions on the same tree."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, to_hex
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.isotonic import isotonic_regression

from phenoradar.colors import (
    binary_trait_colors,
    figure_colors,
    trait_probability_colormap,
)
from phenoradar.figure_runtime import figure_tree_axis, probability_axis_label, trait_label
from phenoradar.figures import _fold_distribution_boxplot, _save_figure, _species_label
from phenoradar.phylogenetic_imputation import PhylogeneticImputationArtifacts
from phenoradar.tree_prediction import _cell_text_color, _dated_tree_axis


def _comparable_rows(artifacts: PhylogeneticImputationArtifacts) -> list[dict[str, Any]]:
    return [
        row for row in artifacts.comparison.iter_rows(named=True)
        if row["phylo_prob"] is not None and row["prob"] is not None
        and np.isfinite([row["phylo_prob"], row["prob"]]).all()
        and 0 <= row["phylo_prob"] <= 1 and 0 <= row["prob"] <= 1
    ]


def _comparison_scatter(artifacts: PhylogeneticImputationArtifacts, path: Path) -> None:
    rows = _comparable_rows(artifacts)
    if rows:
        fig = plt.figure(figsize=(4.45, 4.45), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4))
        ax = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=ax)
        right = fig.add_subplot(grid[1, 1], sharey=ax)
        x = np.array([row["phylo_prob"] for row in rows], dtype=float)
        y = np.array([row["prob"] for row in rows], dtype=float)
        abstained = np.array([row.get("decision_status") == "abstained" for row in rows])
        if (~abstained).any():
            ax.scatter(x[~abstained], y[~abstained], s=3.6, color=figure_colors().foreground,
                       alpha=0.38, linewidths=0, label="Accepted")
        if abstained.any():
            ax.scatter(x[abstained], y[abstained], s=8, color=figure_colors().foreground,
                       marker="x", alpha=0.65, linewidths=0.65, label="Abstained")
            legend_ax = fig.add_subplot(grid[0, 1])
            legend_ax.set_axis_off()
            handles, labels = ax.get_legend_handles_labels()
            legend_ax.legend(handles, labels, loc="center", frameon=False,
                             handlelength=1, fontsize=6)

        # Log-count marginal histograms expose the dense probability tails while
        # the scatter retains individual predictions at their original positions.
        bins = np.linspace(0, 1, 51).tolist()
        x_counts = top.hist(x, bins=bins, color=figure_colors().histogram, linewidth=0, log=True)[0]
        y_counts = right.hist(y, bins=bins, color=figure_colors().histogram, linewidth=0,
                              orientation="horizontal", log=True)[0]
        top.tick_params(axis="x", bottom=False, labelbottom=False)
        right.tick_params(axis="y", left=False, labelleft=False)
        top.spines["bottom"].set_visible(False)
        right.spines["left"].set_visible(False)
        upper = 1.25 * max(
            float(np.asarray(x_counts).max()), float(np.asarray(y_counts).max()), 2.0,
        )
        powers = 10.0 ** np.arange(int(np.floor(np.log10(upper))) + 1)
        count_ticks = powers[::2]
        if powers[-1] != count_ticks[-1]:
            count_ticks = np.append(count_ticks, powers[-1])
        top.set_yticks(count_ticks)
        right.set_xticks(count_ticks)
        top.set_ylim(0.8, upper)
        right.set_xlim(0.8, upper)
        top.yaxis.set_minor_locator(NullLocator())
        right.xaxis.set_minor_locator(NullLocator())
        top.set_ylabel("Count")
        right.set_xlabel("Count")
    else:
        fig, ax = plt.subplots(figsize=(3.5, 3.5), layout="constrained")
        ax.text(0.5, 0.5, "No comparable phylogenetic estimates", ha="center", va="center")

    ax.set(
        xlim=(-0.025, 1.025), ylim=(-0.025, 1.025),
        xlabel=probability_axis_label("phylogeny"),
        ylabel=probability_axis_label(artifacts.model_source),
    )
    ax.set_aspect("equal", adjustable="box")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.spines["bottom"].set_bounds(0, 1)
    ax.spines["left"].set_bounds(0, 1)
    _save_figure(fig, path)



def _species_display_names(metadata_path: str | None, sample_id_col: str) -> dict[str, str]:
    if metadata_path is None:
        return {}
    metadata = pl.read_csv(metadata_path, separator="\t", infer_schema=False)
    name_col = next(
        (col for col in ("scientific_name", "species_id") if col in metadata.columns), None,
    )
    if name_col is None:
        return {}
    return dict(metadata.select(
        pl.col(sample_id_col).str.strip_chars().alias("species"),
        pl.col(name_col).str.strip_chars().alias("name"),
    ).drop_nulls().iter_rows())


def _candidate_scatter(
    artifacts: PhylogeneticImputationArtifacts, path: Path,
    names: dict[str, str] | None = None, *, padding: float = 0.0,
) -> None:
    """Show the discordant positive quadrant, placing names to the right of their points."""
    rows = sorted(
        [row for row in _comparable_rows(artifacts)
         if row["phylo_prob"] < 0.5 <= row["prob"]],
        key=lambda row: (row["phylo_prob"] - row["prob"], row["species"]),
    )
    if not rows:
        return
    xy = np.array([(row["phylo_prob"], row["prob"]) for row in rows], dtype=float)
    fig, ax = plt.subplots(dpi=180)
    ax.set(xlim=(-padding, 0.5 + padding), ylim=(0.5 - padding, 1 + padding),
           xlabel=probability_axis_label("phylogeny"),
           ylabel=probability_axis_label(artifacts.model_source))
    ax.xaxis.label.set_fontsize(9)
    ax.yaxis.label.set_fontsize(9)
    ax.set_xticks(np.linspace(0, 0.5, 6))
    ax.set_yticks(np.linspace(0.5, 1, 6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.spines["bottom"].set_bounds(0, 0.5)
    ax.spines["left"].set_bounds(0.5, 1)
    ax.tick_params(length=3, width=0.65, pad=3, labelsize=8)
    abstained = np.array([row.get("decision_status") == "abstained" for row in rows])
    if (~abstained).any():
        ax.scatter(xy[~abstained, 0], xy[~abstained, 1], s=9,
                   color=figure_colors().foreground, edgecolors="white", linewidths=.35,
                   zorder=3, label="Accepted", clip_on=False)
    if abstained.any():
        ax.scatter(xy[abstained, 0], xy[abstained, 1], s=12,
                   color=figure_colors().foreground, marker="x",
                   linewidths=0.65, zorder=3, label="Abstained", clip_on=False)

    # Measure the actual names in points, keeping their size fixed on crowded plots.
    labels = [_species_label(row["species"], names or {}) for row in rows]
    renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
    for label in labels:
        label.set_figure(fig)
    boxes = [label.get_bbox(renderer) for label in labels]
    pitch = max(box.height for box in boxes) * 72 / fig.dpi + 3
    widths = np.array([box.width for box in boxes]) * 72 / fig.dpi
    # Grow vertically once the labels would fill three quarters of the panel.
    height = max(316.0, len(labels) * pitch / .75)
    width = min(height, 380.0)
    points = (xy + [padding, padding - .5]) * [width, height] / (.5 + 2 * padding)
    order = np.argsort(points[:, 1], kind="stable")
    px, py = points[order].T

    # Subtracting the row offsets turns minimum label spacing into a monotonic fit.
    offsets = np.arange(len(labels)) * pitch
    levels = isotonic_regression(
        py - offsets, y_min=pitch * .7, y_max=height - offsets[-1] + pitch * 1.6,
    ) + offsets
    # Nearby points share a label column. Separate vertically disjoint groups
    # when a single column would stretch lines across the entire plot.
    cuts = []
    if np.ptp(px) > width / 4:
        gaps = np.minimum(py, levels)[1:] - np.maximum(py, levels)[:-1]
        cuts = (np.flatnonzero(gaps > pitch) + 1).tolist()
    anchors = np.empty_like(points)
    line_gap = np.array([2.0, 0.0])
    for group in np.split(np.arange(len(labels)), cuts):
        gap = np.clip(np.max(np.abs(py[group] - levels[group])) * .6, 6, 36)
        slots = np.column_stack((np.full(len(group), px[group].max() + gap), levels[group]))
        # Minimum total leader length avoids crossings without moving the data points.
        indices = order[group]
        if np.ptp(px[group]) > 0:
            _, assignment = linear_sum_assignment(cdist(points[indices], slots - line_gap))
            slots = slots[assignment]
        anchors[indices] = slots

    left, bottom = 43, 36 + 15 * int(abstained.any())
    page_width = left + max(width, float(np.max(anchors[:, 0] + widths))) + 11
    page_height = bottom + max(height, levels[-1] + pitch / 2) + 8
    fig.set_size_inches(page_width / 72, page_height / 72)
    ax.set_position((left / page_width, bottom / page_height,
                     width / page_width, height / page_height))
    if abstained.any():
        fig.legend(loc="lower left", bbox_to_anchor=(left / page_width, 0),
                   ncol=2, frameon=False)
    for label, point, anchor in zip(labels, points, anchors, strict=True):
        position = tuple(anchor / [width, height])
        ax.add_artist(AnnotationBbox(label, position, xycoords="axes fraction",
                                    box_alignment=(0, .5), frameon=False, pad=0,
                                    annotation_clip=False, zorder=4))
        if np.linalg.norm(anchor - point) > 6.1:
            start, end = np.array([point, anchor - line_gap]) / [width, height]
            ax.plot([start[0], end[0]], [start[1], end[1]], transform=ax.transAxes,
                    color=figure_colors().threshold, linewidth=.5, zorder=2,
                    solid_capstyle="round", clip_on=False)
    _save_figure(fig, path, layout=False)


def _tree_coordinates(tree: Any) -> tuple[list[Any], dict[Any, float], dict[Any, float]]:
    tips = list(tree.leaves())
    y = {node: float(index) for index, node in enumerate(tips)}
    for node in tree.traverse("postorder"):
        if not node.is_leaf:
            y[node] = float(np.mean([y[child] for child in node.children]))
    x = {tree: 0.0}
    for node in tree.traverse("preorder"):
        if not node.is_root:
            x[node] = x[node.up] + node.dist
    return tips, x, y


def _tree_comparison(
    artifacts: PhylogeneticImputationArtifacts,
    path: Path,
    branch_length_mode: str,
    *,
    external_test_predictions: pl.DataFrame | None = None,
) -> None:
    tree = artifacts.tree
    by_species = {row["species"]: row for row in artifacts.annotation.iter_rows(named=True)}
    if external_test_predictions is not None:
        for prediction in external_test_predictions.iter_rows(named=True):
            row = by_species.get(prediction["species"])
            if row is not None and row.get("observed_trait") in (0, 1):
                row["prob"] = prediction["prob"]
                row["decision_status"] = prediction.get("decision_status")
    leaves = list(tree.leaves())
    retained = [node.name for node in leaves if node.name in by_species]
    if not retained:
        return
    # Pruning also collapses unary nodes, even if all tips are retained.
    if len(retained) != len(leaves) or any(len(node.children) == 1 for node in tree.traverse()):
        tree = tree.copy()
        tree.prune(retained, preserve_branch_length=True)
    tips, x, y = _tree_coordinates(tree)
    show_age = figure_tree_axis.get() == "age" and branch_length_mode == "input"
    depth = max(max(x.values()), 0.1)
    if show_age:
        age, ticks = _dated_tree_axis([x[tip] for tip in tips])
        x = {node: age - distance for node, distance in x.items()}
    # Physical widths keep the columns tight even on trees with thousands of tips.
    fig = plt.figure(figsize=(1, 1))
    renderer = cast(Any, FigureCanvasAgg(fig)).get_renderer()
    name_fonts = {weight: FontProperties(size=6, weight=weight) for weight in ("normal", "bold")}
    rows = [by_species[tip.name] for tip in tips]
    weights = ["bold" if row.get("observed_trait") in (0, 1) else "normal" for row in rows]
    names_width = max(
        renderer.get_text_width_height_descent(str(tip.name), name_fonts[weight], False)[0]
        for tip, weight in zip(tips, weights, strict=True)
    ) / fig.dpi + 0.07
    left, right, gap = 0.34, 0.12, 0.045
    widths = [3.2, max(0.6, names_width), 0.62, 0.62]
    body_height = max(2.5, len(tips) * 0.135)
    bottom, top = 0.65, 0.27
    width = left + sum(widths) + gap * (len(widths) - 1) + right
    height = bottom + body_height + top
    fig.set_size_inches(width, height)
    axes = []
    cursor = left
    for panel_width in widths:
        axes.append(fig.add_axes((cursor / width, bottom / height,
                                 panel_width / width, body_height / height)))
        cursor += panel_width + gap
    tree_ax, names_ax, *tracks = axes
    probability_cmap = trait_probability_colormap()
    posterior = {row["branch_id"]: row["p_1"] for row in artifacts.nodes.iter_rows(named=True)}
    branches = []
    ancestors = []
    for node in tree.traverse():
        if not node.is_root:
            branches.append([(x[node.up], y[node]), (x[node], y[node])])
        if not node.is_leaf:
            children_y = [y[child] for child in node.children]
            branches.append([(x[node], min(children_y)), (x[node], max(children_y))])
            probability = posterior.get(node.props["phylo_id"])
            if probability is not None:
                ancestors.append((x[node], y[node], probability))
    tree_ax.add_collection(
        LineCollection(
            branches, colors=figure_colors().tree_branch, linewidths=0.7,
            capstyle=plt.rcParams["lines.solid_capstyle"],
        ),
        autolim=False,
    )
    if ancestors:
        ancestor_x, ancestor_y, probabilities = zip(*ancestors, strict=True)
        tree_ax.scatter(
            ancestor_x, ancestor_y, c=probabilities, vmin=0, vmax=1, cmap=probability_cmap,
            s=14, zorder=3,
        )
    if show_age:
        tree_ax.set_xlabel("Age (Ma)")
        tree_ax.set_xlim(age + 0.02 * depth, -0.005 * depth)
        tree_ax.set_xticks(ticks)
    else:
        tree_ax.set_xlabel(
            "Branch count" if branch_length_mode == "unit" else "Input branch length"
        )
        tree_ax.set_xlim(-0.02 * depth, depth * 1.005)
    tree_ax.tick_params(axis="y", left=False, labelleft=False)
    for spine_name in ["top", "left", "right"]:
        tree_ax.spines[spine_name].set_visible(False)
    for tip, row, weight in zip(tips, rows, weights, strict=True):
        observed = row.get("observed_trait")
        probability = row.get("phylo_prob")
        if observed in (0, 1):
            color = binary_trait_colors()[int(observed)]
        elif probability is not None and np.isfinite(probability) and 0 <= probability <= 1:
            color = binary_trait_colors()[int(probability >= 0.5)]
        else:
            color = figure_colors().unclassified_edge
        names_ax.text(0, y[tip], tip.name, va="center", fontsize=6,
                      fontweight=weight, color=color, parse_math=False)
    names_ax.set_axis_off()
    cells = [
        [(0, y[tip] - .5), (1, y[tip] - .5), (1, y[tip] + .5), (0, y[tip] + .5)]
        for tip in tips
    ]
    model_title = "Amino acids" if artifacts.model_source == "amino_acid" else "Expression"
    for ax, column, title in zip(
        tracks, ("phylo_prob", "prob"), ("Phylogeny", model_title), strict=True,
    ):
        values = np.array([row.get(column) for row in rows], dtype=float)
        values[~np.isfinite(values) | (values < 0) | (values > 1)] = np.nan
        # Vector cells keep adjacent probabilities visually distinct in PDF viewers.
        ax.add_collection(PolyCollection(cells, facecolors=probability_cmap(values),
                                         edgecolors="none", antialiased=False), autolim=False)
        ax.set_xlim(0, 1)
        for tip, row, value in zip(tips, rows, values, strict=True):
            available = np.isfinite(value)
            label = f"{value:.3f}" if available else "NA"
            if column == "prob" and row.get("decision_status") == "abstained":
                label += "*"
            background = (
                to_hex(probability_cmap(value)) if available else figure_colors().unclassified
            )
            ax.text(.5, y[tip], label, ha="center", va="center", fontsize=5.5,
                    color=_cell_text_color(background))
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes:
        ax.set_ylim(len(tips) - 0.5, -0.5)

    # One shared probability scale serves the two columns and the ancestral nodes.
    bar_width = min(2.0, width - widths[0] - left - right)
    cax = fig.add_axes(((width - right - bar_width) / width, 0.34 / height,
                        bar_width / width, 0.09 / height))
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=probability_cmap),
        cax=cax, orientation="horizontal", ticks=[0, 0.5, 1],
    )
    colorbar.ax.tick_params(labelsize=6, length=2, pad=2)
    colorbar.set_label(f"Probability of {trait_label(1, 'trait 1')}", fontsize=7, labelpad=2)
    legend_handles: list[Artist] = [
        Patch(facecolor=binary_trait_colors()[0], label=trait_label(0, "Trait 0")),
        Patch(facecolor=binary_trait_colors()[1], label=trait_label(1, "Trait 1")),
        Line2D([], [], linestyle="none", label="Bold: annotated"),
        Line2D([], [], linestyle="none", label="Regular: inferred"),
    ]
    if any(row.get("decision_status") == "abstained" for row in rows):
        legend_handles.append(Line2D([], [], linestyle="none", label="* Abstained"))
    legend = tree_ax.legend(
        handles=legend_handles,
        loc="lower left", bbox_to_anchor=(0, 1 + 0.035 / body_height),
        frameon=False, ncol=len(legend_handles), fontsize=6.5, borderaxespad=0,
        handlelength=1.35, handletextpad=0.4, columnspacing=0.9,
    )
    for text in legend.get_texts():
        if text.get_text() == "Bold: annotated":
            text.set_fontweight("bold")
    # Export the measured layout directly; a full-height Agg canvas would be large.
    _save_figure(fig, path, layout=False)


def _candidate_prediction_stability(
    artifacts: PhylogeneticImputationArtifacts, fold_predictions: pl.DataFrame,
    path: Path, names: dict[str, str],
) -> None:
    """Compare final, phylogenetic and individual outer-fold probabilities."""
    rows = sorted((row for row in _comparable_rows(artifacts)
                   if row["phylo_prob"] < 0.5 <= row["prob"]),
                  key=lambda row: (row["phylo_prob"] - row["prob"], row["species"]))
    if not rows or fold_predictions.is_empty():
        return
    fig, ax = plt.subplots(figsize=(7.1, max(2.6, .24 * len(rows) + 1.1)))
    # Reserve space for the longest scientific name using the actual rendered labels.
    canvas = cast(Any, FigureCanvasAgg(fig))
    renderer = canvas.get_renderer()
    labels = [_species_label(row["species"], names) for row in rows]
    for label in labels:
        label.set_figure(fig)
    label_width = max(label.get_bbox(renderer).width for label in labels) / fig.dpi
    fig.set_figwidth(max(7.1, label_width + 3.7))
    fig.subplots_adjust(left=(label_width + .24) / fig.get_figwidth(), right=.98,
                        bottom=.52 / fig.get_figheight(), top=1 - .35 / fig.get_figheight())
    for y, (row, label) in enumerate(zip(rows, labels, strict=True)):
        values = fold_predictions.filter(pl.col("species") == row["species"])["prob"].to_numpy()
        values = values[np.isfinite(values) & (values >= 0) & (values <= 1)]
        if values.size:
            _fold_distribution_boxplot(ax, values, y)
        ax.scatter(row["phylo_prob"], y, s=28, facecolors="white",
                   edgecolors=figure_colors().foreground, zorder=4)
        ax.scatter(row["prob"], y, s=29, marker="D",
                   color=figure_colors().foreground, edgecolors="white",
                   linewidths=.35, zorder=4)
        ax.add_artist(AnnotationBbox(label, (0, y), xycoords=("axes fraction", "data"),
                      xybox=(-5, 0), boxcoords="offset points", box_alignment=(1, .5),
                      frameon=False, pad=0, annotation_clip=False))
    ax.set(xlim=(-.018, 1.018), ylim=(len(rows) - .5, -.5), xlabel=probability_axis_label())
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(.5, color=figure_colors().fold_point, lw=.7, ls="--")
    ax.grid(axis="x", color=figure_colors().grid, lw=.55)
    ax.set_axisbelow(True)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", color=figure_colors().fold_point, markersize=3,
               label="Outer-fold models"),
        Line2D([], [], marker="D",
               color=figure_colors().foreground, ls="none", markersize=4, label="Final model"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=figure_colors().foreground,
               markersize=4, label="Phylogenetic imputation"),
    ], loc="upper right", bbox_to_anchor=(.98, .99), frameon=False, ncols=3)
    _save_figure(fig, path, layout=False)


def write_phylogenetic_figures(
    artifacts: PhylogeneticImputationArtifacts,
    *,
    run_dir: Path,
    branch_length_mode: str,
    metadata_path: str | None = None,
    sample_id_col: str = "species",
    fold_predictions: pl.DataFrame | None = None,
    external_test_predictions: pl.DataFrame | None = None,
) -> None:
    if artifacts.comparison.height == 0:
        return
    directory = run_dir / "inference" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    _comparison_scatter(artifacts, directory / "model_vs_phylogenetic_probability.svg")
    names = _species_display_names(metadata_path, sample_id_col)
    _candidate_scatter(artifacts, directory / "phylogenetic_positive_candidates.svg", names)
    if fold_predictions is not None:
        _candidate_prediction_stability(
            artifacts, fold_predictions, directory / "phylogenetic_candidate_stability.svg", names,
        )
    if artifacts.tree is not None:
        _tree_comparison(
            artifacts, directory / "phylogenetic_imputation_tree.svg", branch_length_mode,
            external_test_predictions=external_test_predictions,
        )
