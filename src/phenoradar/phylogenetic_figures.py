"""Observed and imputed traits alongside expression predictions on the same tree."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetBox, TextArea
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.transforms import Bbox

from phenoradar.colors import (
    BINARY_TRAIT_COLORS,
    MISSING_TRAIT_COLOR,
    MISSING_TRAIT_EDGE_COLOR,
    trait_probability_colormap,
)
from phenoradar.figure_runtime import probability_axis_label, trait_label
from phenoradar.figures import _fold_distribution_boxplot, _save_figure
from phenoradar.phylogenetic_imputation import PhylogeneticImputationArtifacts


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
            ax.scatter(x[~abstained], y[~abstained], s=3.6, color="#222222",
                       alpha=0.38, linewidths=0, label="Accepted")
        if abstained.any():
            ax.scatter(x[abstained], y[abstained], s=8, color="#222222",
                       marker="x", alpha=0.65, linewidths=0.65, label="Abstained")
            legend_ax = fig.add_subplot(grid[0, 1])
            legend_ax.set_axis_off()
            handles, labels = ax.get_legend_handles_labels()
            legend_ax.legend(handles, labels, loc="center", frameon=False,
                             handlelength=1, fontsize=6)

        # Log-count marginal histograms expose the dense probability tails while
        # the scatter retains individual predictions at their original positions.
        bins = np.linspace(0, 1, 51).tolist()
        x_counts = top.hist(x, bins=bins, color="#777777", linewidth=0, log=True)[0]
        y_counts = right.hist(y, bins=bins, color="#777777", linewidth=0,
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
        xlabel=probability_axis_label("phylogeny"), ylabel=probability_axis_label("expression"),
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



def _species_display_names(metadata_path: str | None, species_col: str) -> dict[str, str]:
    if metadata_path is None:
        return {}
    metadata = pl.read_csv(metadata_path, separator="\t", infer_schema=False)
    name_col = next(
        (col for col in ("scientific_name", "species_id") if col in metadata.columns), None,
    )
    if name_col is None:
        return {}
    return dict(metadata.select(
        pl.col(species_col).str.strip_chars().alias("species"),
        pl.col(name_col).str.strip_chars().alias("name"),
    ).drop_nulls().iter_rows())


def _species_label(species: str, names: dict[str, str]) -> OffsetBox:
    name = names.get(species) or re.sub(r"[_ ](?:SRR|ERR|DRR)\d+$", "", species)
    name = name.replace("_", " ")
    name = re.sub(r"[- ](subsp|var|f)\.?[- ]", r" \1. ", name)
    parts = re.split(r"(\b(?:subsp|var|f)\. )", name)
    labels: list[Artist] = [
        TextArea(part, textprops={
            "fontsize": 8, "fontstyle": "normal" if i % 2 else "italic", "color": "#222222",
        }) for i, part in enumerate(parts) if part
    ]
    return HPacker(children=labels, align="baseline", pad=0, sep=0)


def _candidate_scatter(
    artifacts: PhylogeneticImputationArtifacts, path: Path,
    names: dict[str, str] | None = None,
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
    fig, ax = plt.subplots(figsize=(5.65, 5.2), dpi=180)
    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.12, top=0.965)
    ax.set(xlim=(-0.0125, 0.5125), ylim=(0.4875, 1.0125),
           xlabel=probability_axis_label("phylogeny"), ylabel=probability_axis_label("expression"))
    ax.xaxis.label.set_fontsize(9)
    ax.yaxis.label.set_fontsize(9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.linspace(0, 0.5, 6))
    ax.set_yticks(np.linspace(0.5, 1, 6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.spines["bottom"].set_bounds(0, 0.5)
    ax.spines["left"].set_bounds(0.5, 1)
    ax.tick_params(length=3, width=0.65, pad=3, labelsize=8)
    abstained = np.array([row.get("decision_status") == "abstained" for row in rows])
    if (~abstained).any():
        ax.scatter(xy[~abstained, 0], xy[~abstained, 1], s=11, color="#222222", linewidths=0,
                   zorder=3, label="Accepted")
    if abstained.any():
        ax.scatter(xy[abstained, 0], xy[abstained, 1], s=12, color="#222222", marker="x",
                   linewidths=0.65, zorder=3, label="Abstained")
        fig.legend(loc="lower left", bbox_to_anchor=(0.10, 0.005), ncol=2, frameon=False)

    # Cap the number of annotations on very crowded datasets. All quadrant points remain visible.
    # Prioritize the largest positive probability differences, then place rightmost labels first.
    labels = [_species_label(row["species"], names or {}) for row in rows[:40]]
    canvas = cast(Any, FigureCanvasAgg(fig))
    canvas.draw()
    renderer = canvas.get_renderer()
    scale = fig.dpi / 72
    points = ax.transData.transform(xy)
    for label in labels:
        label.set_figure(fig)
    sizes = [(label.get_bbox(renderer).width, label.get_bbox(renderer).height) for label in labels]
    # Reserve enough right margin for the names without changing the plotted probability range.
    required_width = max(points[i, 0] + width + 20 * scale for i, (width, _) in enumerate(sizes))
    if required_width > fig.bbox.width:
        left, right = ax.bbox.x0, ax.bbox.x1
        fig.set_size_inches(required_width / fig.dpi, fig.get_figheight())
        fig.subplots_adjust(left=left / required_width, right=right / required_width)
        canvas.draw()
        points = ax.transData.transform(xy)
    bounds = Bbox.from_extents(ax.bbox.x0 + 2.5 * scale, ax.bbox.y0 + 2.5 * scale,
                              fig.bbox.x1 - 8 * scale, ax.bbox.y1 - 2.5 * scale)
    placed: list[tuple[Bbox, np.ndarray[Any, Any], int]] = []
    order = sorted(range(len(labels)), key=lambda j: (-points[j, 0], -points[j, 1]))
    for i in order:
        px, py = points[i]
        width, height = sizes[i]
        options = []
        for dx in (5, 8, 12, 17, 24, 32, 45, 60, 80):
            for dy in (0, 3, -3, 6, -6, 9, -9, 12, -12, 16, -16, 21, -21, 27, -27,
                       34, -34, 42, -42, 52, -52):
                box = Bbox.from_bounds(px + dx * scale, py + dy * scale - height / 2,
                                       width, height)
                if not (bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)):
                    continue
                point_margin = box.padded(3.6 * scale)
                # Vectorized checks also account for unlabelled points in large datasets.
                if np.any((points[:, 0] >= point_margin.x0)
                          & (points[:, 0] <= point_margin.x1)
                          & (points[:, 1] >= point_margin.y0)
                          & (points[:, 1] <= point_margin.y1)):
                    continue
                expanded = box.padded(1.8 * scale)
                if any(expanded.overlaps(other) for other, _, _ in placed):
                    continue
                anchor = np.array([box.x0, np.clip(py, box.y0, box.y1)])
                line = MplPath([points[i], anchor])
                if any(line.intersects_bbox(other, filled=False)
                       or MplPath([points[j], endpoint]).intersects_bbox(expanded, filled=False)
                       for other, endpoint, j in placed):
                    continue
                # Penalize leaders passing through nearby points, including unlabelled ones.
                delta = anchor - points[i]
                fraction = np.clip((points - points[i]) @ delta / (delta @ delta), 0, 1)
                distances = np.linalg.norm(points - points[i] - fraction[:, None] * delta, axis=1)
                crossings = np.count_nonzero(distances < 2.7 * scale) - 1
                penalty = np.linalg.norm(delta) / scale + 0.75 * abs(dy) + 20 * crossings
                options.append((penalty, box, anchor))
        if not options:
            continue
        _, box, anchor = min(options, key=lambda item: item[0])
        placed.append((box, anchor, i))
        position = tuple(ax.transData.inverted().transform([box.x0, (box.y0 + box.y1) / 2]))
        annotation = AnnotationBbox(labels[i], position, xybox=position, box_alignment=(0, 0.5),
                                    frameon=False, pad=0, annotation_clip=False, zorder=4)
        ax.add_artist(annotation)
        delta = anchor - points[i]
        distance = np.linalg.norm(delta)
        if distance > 5 * scale:
            end = anchor - delta / distance * 1.6 * scale
            start, finish = ax.transData.inverted().transform([points[i], end])
            ax.plot([start[0], finish[0]], [start[1], finish[1]], color="#999999",
                    linewidth=0.55, zorder=2, solid_capstyle="round")
    if len(placed) < len(rows):
        fig.text(0.98, 0.015, f"Labels shown: {len(placed)} of {len(rows)} candidates",
                 ha="right", va="bottom", fontsize=7)
    # Retain the measured label positions and explicit right margin during export.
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
) -> None:
    tree = artifacts.tree
    by_species = {row["species"]: row for row in artifacts.annotation.iter_rows(named=True)}
    leaves = list(tree.leaves())
    retained = [node.name for node in leaves if node.name in by_species]
    if not retained:
        return
    # Pruning also collapses unary nodes, even if all tips are retained.
    if len(retained) != len(leaves) or any(len(node.children) == 1 for node in tree.traverse()):
        tree = tree.copy()
        tree.prune(retained, preserve_branch_length=True)
    tips, x, y = _tree_coordinates(tree)
    names_width = max(1.8, min(7, max(len(str(tip.name)) for tip in tips) * 0.065))
    fig, axes = plt.subplots(
        1,
        7,
        figsize=(8.5 + names_width, max(3.8, len(tips) * 0.19 + 1.8)),
        gridspec_kw={"width_ratios": [3.2, names_width, 0.75, 0.85, 0.85, 0.85, 1.8]},
        layout="constrained",
    )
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
            branches, colors="#777777", linewidths=0.7,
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
    tree_ax.set_xlabel("Branch count" if branch_length_mode == "unit" else "Input branch length")
    depth = max(max(x.values()), 0.1)
    tree_ax.set_xlim(-0.02 * depth, depth * 1.04)
    tree_ax.tick_params(axis="y", left=False, labelleft=False)
    for spine in ["top", "left", "right"]:
        tree_ax.spines[spine].set_visible(False)
    names_ax.set_title("Species", fontsize=7)
    for tip in tips:
        row = by_species[tip.name]
        names_ax.text(
            0,
            y[tip],
            tip.name,
            va="center",
            fontsize=6,
            fontweight="bold" if row["is_prediction_target"] else "normal",
        )
    names_ax.set_axis_off()
    observed_cmap = ListedColormap(
        [BINARY_TRAIT_COLORS[0], BINARY_TRAIT_COLORS[1]]
    ).with_extremes(bad=MISSING_TRAIT_COLOR)
    difference_cmap = plt.get_cmap("RdBu_r").with_extremes(bad=MISSING_TRAIT_COLOR)
    for ax, column, title, domain, cmap in zip(
        tracks[:4],
        ["observed_trait", "prob", "phylo_prob", "prob_difference"],
        ["Observed", "Expression", "Phylogenetic", "Difference"],
        [(0, 1), (0, 1), (0, 1), (-1, 1)],
        [observed_cmap, probability_cmap, probability_cmap, difference_cmap],
        strict=True,
    ):
        values = np.array(
            [
                np.nan if by_species[tip.name].get(column) is None else by_species[tip.name][column]
                for tip in tips
            ],
            dtype=float,
        ).reshape(-1, 1)
        ax.imshow(
            values, vmin=domain[0], vmax=domain[1], cmap=cmap, aspect="auto", interpolation="none"
        )
        ax.set_title(title, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    status_ax = tracks[4]
    status_ax.set_title("Status", fontsize=7)
    status_ax.set_axis_off()
    for tip in tips:
        row = by_species[tip.name]
        status = "reference" if not row["is_prediction_target"] else row["phylo_status"]
        if row.get("decision_status") == "abstained":
            status += "; abstained"
        status_ax.text(0, y[tip], status, fontsize=7, va="center")
    for ax in axes:
        ax.set_ylim(len(tips) - 0.5, -0.5)
    # Colorbar spacing is a fraction of the parent axes height. Use a
    # point-sized gap so it does not grow with the number of tree tips.
    colorbar_pad = 8 / (72 * fig.get_figheight())
    fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=probability_cmap),
        ax=list(axes[:5]),
        location="bottom",
        shrink=0.4,
        label=f"Probability of {trait_label(1, 'trait 1')} (including ancestral nodes)",
        pad=colorbar_pad,
    )
    fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap=difference_cmap),
        ax=list(axes[5:]),
        location="bottom",
        shrink=0.7,
        label="Expression minus phylogenetic",
        pad=colorbar_pad,
    )
    tree_ax.legend(
        handles=[
            Patch(facecolor=BINARY_TRAIT_COLORS[0], label=f"Observed {trait_label(0)}"),
            Patch(facecolor=BINARY_TRAIT_COLORS[1], label=f"Observed {trait_label(1)}"),
            Patch(facecolor=MISSING_TRAIT_COLOR, edgecolor=MISSING_TRAIT_EDGE_COLOR,
                  linewidth=0.65, label="Unavailable"),
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1),
        frameon=False,
        ncol=3,
        fontsize=6,
    )
    # The figure already has constrained layout. Avoid rasterizing the very
    # tall tree once in Agg before the vector export.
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
                        bottom=.52 / fig.get_figheight(), top=1 - .65 / fig.get_figheight())
    for y, (row, label) in enumerate(zip(rows, labels, strict=True)):
        values = fold_predictions.filter(pl.col("species") == row["species"])["prob"].to_numpy()
        values = values[np.isfinite(values) & (values >= 0) & (values <= 1)]
        if values.size:
            _fold_distribution_boxplot(ax, values, y)
        ax.scatter(row["phylo_prob"], y, s=28, facecolors="white", edgecolors="#222222", zorder=4)
        ax.scatter(row["prob"], y, s=29, marker="D", color="#222222", edgecolors="white",
                   linewidths=.35, zorder=4)
        ax.add_artist(AnnotationBbox(label, (0, y), xycoords=("axes fraction", "data"),
                      xybox=(-5, 0), boxcoords="offset points", box_alignment=(1, .5),
                      frameon=False, pad=0, annotation_clip=False))
    ax.set(xlim=(-.018, 1.018), ylim=(len(rows) - .5, -.5), xlabel=probability_axis_label())
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(.5, color="#888888", lw=.7, ls="--")
    ax.grid(axis="x", color="#e6e6e6", lw=.55)
    ax.set_axisbelow(True)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", color="#888888", markersize=3,
               label="Outer-fold models"),
        Patch(facecolor="#eeeeee", edgecolor="#666666", linewidth=0.8,
              label="Boxplot (min–max whiskers)"),
        Line2D([], [], marker="D", color="#222222", ls="none", markersize=4, label="Final model"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#222222",
               markersize=4, label="Phylogenetic imputation"),
    ], loc="upper right", bbox_to_anchor=(.98, .99), frameon=False, ncols=3)
    _save_figure(fig, path, layout=False)


def write_phylogenetic_figures(
    artifacts: PhylogeneticImputationArtifacts,
    *,
    run_dir: Path,
    branch_length_mode: str,
    metadata_path: str | None = None,
    species_col: str = "species",
    fold_predictions: pl.DataFrame | None = None,
) -> None:
    if artifacts.comparison.height == 0:
        return
    directory = run_dir / "inference" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    _comparison_scatter(artifacts, directory / "model_vs_phylogenetic_probability.svg")
    names = _species_display_names(metadata_path, species_col)
    _candidate_scatter(artifacts, directory / "phylogenetic_positive_candidates.svg", names)
    if fold_predictions is not None:
        _candidate_prediction_stability(
            artifacts, fold_predictions, directory / "phylogenetic_candidate_stability.svg", names,
        )
    if artifacts.tree is not None:
        _tree_comparison(
            artifacts, directory / "phylogenetic_imputation_tree.svg", branch_length_mode
        )
