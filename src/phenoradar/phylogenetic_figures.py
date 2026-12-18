"""Observed and imputed traits alongside expression predictions on the same tree."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch

from phenoradar.colors import (
    BINARY_TRAIT_COLORS,
    MISSING_TRAIT_COLOR,
    MISSING_TRAIT_EDGE_COLOR,
    trait_probability_colormap,
)
from phenoradar.figures import _legend_above, _save_figure
from phenoradar.phylogenetic_imputation import PhylogeneticImputationArtifacts


def _comparison_scatter(artifacts: PhylogeneticImputationArtifacts, path: Path) -> None:
    fig, (ax, labels_ax) = plt.subplots(
        1, 2, figsize=(7.2, 4.8), gridspec_kw={"width_ratios": [1.3, 1]},
    )
    labels_ax.set_axis_off()
    rows = [
        row
        for row in artifacts.comparison.iter_rows(named=True)
        if row["phylo_prob"] is not None and row["prob"] is not None
    ]
    ax.plot([0, 1], [0, 1], color="#aaaaaa", linewidth=0.8, zorder=0)
    for abstained, marker, label in [(False, "o", "Accepted"), (True, "x", "Abstained")]:
        selected = [row for row in rows if (row.get("decision_status") == "abstained") == abstained]
        if selected:
            ax.scatter(
                [row["phylo_prob"] for row in selected],
                [row["prob"] for row in selected],
                c=[row["prob_difference"] for row in selected],
                vmin=-1,
                vmax=1,
                cmap="RdBu_r",
                marker=marker,
                s=30,
                label=label,
                zorder=2,
            )
    labelled = sorted(rows, key=lambda row: abs(row["prob_difference"]), reverse=True)[:10]
    labelled.sort(key=lambda row: (-row["prob"], row["phylo_prob"], row["species"]))
    for label_y, row in zip(np.linspace(0.95, 0.05, len(labelled)), labelled, strict=True):
        labels_ax.text(
            0.05, label_y, textwrap.fill(row["species"], width=32),
            transform=labels_ax.transAxes, ha="left", va="center", fontsize=7,
        )
        connector = ax.annotate(
            "",
            (row["phylo_prob"], row["prob"]),
            xytext=(0.05, label_y), textcoords=labels_ax.transAxes,
            ha="left", va="center", fontsize=7, annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.5},
        )
        connector.set_in_layout(False)
    if not rows:
        ax.text(0.5, 0.5, "No comparable phylogenetic estimates", ha="center", va="center")
    else:
        _legend_above(ax, ncol=2)
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        xlabel="Phylogenetic P(trait = 1)",
        ylabel="Expression P(trait = 1)",
    )
    fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"),
        ax=ax,
        label="Expression minus phylogenetic probability",
        location="bottom", use_gridspec=False, shrink=0.9,
    )
    _save_figure(fig, path)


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
    fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=probability_cmap),
        ax=list(axes[:5]),
        location="bottom",
        shrink=0.4,
        label="Probability of trait 1 (including ancestral nodes)",
        pad=0.04,
    )
    fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap=difference_cmap),
        ax=list(axes[5:]),
        location="bottom",
        shrink=0.7,
        label="Expression minus phylogenetic",
        pad=0.04,
    )
    tree_ax.legend(
        handles=[
            Patch(facecolor=BINARY_TRAIT_COLORS[0], label="Observed 0"),
            Patch(facecolor=BINARY_TRAIT_COLORS[1], label="Observed 1"),
            Patch(facecolor=MISSING_TRAIT_COLOR, edgecolor=MISSING_TRAIT_EDGE_COLOR,
                  linewidth=0.65, label="Unavailable"),
        ],
        loc="upper left",
        bbox_to_anchor=(0, 1.10),
        frameon=False,
        ncol=3,
        fontsize=6,
    )
    _save_figure(fig, path)


def write_phylogenetic_figures(
    artifacts: PhylogeneticImputationArtifacts,
    *,
    run_dir: Path,
    branch_length_mode: str,
) -> None:
    if artifacts.comparison.height == 0:
        return
    directory = run_dir / "inference" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    _comparison_scatter(artifacts, directory / "phylogenetic_comparison.svg")
    if artifacts.tree is not None:
        _tree_comparison(
            artifacts, directory / "tree_phylogenetic_imputation.svg", branch_length_mode
        )
