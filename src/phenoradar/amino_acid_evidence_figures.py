"""Amino-acid site evidence using the expression-mode figure layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from phenoradar import figures
from phenoradar.colors import binary_trait_colors, figure_colors
from phenoradar.config import AppConfig
from phenoradar.figure_runtime import trait_label
from phenoradar.metrics import FIXED_PROBABILITY_THRESHOLD_VALUE

_KEY = ["scope", "orthogroup", "alignment_pos_1based", "residue"]
_SHADES = ("#e9ebed", "#a1a7ad", "#404750")


def _frequency_summary(reference: pl.DataFrame) -> pl.DataFrame:
    """Summarize each training group once, using one observed frequency per species."""
    f = pl.col("frequency").cast(pl.Float64)
    return (
        reference.filter(f.is_finite())
        .group_by("scope", "feature", "label")
        .agg(
            (f == 0).mean().alias("zero"),
            f.is_between(0., 1., closed="none").mean().alias("intermediate"),
            (f == 1).mean().alias("one"),
            f.mean().alias("mean"),
        )
    )


def draw_residue_frequencies(
    ax: Any, features: list[str], reference: pl.DataFrame, target: np.ndarray,
    trait: str, context: str, frequency_label: str,
) -> Any:
    """Pair per-group species fractions with means on the original frequency scale."""
    bounds = ax.get_position()
    x, y, w, h = bounds.bounds
    ax.set_position([x, y, w * .465, h])
    freq = ax.figure.add_axes([x + w * .55, y, w * .45, h], sharey=ax)
    for panel in (ax, freq):
        panel.tick_params(axis="y", left=False, labelleft=False)
        panel.tick_params(axis="x", pad=2.5, length=3)
    ax.set_xlim(-.11, 1.012)
    ax.set_xticks([0, .5, 1], ["0", "50", "100"])
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xlabel("Species (%)")
    freq.set_xlim(-.058, 1.058)
    freq.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    freq.set_xlabel(frequency_label)
    for tick in (0, .5, 1):
        freq.axvline(tick, color="#d9dddd", lw=.35, zorder=0)

    rows = np.arange(len(features))
    index = {feature: i for i, feature in enumerate(features)}
    means = np.full((len(features), 2), np.nan)
    fractions = np.zeros((len(features), 2, 3))
    for item in reference.iter_rows(named=True):
        i, group = index[item["feature"]], item["label"]
        means[i, group] = item["mean"]
        fractions[i, group] = item["zero"], item["intermediate"], item["one"]

    # Keep bars and marker offsets compact even on a one-site page.
    scale = min(1., 7.5 * len(rows) / (h * ax.figure.get_figheight() * 25.4))
    colors = binary_trait_colors()
    markers = ("o", "^")
    for g, marker in enumerate(markers):
        valid = np.isfinite(means[:, g])
        pos = rows[valid] + (-.142 if g == 0 else .142) * scale
        left = np.zeros(len(pos))
        for width, shade in zip(fractions[valid, g].T, _SHADES, strict=True):
            nz = width > 0
            ax.barh(pos[nz], width[nz], left=left[nz], height=.207 * scale,
                    color=shade, edgecolor="none", linewidth=0)
            left += width
        ax.scatter(np.full(len(pos), -.061), pos, color=colors[g], marker=marker,
                   s=(10.5, 14)[g], lw=0)

    # Separate near-coincident means vertically. The diamond has its own track.
    offsets = np.full_like(means, -.075)
    offsets[np.abs(means[:, 0] - means[:, 1]) < .079] = (-.235, 0.)
    positions = rows[:, None] + offsets * scale
    paired = np.isfinite(means).all(axis=1)
    freq.plot(means[paired].T, positions[paired].T, lw=.8, color="#a8acaf",
              zorder=1, solid_capstyle="butt")
    handles = []
    for g, marker in enumerate(markers):
        valid = np.isfinite(means[:, g])
        freq.scatter(means[valid, g], positions[valid, g], color=colors[g], marker=marker,
                     s=(15, 20)[g], edgecolor="white", linewidth=.32, zorder=2)
        name = trait_label(g, ("Non-C4", "C4")[g] if trait == "C4" else f"Known {g}")
        handles.append(Line2D([], [], color=colors[g], marker=marker, linestyle="none",
                              markersize=(3.7, 4.2)[g], markeredgewidth=0, label=f"{name} mean"))
    ink = figure_colors().foreground
    observed = np.isfinite(target)
    freq.scatter(target[observed], rows[observed] + .221 * scale, s=9.7, marker="D",
                 color=ink, edgecolor="white", lw=.33, zorder=3)
    label = {"cv_error": "OOF", "external_test": "Test"}.get(context, "Focal")
    handles.append(Line2D([], [], color=ink, marker="D", linestyle="none",
                          markersize=3, markeredgewidth=0, label=label))
    states = [Patch(facecolor=c, edgecolor="none", label=t)
              for c, t in zip(_SHADES, ("f=0", "0<f<1", "f=1"), strict=True)]
    style = dict(loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False,
                 borderaxespad=0, borderpad=.4, handletextpad=.33, handlelength=.92, fontsize=6)
    key = ax.legend(handles=states, ncol=3, columnspacing=.5, **style)
    # Long user-configured trait names must not run into the composition key.
    for columns in (3, 2, 1):
        groups = freq.legend(handles=handles, ncol=columns, columnspacing=.54, **style)
        if groups.get_window_extent().x0 >= key.get_window_extent().x1:
            break
    return freq


def write_figures(output: Path, stage: str, summary: pl.DataFrame, features: pl.DataFrame,
                  reference: pl.DataFrame, predictions: pl.DataFrame, config: AppConfig,
                  annotations: pl.DataFrame | None) -> None:
    candidate = stage == "inference"
    root = output / stage / "figures" / ("candidate_evidence" if candidate else "species_evidence")
    context = {"cv": "cv_error", "inference": "candidate", "external_test": "external_test"}[stage]
    trait = config.dataset.metadata.trait_state_col
    weighted = config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
    frequency_label = "TPM-weighted f" if weighted else "Residue frequency"
    # Key each state separately even when several sites belong to the same OG.
    addresses = features.select(_KEY).unique()
    addresses = addresses.with_columns(pl.Series("feature", [
        json.dumps(row, separators=(",", ":")) for row in addresses.select(_KEY[1:]).iter_rows()
    ], dtype=pl.String))
    features = features.join(addresses, on=_KEY)
    if not addresses.is_empty():
        reference = _frequency_summary(reference.join(addresses, on=_KEY))
    used: dict[str, set[str]] = {}
    manifest = []
    for target in summary.iter_rows(named=True):
        if candidate:
            group, _ = figures._candidate_phylo_group(target)
            folder = f"{group}/{figures._candidate_probability_bin(target['prob'])}"
            target["phylo_group"] = group
        else:
            folder = figures._species_evidence_directory(target)
        filename = figures._candidate_filename(target["species"],
                                                used_names=used.setdefault(folder, set()))
        relative = Path(folder) / filename
        selected = ((pl.col("scope") == target["scope"]) & (pl.col("species") == target["species"]))
        rows = features.filter(selected).sort("local_rank")
        probabilities = predictions.filter(pl.col("species") == target["species"])
        if stage == "cv":
            probabilities = (probabilities.filter(pl.col("scope") == target["scope"])
                             .sort("model_id").with_row_index("model_index"))
        model_label, model_rows = figures._evidence_model_rows(probabilities, context)
        # System Arial can lack the subscript digits in trait labels such as C₃ and C₄.
        with plt.rc_context({"font.family": "DejaVu Sans"}):
            if rows.height:
                training = reference.filter(pl.col("scope") == target["scope"]).join(
                    rows.select("feature"), on="feature", how="semi", maintain_order="left")
                fig = figures._evidence_panels(
                    candidate=target, ordered=rows, reference=training,
                    target_column="target_frequency", frequency_label=frequency_label,
                    model_rows=model_rows, model_label=model_label,
                    orthogroup_annotations=annotations, trait_name=trait, evidence_context=context,
                )
            else:
                fig, axis = plt.subplots(figsize=(3.1, 2.4), dpi=figures._FIG_DPI)
                figures._draw_evidence_probabilities(
                    axis, target, model_label, model_rows, context, trait,
                    FIXED_PROBABILITY_THRESHOLD_VALUE,
                )
                figures._draw_evidence_title(fig, target["species"])
            figures._save_figure(fig, root / relative, layout=False, compact=True)
        for extension in config.report.figures.formats:
            manifest.append({**target, "n_features": len(rows),
                             "figure_path": str(relative.with_suffix(f".{extension}"))})
    name = "candidate_manifest.tsv" if candidate else "species_manifest.tsv"
    pl.DataFrame(manifest, infer_schema_length=None).write_csv(root / name, separator="\t")
