"""Prediction populations shared by figures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree as ET

import polars as pl

from phenoradar.config.schema import FigureFormat
from phenoradar.figure_runtime import figure_formats
from phenoradar.metrics import FIXED_PROBABILITY_THRESHOLD_VALUE

_SVG_NS = "http://www.w3.org/2000/svg"

_LEGACY_FIGURE_STEMS: dict[str, tuple[str, ...]] = {
    "amino_acid_composition_by_group_prediction": ("amino_acid_group_prediction_composition",),
    "amino_acid_composition_by_group_trait": ("amino_acid_group_trait_composition",),
    "confusion_matrix": ("cv_confusion_matrix", "external_confusion_matrix"),
    "feature_coefficients_signed_top": (
        "coefficients_signed_top",
        "final_refit_coefficients_signed_top",
    ),
    "feature_expression_by_confusion": ("top_feature_expression_by_confusion",),
    "feature_filter_funnel": ("final_refit_feature_filter_funnel",),
    "feature_importance_top": ("final_refit_feature_importance_top",),
    "feature_selection_jaccard_heatmap": ("feature_set_jaccard_heatmap",),
    "log_loss_by_split": ("cv_loss_by_split", "final_refit_loss_by_split"),
    "model_selection_curve": (
        "model_selection",
        "model_selection_one_se_curve",
        "final_refit_model_selection",
        "final_refit_model_selection_one_se_curve",
        "model_selection_trials",
        "final_refit_model_selection_trials",
    ),
    "model_vs_phylogenetic_probability": ("phylogenetic_comparison",),
    "nonzero_feature_count_by_fold": ("non_zero_feature_count_by_fold",),
    "og_expression_by_group_trait_heatmap": ("og_expression_group_trait_heatmap",),
    "performance_metrics": ("cv_metrics_overview",),
    "performance_metrics_cv_vs_external_test": ("cv_external_metric_comparison",),
    "performance_metrics_group_bootstrap": ("group_bootstrap_metrics",),
    "phylogenetic_imputation_tree": ("tree_phylogenetic_imputation",),
    "pr_curve_macro": ("pr_curve_cv_macro",),
    "pr_curve_pooled": ("pr_curve_cv", "external_pr_curve"),
    "prediction_uncertainty": ("predict_uncertainty",),
    "probability_distribution": (
        "inference_probability_distribution",
        "predict_probability_distribution",
    ),
    "roc_curve_macro": ("roc_curve_cv_macro",),
    "roc_curve_pooled": ("roc_curve_cv", "external_roc_curve"),
    "species_probability_by_fold_and_trait": ("cv_fold_trait_probability",),
    "species_probability_by_trait": (
        "cv_species_probability_by_trait",
        "external_species_probability_by_trait",
    ),
}


def prediction_figure_populations(
    predictions: dict[str, pl.DataFrame],
) -> Iterator[tuple[str, dict[str, pl.DataFrame]]]:
    """Yield all-species and accepted-only plotting copies when abstention is present.

    All-species classification shows the raw fixed-threshold decision, including
    decisions that were withheld. Saved prediction tables retain selective labels.
    """
    if not any("decision_status" in frame.columns for frame in predictions.values()):
        yield "", predictions
        return
    for accepted_only in (False, True):
        frames = {}
        for name, frame in predictions.items():
            selected = (
                frame.filter(pl.col("decision_status") == "accepted")
                if accepted_only and "decision_status" in frame.columns
                else frame
            )
            selected = selected.drop("pred_label_selective", "decision_status", strict=False)
            # Tree annotations already contain nullable selective prediction labels.
            if "prob" in selected.columns:
                selected = selected.with_columns(
                    (pl.col("prob") >= FIXED_PROBABILITY_THRESHOLD_VALUE).cast(pl.Int64).alias(col)
                    for col in ("pred_label", "pred_label_fixed_threshold")
                    if col in selected.columns
                )
            frames[name] = selected
        yield "_accepted_only" if accepted_only else "", frames


def population_figure_path(path: Path, suffix: str) -> Path:
    """Keep the same basename in a separate directory for selective figures."""
    if suffix == "_accepted_only":
        return path.parent / "accepted_only" / path.name
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def remove_legacy_figure(path: Path) -> None:
    """Remove superseded figure names after their replacement was written successfully."""
    old_stems = _LEGACY_FIGURE_STEMS.get(path.stem, ())
    for extension in (".svg", ".pdf"):
        for stem in old_stems:
            path.with_name(f"{stem}{extension}").unlink(missing_ok=True)
        if path.parent.name == "accepted_only":
            for stem in old_stems:
                legacy = path.parent.parent / f"{stem}_accepted_only{extension}"
                legacy.unlink(missing_ok=True)
    if path.parent.name == "accepted_only":
        legacy = path.parent.parent / f"{path.stem}_accepted_only{path.suffix}"
        legacy.unlink(missing_ok=True)


def write_population_message(
    path: Path, message: str, *, formats: tuple[FigureFormat, ...] | None = None,
) -> None:
    """Make undefined populations explicit, including trees with too few tips."""
    selected = formats if formats is not None else figure_formats.get()
    if "pdf" in selected:
        from matplotlib.figure import Figure

        from phenoradar.figures import _save_figure

        fig = Figure(figsize=(7.5, 1.875), facecolor="white")
        fig.text(15 / 720, 1 - 65 / 180, message, fontsize=9)
        _save_figure(fig, path, formats=("pdf",), layout=False)
    if "svg" not in selected:
        return
    path = path.with_suffix(".svg")
    root = ET.Element(
        f"{{{_SVG_NS}}}svg",
        {
            "width": "720px",
            "height": "180px",
            "viewBox": "0 0 720 180",
        },
    )
    ET.SubElement(
        root,
        f"{{{_SVG_NS}}}rect",
        {
            "width": "100%",
            "height": "100%",
            "fill": "white",
        },
    )
    text = ET.SubElement(
        root,
        f"{{{_SVG_NS}}}text",
        {
            "x": "15",
            "y": "65",
            "style": "font-family: sans-serif; font-size: 12px",
        },
    )
    text.text = message
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    remove_legacy_figure(path)
