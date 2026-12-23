from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_hex

import phenoradar.figures as figures_mod
from phenoradar.figures import (
    FigureError,
    write_predict_figures,
    write_report_figures,
    write_run_figures,
)

pytestmark = pytest.mark.usefixtures("svg_figures")


def _svg_text_y_and_viewbox_height(svg_path: Path, text: str) -> tuple[float, float]:
    root = ET.parse(svg_path).getroot()
    viewbox_height = float(root.attrib["viewBox"].split()[3])
    for element in root.iter():
        if element.tag.endswith("text") and "".join(element.itertext()) == text:
            if "y" in element.attrib:
                return float(element.attrib["y"]), viewbox_height
            return min(_svg_text_translate_y_values(svg_path, text)), viewbox_height
    raise AssertionError(f"{text!r} not found in {svg_path}")


def _svg_text_values(svg_path: Path) -> set[str]:
    root = ET.parse(svg_path).getroot()
    return {"".join(element.itertext()) for element in root.iter() if element.tag.endswith("text")}


def _svg_viewbox_size(svg_path: Path) -> tuple[float, float]:
    root = ET.parse(svg_path).getroot()
    _, _, width, height = root.attrib["viewBox"].split()
    return float(width), float(height)


def _svg_text_translate_y_values(svg_path: Path, text: str) -> list[float]:
    root = ET.parse(svg_path).getroot()
    values: list[float] = []
    for element in root.iter():
        if not element.tag.endswith("text") or "".join(element.itertext()) != text:
            continue
        transform = element.attrib.get("transform", "")
        match = re.search(r"translate\([^ ,]+[ ,]+([^ )]+)\)", transform)
        if match is not None:
            values.append(float(match.group(1)))
    return values


def _minimal_metrics_cv() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "aggregate_scope": "NA",
                "fold_id": "0",
                "metric": "mcc",
                "metric_value": 0.5,
                "n_pos": 1,
                "n_neg": 1,
                "n_valid_folds": None,
            },
            {
                "aggregate_scope": "macro",
                "fold_id": "NA",
                "metric": "mcc",
                "metric_value": 0.5,
                "n_pos": 1,
                "n_neg": 1,
                "n_valid_folds": 1,
            },
            {
                "aggregate_scope": "micro",
                "fold_id": "NA",
                "metric": "mcc",
                "metric_value": 0.5,
                "n_pos": 1,
                "n_neg": 1,
                "n_valid_folds": 1,
            },
        ]
    )


def _minimal_group_bootstrap_metrics() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "metric": ["roc_auc", "brier"],
            "point_estimate": [0.8, 0.15],
            "ci_lower": [0.65, 0.1],
            "ci_upper": [0.9, 0.22],
            "confidence_level": [0.95, 0.95],
            "n_resamples": [2000, 2000],
            "n_valid_resamples": [1980, 2000],
            "valid_resample_fraction": [0.99, 1.0],
            "n_groups": [20, 20],
            "group_col": ["family", "family"],
            "bootstrap_method": ["percentile_group", "percentile_group"],
            "seed": [123, 123],
        }
    )


def test_write_predict_figures_requires_uncertainty_when_requested(tmp_path) -> None:
    with pytest.raises(FigureError):
        write_predict_figures(
            run_dir=tmp_path / "predict_run",
            pred_predict=pl.DataFrame(
                {
                    "species": ["sp1", "sp2"],
                    "prob": [0.1, 0.9],
                    "pred_label_fixed_threshold": [0, 1],
                }
            ),
            require_uncertainty=True,
        )


def test_write_run_figures_does_not_emit_ensemble_uncertainty(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=pl.DataFrame(
            {
                "fold_id": ["0"],
                "model_index": [0],
                "species": ["sp1"],
                "prob": [0.2],
            }
        ),
        model_selection_trials=None,
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    assert not (figures_dir / "ensemble_uncertainty.svg").exists()
    assert warnings == []


def _minimal_oof() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id": ["0", "0", "1", "1"],
            "species": ["sp1", "sp2", "sp3", "sp4"],
            "label": [0, 1, 0, 1],
            "prob": [0.2, 0.8, 0.3, 0.7],
        }
    )


def _confusion_oof() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id": ["0", "0", "0", "0"],
            "species": ["sp_tp", "sp_fn", "sp_tn", "sp_fp"],
            "label": [1, 1, 0, 0],
            "prob": [0.8, 0.2, 0.2, 0.8],
        }
    )


def _minimal_top_feature_expression() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "species": [
                "sp_tp",
                "sp_tp",
                "sp_fn",
                "sp_fn",
                "sp_tn",
                "sp_tn",
                "sp_fp",
                "sp_fp",
            ],
            "feature": ["OG1", "OG2"] * 4,
            "tpm": [15.0, 2.0, 1.0, 8.0, 0.0, 12.0, 6.0, 3.0],
        }
    )


def _minimal_loss_by_split() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id": ["0", "0", "1", "1"],
            "split": ["train", "validation", "train", "validation"],
            "metric": ["log_loss", "log_loss", "log_loss", "log_loss"],
            "metric_value": [0.30, 0.45, 0.35, 0.50],
        }
    )


def _minimal_final_refit_loss_by_split() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "split": ["train", "external_test"],
            "metric": ["log_loss", "log_loss"],
            "metric_value": [0.32, 0.51],
        }
    )


def _minimal_classification_summary() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "pool": ["validation_oof", "external_test"],
            "fold_id": ["NA", "NA"],
            "threshold_name": [
                "fixed_probability_threshold",
                "fixed_probability_threshold",
            ],
            "threshold_value": [0.5, 0.5],
            "n_total": [4, 2],
            "tp": [2, 1],
            "fp": [0, 0],
            "tn": [2, 1],
            "fn": [0, 0],
            "accuracy": [1.0, 1.0],
            "precision": [1.0, 1.0],
            "recall": [1.0, 1.0],
            "f1": [1.0, 1.0],
            "mcc": [1.0, 1.0],
        }
    )


def _minimal_feature_importance() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "importance_mean": [0.7, 0.3],
            "importance_std": [0.0, 0.0],
            "n_models": [1, 1],
            "method": ["coef_abs_l1_norm", "coef_abs_l1_norm"],
        }
    )


def _minimal_orthogroup_annotations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "orthogroup_annotation_taxid": ["3193", "3193"],
            "orthogroup_annotation": [
                "beta carbonic anhydrase with a deliberately long wrapped "
                "photosynthetic annotation",
                "hypothetical protein",
            ],
        }
    )


def _minimal_feature_importance_by_fold() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id": ["0", "1", "0", "1"],
            "feature": ["OG1", "OG1", "OG2", "OG2"],
            "importance_mean": [0.8, 0.6, 0.2, 0.4],
            "n_models": [1, 1, 1, 1],
            "method": ["coef_abs_l1_norm"] * 4,
        }
    )


def _minimal_feature_stability_by_fold_pair() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id_a": ["0"],
            "fold_id_b": ["1"],
            "jaccard": [0.5],
        }
    )


def _minimal_feature_filter_counts() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "scope": ["outer_fold", "outer_fold", "outer_fold", "outer_fold"],
            "fold_id": ["0", "0", "1", "1"],
            "sample_set_id": [0, 1, 0, 1],
            "n_features_before": [100, 100, 100, 100],
            "n_features_after_sparse_feature_filter": [80, 82, 78, 79],
            "n_features_after_low_variance": [60, 61, 59, 60],
            "n_features_after_correlation": [52, 53, 50, 52],
            "n_features_after_all": [52, 53, 50, 52],
        }
    )


def _minimal_feature_filter_counts_summary() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "scope": ["outer_fold"] * 6,
            "stage": [
                "n_features_before",
                "n_features_after_sparse_feature_filter",
                "n_features_after_low_variance",
                "n_features_after_ranked_feature_filter",
                "n_features_after_correlation",
                "n_features_after_all",
            ],
            "n_records": [4, 4, 4, 4, 4, 4],
            "n_features_min": [100, 78, 59, 58, 50, 50],
            "n_features_q1": [100.0, 78.75, 59.75, 58.5, 51.5, 51.5],
            "n_features_median": [100.0, 79.5, 60.0, 59.0, 52.0, 52.0],
            "n_features_mean": [100.0, 79.75, 60.0, 59.0, 51.75, 51.75],
            "n_features_q3": [100.0, 80.5, 60.25, 59.5, 52.25, 52.25],
            "n_features_max": [100, 82, 61, 60, 53, 53],
            "retained_ratio_min": [1.0, 0.78, 0.59, 0.58, 0.50, 0.50],
            "retained_ratio_q1": [1.0, 0.7875, 0.5975, 0.585, 0.515, 0.515],
            "retained_ratio_median": [1.0, 0.795, 0.60, 0.59, 0.52, 0.52],
            "retained_ratio_mean": [1.0, 0.7975, 0.60, 0.59, 0.5175, 0.5175],
            "retained_ratio_q3": [1.0, 0.805, 0.6025, 0.595, 0.5225, 0.5225],
            "retained_ratio_max": [1.0, 0.82, 0.61, 0.60, 0.53, 0.53],
        }
    )


def _minimal_final_refit_feature_filter_counts_summary() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "scope": ["final_refit"] * 6,
            "stage": [
                "n_features_before",
                "n_features_after_sparse_feature_filter",
                "n_features_after_low_variance",
                "n_features_after_ranked_feature_filter",
                "n_features_after_correlation",
                "n_features_after_all",
            ],
            "n_records": [2, 2, 2, 2, 2, 2],
            "n_features_min": [120, 90, 70, 52, 48, 48],
            "n_features_q1": [122.0, 94.0, 73.0, 53.0, 49.0, 49.0],
            "n_features_median": [123.4, 98.7, 75.5, 54.3, 50.5, 50.5],
            "n_features_mean": [123.4, 98.7, 75.5, 54.3, 50.5, 50.5],
            "n_features_q3": [125.0, 101.0, 78.0, 55.0, 52.0, 52.0],
            "n_features_max": [127, 104, 81, 56, 53, 53],
            "retained_ratio_min": [1.0, 0.75, 0.58, 0.43, 0.40, 0.40],
            "retained_ratio_q1": [1.0, 0.77, 0.60, 0.44, 0.41, 0.41],
            "retained_ratio_median": [1.0, 0.80, 0.61, 0.44, 0.41, 0.41],
            "retained_ratio_mean": [1.0, 0.80, 0.61, 0.44, 0.41, 0.41],
            "retained_ratio_q3": [1.0, 0.82, 0.63, 0.45, 0.42, 0.42],
            "retained_ratio_max": [1.0, 0.84, 0.65, 0.46, 0.43, 0.43],
        }
    )


def _minimal_model_sparsity() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "scope": ["outer_fold", "outer_fold", "outer_fold", "outer_fold"],
            "fold_id": ["0", "0", "1", "1"],
            "sample_set_id": [0, 1, 0, 1],
            "model_index": [0, 1, 2, 3],
            "model_name": ["logistic_elasticnet"] * 4,
            "n_features_after_all": [52, 53, 50, 52],
            "n_nonzero_features": [24, 25, 21, 22],
            "nonzero_ratio": [24 / 52, 25 / 53, 21 / 50, 22 / 52],
            "count_method": ["coef_abs_gt_tol"] * 4,
            "reason": ["ok"] * 4,
        }
    )


def test_format_float_returns_nan_for_none_and_nan() -> None:
    assert figures_mod._format_float(None) == "NaN"
    assert figures_mod._format_float(float("nan")) == "NaN"


def test_place_x_axis_at_zero_moves_bottom_spine() -> None:
    fig, ax = figures_mod.plt.subplots()
    try:
        figures_mod._place_x_axis_at_zero(ax)

        assert ax.spines["bottom"].get_position() == ("data", 0.0)
    finally:
        figures_mod.plt.close(fig)


def _minimal_coefficients() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "coef_mean": [0.2, -0.1],
            "coef_std": [0.0, 0.0],
            "n_models": [1, 1],
            "method": ["coef_signed", "coef_signed"],
            "reason": ["NA", "NA"],
        }
    )


def test_write_predict_figures_writes_uncertainty_when_available(tmp_path: Path) -> None:
    write_predict_figures(
        run_dir=tmp_path / "predict_run",
        pred_predict=pl.DataFrame(
            {
                "species": ["sp1", "sp2"],
                "prob": [0.1, 0.9],
                "pred_label_fixed_threshold": [0, 1],
                "uncertainty_std": [0.01, 0.02],
            }
        ),
        require_uncertainty=True,
    )

    figures_dir = tmp_path / "predict_run" / "inference" / "figures"
    assert (figures_dir / "probability_distribution.svg").exists()
    assert (figures_dir / "prediction_uncertainty.svg").exists()


def test_write_predict_figures_skips_uncertainty_when_not_required(tmp_path: Path) -> None:
    write_predict_figures(
        run_dir=tmp_path / "predict_run",
        pred_predict=pl.DataFrame(
            {
                "species": ["sp1", "sp2"],
                "prob": [0.1, 0.9],
                "pred_label_fixed_threshold": [0, 1],
            }
        ),
        require_uncertainty=False,
    )

    figures_dir = tmp_path / "predict_run" / "inference" / "figures"
    assert (figures_dir / "probability_distribution.svg").exists()
    assert not (figures_dir / "prediction_uncertainty.svg").exists()


def test_write_run_figures_writes_required_artifacts(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        coefficients=_minimal_coefficients(),
        feature_stability_by_fold_pair=_minimal_feature_stability_by_fold_pair(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        loss_by_split_cv=_minimal_loss_by_split(),
    )

    cv_figures_dir = tmp_path / "run" / "cv" / "figures"
    external_figures_dir = tmp_path / "run" / "external_test" / "figures"
    inference_figures_dir = tmp_path / "run" / "inference" / "figures"
    assert cv_figures_dir.is_dir()
    assert external_figures_dir.is_dir()
    assert inference_figures_dir.is_dir()
    assert (cv_figures_dir / "performance_metrics.svg").exists()
    cv_loss_path = cv_figures_dir / "log_loss_by_split.svg"
    assert cv_loss_path.exists()
    label_y, viewbox_height = _svg_text_y_and_viewbox_height(cv_loss_path, "Log loss")
    assert label_y < viewbox_height
    assert (cv_figures_dir / "feature_importance_top.svg").exists()
    assert (cv_figures_dir / "feature_importance_by_fold_heatmap.svg").exists()
    assert (cv_figures_dir / "feature_coefficients_signed_top.svg").exists()
    assert not (cv_figures_dir / "feature_stability_top.svg").exists()
    assert (cv_figures_dir / "feature_selection_jaccard_heatmap.svg").exists()
    assert (cv_figures_dir / "species_probability_by_trait.svg").exists()
    assert (cv_figures_dir / "species_probability_by_fold_and_trait.svg").exists()
    assert (cv_figures_dir / "roc_curve_pooled.svg").exists()
    assert (cv_figures_dir / "pr_curve_pooled.svg").exists()
    assert (cv_figures_dir / "roc_curve_macro.svg").exists()
    assert "Mean average precision = " in (
        cv_figures_dir / "pr_curve_macro.svg"
    ).read_text()
    assert not (external_figures_dir / "log_loss_by_split.svg").exists()
    assert not (external_figures_dir / "species_probability_by_trait.svg").exists()
    assert not (inference_figures_dir / "probability_distribution.svg").exists()
    assert not (inference_figures_dir / "species_probability_cv_and_inference.svg").exists()
    assert warnings == []


def test_write_run_figures_writes_top_feature_expression_by_confusion(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_confusion_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        top_feature_expression=_minimal_top_feature_expression(),
        trait_name="C4",
        orthogroup_annotations=_minimal_orthogroup_annotations(),
    )

    figure_path = tmp_path / "run" / "cv" / "figures" / "feature_expression_by_confusion.svg"
    assert figure_path.exists()
    svg_text = figure_path.read_text(encoding="utf-8")
    assert "Top-feature expression by OOF confusion group" not in svg_text
    assert "Features ordered by mean CV importance" not in svg_text
    assert r"$\log_2(\mathrm{TPM}+1)$" in svg_text
    assert "beta carbonic anhydrase" in svg_text
    assert "photosynthetic annotation" in svg_text
    assert "OG1" in svg_text
    assert "importance=" not in svg_text
    assert "β=" not in svg_text
    assert "higher" not in svg_text
    assert "C4=1" not in svg_text
    for group in ["TP", "FN", "TN", "FP"]:
        assert group in svg_text
    annotation_line = next(
        text for text in _svg_text_values(figure_path) if "beta carbonic anhydrase" in text
    )
    upper_label_y = _svg_text_translate_y_values(figure_path, annotation_line)
    assert "n=1/1" not in svg_text
    group_label_y, _ = _svg_text_y_and_viewbox_height(figure_path, "TP")
    x_label_y, viewbox_height = _svg_text_y_and_viewbox_height(
        figure_path,
        "Classification outcome",
    )
    assert upper_label_y and min(upper_label_y) > 0
    assert group_label_y + 8 < x_label_y < viewbox_height
    assert warnings == []


def test_top_feature_expression_by_confusion_rejects_duplicate_cv_species(
    tmp_path: Path,
) -> None:
    duplicate_oof = pl.concat([_confusion_oof(), _confusion_oof().head(1)])

    with pytest.raises(FigureError, match="one row per species"):
        figures_mod._top_feature_expression_by_confusion(
            oof_predictions=duplicate_oof,
            top_feature_expression=_minimal_top_feature_expression(),
            feature_importance=_minimal_feature_importance(),
            coefficients=_minimal_coefficients(),
            out_path=tmp_path / "figure.svg",
        )


def test_write_run_figures_writes_group_bootstrap_confidence_intervals(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        group_bootstrap_metrics=_minimal_group_bootstrap_metrics(),
    )

    figure_path = tmp_path / "run" / "cv" / "figures" / "performance_metrics_group_bootstrap.svg"
    assert figure_path.exists()
    svg_text = figure_path.read_text(encoding="utf-8")
    assert "OOF group-bootstrap confidence intervals" not in svg_text
    assert "Metric value" in svg_text
    assert not figure_path.with_suffix(".caption.txt").exists()
    for metadata in ("group_col=", "groups=", "resamples=", "minimum valid"):
        assert metadata not in svg_text
    assert warnings == []


def test_write_run_figures_parallel_workers_write_required_artifacts(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        loss_by_split_cv=_minimal_loss_by_split(),
        parallel_workers=2,
    )

    cv_figures_dir = tmp_path / "run" / "cv" / "figures"
    assert (cv_figures_dir / "performance_metrics.svg").exists()
    assert (cv_figures_dir / "feature_importance_top.svg").exists()
    assert (cv_figures_dir / "feature_importance_by_fold_heatmap.svg").exists()
    assert (cv_figures_dir / "feature_coefficients_signed_top.svg").exists()
    assert (cv_figures_dir / "roc_curve_pooled.svg").exists()
    assert (cv_figures_dir / "pr_curve_pooled.svg").exists()
    assert warnings == []


def test_write_run_figures_uses_annotations_in_standard_feature_figures(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        coefficients=_minimal_coefficients().with_columns(
            pl.when(pl.col("feature") == "OG2").then(-9.0).otherwise(pl.col("coef_mean"))
            .alias("coef_mean")
        ),
        ensemble_model_probs=None,
        model_selection_trials=None,
        orthogroup_annotations=_minimal_orthogroup_annotations(),
        top_features=1,
    )

    cv_figures_dir = tmp_path / "run" / "cv" / "figures"
    feature_importance_svg = (cv_figures_dir / "feature_importance_top.svg").read_text(
        encoding="utf-8"
    )
    heatmap_svg = (cv_figures_dir / "feature_importance_by_fold_heatmap.svg").read_text(
        encoding="utf-8"
    )
    coefficients_svg = (cv_figures_dir / "feature_coefficients_signed_top.svg").read_text(
        encoding="utf-8"
    )
    assert "beta carbonic anhydrase" in feature_importance_svg
    assert "(OG1)" in feature_importance_svg
    assert "beta carbonic anhydrase" in heatmap_svg
    assert "beta carbonic anhydrase" in coefficients_svg
    assert "OG2" not in coefficients_svg
    assert not (cv_figures_dir / "feature_importance_top_annotated.svg").exists()
    assert not (cv_figures_dir / "feature_importance_by_fold_heatmap_annotated.svg").exists()
    assert not (cv_figures_dir / "coefficients_signed_top_annotated.svg").exists()
    assert warnings == []


def test_write_run_figures_writes_feature_filter_and_sparsity_figures(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        feature_filter_counts_summary=pl.concat(
            [
                _minimal_feature_filter_counts_summary(),
                _minimal_final_refit_feature_filter_counts_summary(),
            ],
            how="vertical_relaxed",
        ),
        feature_filter_funnel_stage_order=[
            "n_features_before",
            "n_features_after_sparse_feature_filter",
            "n_features_after_ranked_feature_filter",
        ],
        model_sparsity=_minimal_model_sparsity(),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    model_figures_dir = tmp_path / "run" / "model" / "figures"
    assert (figures_dir / "feature_filter_funnel.svg").exists()
    funnel_svg = (figures_dir / "feature_filter_funnel.svg").read_text(encoding="utf-8")
    final_refit_funnel_path = model_figures_dir / "feature_filter_funnel.svg"
    assert final_refit_funnel_path.exists()
    final_refit_funnel_svg = final_refit_funnel_path.read_text(encoding="utf-8")
    funnel_text = _svg_text_values(figures_dir / "feature_filter_funnel.svg")
    final_refit_funnel_text = _svg_text_values(final_refit_funnel_path)
    assert "Feature selection step" in funnel_svg
    assert "Number of selected features" in funnel_svg
    assert "Number of features" not in funnel_svg
    assert "Feature Count" not in funnel_svg
    assert "n=4" not in funnel_svg
    assert "median" in funnel_svg
    assert "IQR (25-75%)" in funnel_svg
    assert "min-max" in funnel_svg
    assert "outer_fold (median" not in funnel_svg
    assert "Input" in funnel_svg
    assert "Sparse feature" in funnel_svg
    assert "Ranked filter" in funnel_svg
    assert "sparse_feature" not in funnel_svg
    assert "Low variance" not in funnel_svg
    assert "Correlation" not in funnel_svg
    assert "Final" not in funnel_svg
    assert "123.4" in final_refit_funnel_svg
    assert "79.5" in funnel_text
    assert "123.4" not in funnel_text
    assert "123.4" in final_refit_funnel_text
    assert "79.5" not in final_refit_funnel_text
    assert not (figures_dir / "selected_features_by_fold_after_preprocessing.svg").exists()
    assert not (figures_dir / "selected_features_after_preprocessing.svg").exists()
    assert not (figures_dir / "selected_features_by_fold.svg").exists()
    assert (figures_dir / "nonzero_feature_count_by_fold.svg").exists()
    assert not (figures_dir / "selected_feature_count_by_fold.svg").exists()
    count_svg = (figures_dir / "nonzero_feature_count_by_fold.svg").read_text(encoding="utf-8")
    assert "Number of non-zero features per model" in count_svg
    assert not (figures_dir / "model_sparsity_scatter.svg").exists()
    assert warnings == []


def test_write_run_figures_writes_external_trait_probability_when_available(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        loss_by_split_final_refit=_minimal_final_refit_loss_by_split(),
        classification_summary=_minimal_classification_summary(),
        pred_external_test=pl.DataFrame(
            {
                "species": ["sp5", "sp6"],
                "true_label": [0, 1],
                "prob": [0.3, 0.7],
                "pred_label_fixed_threshold": [0, 1],
            }
        ),
        pred_inference=pl.DataFrame(
            {
                "species": ["sp7", "sp8", "sp9"],
                "true_label": [None, None, None],
                "prob": [0.1, 0.55, 0.9],
            }
        ),
        final_refit_feature_importance=_minimal_feature_importance(),
        final_refit_coefficients=_minimal_coefficients(),
        final_refit_feature_importance_by_model=pl.DataFrame(
            {
                "model_index": [0, 0],
                "feature": ["OG1", "OG2"],
                "importance": [0.7, 0.3],
                "method": ["coef_abs_l1_norm", "coef_abs_l1_norm"],
            }
        ),
        final_refit_coefficients_by_model=pl.DataFrame(
            {
                "model_index": [0, 0],
                "feature": ["OG1", "OG2"],
                "coefficient": [0.2, -0.1],
                "method": ["coef_signed", "coef_signed"],
                "reason": ["NA", "NA"],
            }
        ),
        final_refit_top_feature_expression_external=pl.DataFrame(
            {
                "species": ["sp5", "sp5", "sp6", "sp6"],
                "feature": ["OG1", "OG2", "OG1", "OG2"],
                "tpm": [2.0, 8.0, 15.0, 1.0],
            }
        ),
    )

    external_figures_dir = tmp_path / "run" / "external_test" / "figures"
    inference_figures_dir = tmp_path / "run" / "inference" / "figures"
    final_refit_loss_path = external_figures_dir / "log_loss_by_split.svg"
    assert final_refit_loss_path.exists()
    label_y, viewbox_height = _svg_text_y_and_viewbox_height(final_refit_loss_path, "Log loss")
    assert label_y < viewbox_height
    loss_labels = _svg_text_values(final_refit_loss_path)
    assert {"Training set", "External test set"}.issubset(loss_labels)
    assert not {"train", "external_test", "0.32000000", "0.51000000"}.intersection(loss_labels)
    assert "#666666" in final_refit_loss_path.read_text()
    assert (external_figures_dir / "species_probability_by_trait.svg").exists()
    assert (external_figures_dir / "confusion_matrix.svg").exists()
    assert (external_figures_dir / "roc_curve_pooled.svg").exists()
    assert "Average precision = " in (external_figures_dir / "pr_curve_pooled.svg").read_text()
    assert (external_figures_dir / "feature_expression_by_confusion.svg").exists()
    model_figures_dir = tmp_path / "run" / "model" / "figures"
    final_importance_path = model_figures_dir / "feature_importance_top.svg"
    final_coefficients_path = model_figures_dir / "feature_coefficients_signed_top.svg"
    assert final_importance_path.exists()
    assert final_coefficients_path.exists()
    assert "Normalized feature importance per final model" in final_importance_path.read_text(
        encoding="utf-8"
    )
    assert "Signed coefficient" in final_coefficients_path.read_text(
        encoding="utf-8"
    )
    comparison_path = external_figures_dir / "performance_metrics_cv_vs_external_test.svg"
    assert comparison_path.exists()
    comparison_svg = comparison_path.read_text(encoding="utf-8")
    assert "CV (pooled)" in comparison_svg
    assert "CV (macro)" in comparison_svg
    assert "Log loss" in comparison_svg
    assert "Test set" in comparison_svg
    assert "0 (n = 1)" in comparison_svg
    assert "1 (n = 1)" in comparison_svg
    assert "MCC" in comparison_svg
    assert (inference_figures_dir / "probability_distribution.svg").exists()
    cv_inference_path = inference_figures_dir / "species_probability_cv_and_inference.svg"
    assert cv_inference_path.exists()
    cv_inference_svg = cv_inference_path.read_text(encoding="utf-8")
    assert "Unclassified" in cv_inference_svg
    assert "n=3" in cv_inference_svg
    assert not (tmp_path / "run" / "figures" / "performance_metrics.svg").exists()
    assert warnings == []


def test_write_report_figures_stage_breakdown_is_conditional(tmp_path: Path) -> None:
    report_dir_single = tmp_path / "report_single"
    write_report_figures(
        report_dir=report_dir_single,
        report_runs=pl.DataFrame(
            {
                "run_id": ["r1"],
                "metric_value": [0.9],
                "primary_metric": ["mcc"],
                "start_time": ["2026-01-01T00:00:00+00:00"],
                "execution_stage": ["full_run"],
            }
        ),
        report_ranking=pl.DataFrame(
            {
                "rank": [1],
                "run_id": ["r1"],
                "metric_name": ["mcc"],
                "metric_value": [0.9],
            }
        ),
    )
    assert not (report_dir_single / "figures" / "report_stage_breakdown.svg").exists()

    report_dir_multi = tmp_path / "report_multi"
    write_report_figures(
        report_dir=report_dir_multi,
        report_runs=pl.DataFrame(
            {
                "run_id": ["r1", "r2"],
                "metric_value": [0.9, 0.8],
                "primary_metric": ["mcc", "mcc"],
                "start_time": ["2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"],
                "execution_stage": ["full_run", "predict"],
            }
        ),
        report_ranking=pl.DataFrame(
            {
                "rank": [1, 2],
                "run_id": ["r1", "r2"],
                "metric_name": ["mcc", "mcc"],
                "metric_value": [0.9, 0.8],
            }
        ),
    )
    assert (report_dir_multi / "figures" / "report_stage_breakdown.svg").exists()


def test_report_metric_comparison_sorts_brier_lower_values_first() -> None:
    report_runs = pl.DataFrame(
        {
            "run_id": ["run_mid", "run_worst", "run_best"],
            "metric_value": [0.20, 0.40, 0.05],
            "primary_metric": ["brier", "brier", "brier"],
            "start_time": [
                "2026-01-02T00:00:00+00:00",
                "2026-01-03T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ],
        }
    )

    comparable = figures_mod._sorted_report_metric_rows(report_runs)

    assert comparable.select("run_id").to_series().to_list() == [
        "run_best",
        "run_mid",
        "run_worst",
    ]
    assert comparable.select("metric_value").to_series().to_list() == [0.05, 0.20, 0.40]
    assert figures_mod._report_metric_axis_label("brier") == "brier (lower is better)"
    assert (
        figures_mod._report_metric_axis_label("brier", "Brier score loss")
        == "Brier score loss [brier] (lower is better)"
    )


def test_write_report_figures_rejects_invalid_ranking_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError):
        write_report_figures(
            report_dir=tmp_path / "report",
            report_runs=pl.DataFrame(
                {
                    "run_id": ["r1"],
                    "metric_value": [0.9],
                    "primary_metric": ["mcc"],
                    "start_time": ["2026-01-01T00:00:00+00:00"],
                    "execution_stage": ["full_run"],
                }
            ),
            report_ranking=pl.DataFrame(
                {
                    "run_id": ["r1"],
                    "metric_value": [0.9],
                }
            ),
        )


def test_write_run_figures_ignores_empty_model_selection_trials_when_provided(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=pl.DataFrame(
            schema={
                "fold_id": pl.String,
                "sample_set_id": pl.Int64,
                "candidate_index": pl.Int64,
                "inner_fold_id": pl.String,
                "metric_name": pl.String,
                "metric_value": pl.Float64,
            }
        ),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    assert not (figures_dir / "model_selection_curve.svg").exists()
    assert warnings == []


def test_write_run_figures_writes_model_selection_curve_when_summary_provided(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        model_selection_trials_summary=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1", "1"],
                "sample_set_id": [0, 0, 0, 0],
                "candidate_index": [0, 1, 0, 1],
                "metric_name": ["mcc", "mcc", "mcc", "mcc"],
                "params_json": ["{}", '{"lambda":1.0}', "{}", '{"lambda":1.0}'],
                "n_inner_folds": [2, 2, 2, 2],
                "n_valid_inner_folds": [2, 2, 2, 2],
                "metric_value_mean": [0.40, 0.55, 0.38, 0.52],
                "metric_value_std": [0.02, 0.03, 0.01, 0.02],
            }
        ),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    svg_text = (figures_dir / "model_selection_curve.svg").read_text(encoding="utf-8")
    assert (figures_dir / "model_selection_curve.svg").exists()
    assert "Setting index" in svg_text
    assert "one-SE" not in svg_text
    assert not (figures_dir / "model_selection_trials.svg").exists()
    assert warnings == []


def test_write_run_figures_uses_log_loss_axis_label_for_model_selection_curve(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        model_selection_trials_summary=pl.DataFrame(
            {
                "fold_id": ["0", "0"],
                "sample_set_id": [0, 0],
                "candidate_index": [0, 1],
                "metric_name": ["log_loss", "log_loss"],
                "params_json": ["{}", '{"lambda":1.0}'],
                "n_inner_folds": [2, 2],
                "n_valid_inner_folds": [2, 2],
                "metric_value_mean": [0.40, 0.55],
                "metric_value_std": [0.02, 0.03],
            }
        ),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    svg_text = (figures_dir / "model_selection_curve.svg").read_text(encoding="utf-8")
    assert "Mean validation log loss" in svg_text
    assert warnings == []


def test_write_run_figures_hides_fixed_params_in_model_selection_labels(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        model_selection_trials_summary=pl.DataFrame(
            {
                "fold_id": ["0", "0"],
                "sample_set_id": [0, 0],
                "candidate_index": [0, 1],
                "metric_name": ["mcc", "mcc"],
                "params_json": [
                    '{"lambda":1.0,"alpha":0.5}',
                    '{"lambda":2.0,"alpha":0.5}',
                ],
                "n_inner_folds": [2, 2],
                "n_valid_inner_folds": [2, 2],
                "metric_value_mean": [0.41, 0.58],
                "metric_value_std": [0.02, 0.03],
            }
        ),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    svg_text = (figures_dir / "model_selection_curve.svg").read_text(encoding="utf-8")
    assert r"$\log_{10}(\lambda)$" in svg_text
    assert "alpha" not in svg_text
    assert warnings == []


@pytest.mark.parametrize("values,n_valid,expected_se", [
    ([0.15, 0.25], 2, 0.05),
    ([0.15, None, float("nan"), float("inf"), float("-inf"), 0.25], 2, 0.05),
    ([0.20], 1, None),
    ([None, float("nan"), float("inf")], 0, None),
])
def test_model_selection_summaries_share_sample_se(
    values: list[float | None], n_valid: int, expected_se: float | None,
) -> None:
    from phenoradar import cv

    trials = pl.DataFrame({
        "fold_id": ["1"] * len(values),
        "sample_set_id": [0] * len(values),
        "candidate_index": [0] * len(values),
        "metric_name": ["log_loss"] * len(values),
        "params_json": ['{"lambda":0.01}'] * len(values),
        "metric_value": values,
    })
    selection_se = cv._score_std_error_from_trial_rows(trials.to_dicts())
    summaries = [
        cv._summarize_model_selection_trials(trials),
        figures_mod._summarize_model_selection_trials_for_figure(trials),
    ]
    for summary in summaries:
        row = summary.row(0, named=True)
        assert row["n_inner_folds"] == len(values)
        assert row["n_valid_inner_folds"] == n_valid
        if expected_se is None:
            assert selection_se is None
            assert row["metric_value_se"] is None
            assert row["metric_value_std"] is None
        else:
            assert selection_se == pytest.approx(expected_se)
            assert row["metric_value_mean"] == pytest.approx(0.20)
            assert row["metric_value_std"] == pytest.approx(0.07071067811865475)
            assert row["metric_value_se"] == pytest.approx(expected_se)
        # Summary-only figure generation uses the same finite-fold count and SE.
        fallback = figures_mod._model_selection_summary_with_se(
            summary.drop("metric_value_se")
        )["metric_value_se"].item()
        if expected_se is None:
            assert fallback is None
        else:
            assert fallback == pytest.approx(expected_se)


@pytest.mark.parametrize("selection_rule", ["best", "one_se"])
@pytest.mark.parametrize("final_rule", ["best", "one_se"])
def test_write_run_figures_writes_model_selection_figure_for_recorded_rule(
    tmp_path: Path, selection_rule: str, final_rule: str,
) -> None:
    summary = pl.DataFrame(
        {
            "fold_id": ["0", "0", "0", "1", "1", "1"],
            "sample_set_id": [0, 0, 0, 0, 0, 0],
            "candidate_index": [0, 1, 2, 0, 1, 2],
            "metric_name": ["log_loss"] * 6,
            "params_json": [
                '{"lambda":1.0}',
                '{"lambda":0.1}',
                '{"lambda":0.01}',
                '{"lambda":1.0}',
                '{"lambda":0.1}',
                '{"lambda":0.01}',
            ],
            "n_inner_folds": [2] * 6,
            "n_valid_inner_folds": [2] * 6,
            "metric_value_mean": [0.40, 0.23, 0.20, 0.35, 0.24, 0.21],
            "metric_value_std": [0.01, 0.01, 0.07, 0.01, 0.01, 0.08],
            "metric_value_se": [0.007, 0.007, 0.049, 0.007, 0.007, 0.057],
        }
    )
    selected = pl.DataFrame(
        {
            "selection_scope": ["outer_fold", "outer_fold", "final_refit"],
            "fold_id": ["0", "1", "NA"],
            "sample_set_id": [0, 0, 0],
            "selection_source_sample_set_id": [0, 0, 0],
            "rank": [1, 1, 1],
            "candidate_index": [1, 1, 1],
            "metric_name": ["log_loss", "log_loss", "log_loss"],
            "metric_value": [0.23, 0.24, 0.22],
            "metric_value_se": [0.007, 0.007, 0.006],
            "selection_rule": [selection_rule, selection_rule, final_rule],
            "n_available_candidates": [3, 3, 3],
            "n_scored_candidates": [3, 3, 3],
            "selected_candidate_count_requested": [1, 1, 1],
            "selected_candidate_count_effective": [1, 1, 1],
            "params_json": ['{"lambda":0.1}', '{"lambda":0.1}', '{"lambda":0.1}'],
        }
    )

    # Ensure regenerating a run also removes both retired and opposite-rule figures.
    for stage, prefix in (("cv", ""), ("model", "final_refit_")):
        directory = tmp_path / "run" / stage / "figures"
        directory.mkdir(parents=True)
        for stem in ("model_selection_trials", "model_selection", "model_selection_one_se_curve"):
            (directory / f"{prefix}{stem}.svg").write_text("obsolete")
    final_summary = summary.filter(pl.col("fold_id") == "0").with_columns(
        pl.lit("NA").alias("fold_id")
    )
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        model_selection_trials_summary=summary,
        model_selection_selected=selected,
        final_refit_model_selection_trials_summary=final_summary,
    )

    for stage, rule in (("cv", selection_rule), ("model", final_rule)):
        directory = tmp_path / "run" / stage / "figures"
        figure = directory / "model_selection_curve.svg"
        svg = figure.read_text(encoding="utf-8")
        assert ("one-SE threshold" in svg) == (rule == "one_se")
        assert ("Within one-SE" in svg) == (rule == "one_se")
        assert ("Best mean" in svg) == (rule == "one_se")
        assert "Selected setting" in svg
        assert "Inner CV mean ± SE" in svg
        assert r"$\log_{10}(\lambda)$" in svg
        assert "Mean validation log loss" in svg
        assert "Scope final_refit" not in svg
        assert ("Fold 0" in svg) == (stage == "cv")
        assert sorted(directory.glob("*model_selection*.svg")) == [figure]
    assert warnings == []


def test_write_run_figures_limits_model_selection_sample_sets_per_fold(
    tmp_path: Path,
) -> None:
    summary_rows = []
    for sample_set_id in range(7):
        for candidate_index in (0, 1):
            summary_rows.append(
                {
                    "fold_id": "0",
                    "sample_set_id": sample_set_id,
                    "candidate_index": candidate_index,
                    "metric_name": "mcc",
                    "params_json": (f'{{"panel_param":{sample_set_id * 10 + candidate_index}}}'),
                    "n_inner_folds": 2,
                    "n_valid_inner_folds": 2,
                    "metric_value_mean": 0.3 + sample_set_id * 0.01 + candidate_index * 0.02,
                    "metric_value_std": 0.01,
                }
            )
    summary = pl.DataFrame(summary_rows)

    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        model_selection_trials_summary=summary,
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    svg_text = (figures_dir / "model_selection_curve.svg").read_text(encoding="utf-8")
    assert "Fold 0" in svg_text
    assert "sample_set=" not in svg_text
    assert warnings == []


def test_write_run_figures_ignores_empty_ensemble_inputs(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=pl.DataFrame(
            schema={
                "fold_id": pl.String,
                "model_index": pl.Int64,
                "species": pl.String,
                "prob": pl.Float64,
            }
        ),
        model_selection_trials=None,
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    assert not (figures_dir / "ensemble_uncertainty.svg").exists()
    assert warnings == []


def test_write_run_figures_collects_warning_when_roc_curves_cannot_be_drawn(tmp_path: Path) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1", "1"],
                "species": ["sp1", "sp2", "sp3", "sp4"],
                "label": [1, 1, 1, 1],
                "prob": [0.2, 0.8, 0.3, 0.7],
            }
        ),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
    )

    assert any("no folds with both labels" in warning for warning in warnings)


def test_write_run_figures_skips_external_curves_for_single_class_external_test(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=None,
        pred_external_test=pl.DataFrame(
            {
                "species": ["sp5", "sp6"],
                "true_label": [1, 1],
                "prob": [0.7, 0.9],
                "pred_label_fixed_threshold": [1, 1],
            }
        ),
    )

    external_figures_dir = tmp_path / "run" / "external_test" / "figures"
    assert (external_figures_dir / "confusion_matrix.svg").exists()
    assert (external_figures_dir / "species_probability_by_trait.svg").exists()
    assert not (external_figures_dir / "roc_curve_pooled.svg").exists()
    assert not (external_figures_dir / "pr_curve_pooled.svg").exists()
    assert any("external_test requires both labels" in warning for warning in warnings)


def test_write_run_figures_rejects_invalid_metrics_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="metrics_cv.tsv schema is invalid"):
        write_run_figures(
            run_dir=tmp_path / "run",
            metrics_cv=pl.DataFrame({"aggregate_scope": ["macro"]}),
            oof_predictions=_minimal_oof(),
            feature_importance=_minimal_feature_importance(),
            coefficients=_minimal_coefficients(),
            ensemble_model_probs=None,
            model_selection_trials=None,
        )


def test_write_run_figures_rejects_metrics_without_aggregate_rows(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="does not contain macro/micro aggregate rows"):
        write_run_figures(
            run_dir=tmp_path / "run",
            metrics_cv=pl.DataFrame(
                {
                    "aggregate_scope": ["NA"],
                    "fold_id": ["0"],
                    "metric": ["mcc"],
                    "metric_value": [0.5],
                }
            ),
            oof_predictions=_minimal_oof(),
            feature_importance=_minimal_feature_importance(),
            coefficients=_minimal_coefficients(),
            ensemble_model_probs=None,
            model_selection_trials=None,
        )


def test_write_predict_figures_rejects_empty_prediction_table(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_inference.tsv is empty"):
        write_predict_figures(
            run_dir=tmp_path / "predict_run",
            pred_predict=pl.DataFrame(
                schema={
                    "species": pl.String,
                    "prob": pl.Float64,
                    "pred_label_fixed_threshold": pl.Int64,
                }
            ),
            require_uncertainty=False,
        )


def test_write_report_figures_rejects_invalid_run_schema_for_metric_comparison(
    tmp_path: Path,
) -> None:
    with pytest.raises(FigureError, match="report_runs.tsv schema is invalid"):
        write_report_figures(
            report_dir=tmp_path / "report",
            report_runs=pl.DataFrame(
                {
                    "run_id": ["r1"],
                    "start_time": ["2026-01-01T00:00:00+00:00"],
                    "execution_stage": ["full_run"],
                }
            ),
            report_ranking=pl.DataFrame(
                {
                    "rank": [1],
                    "run_id": ["r1"],
                    "metric_name": ["mcc"],
                    "metric_value": [0.9],
                }
            ),
        )


def test_write_report_figures_rejects_missing_execution_stage_column(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="report_stage_breakdown"):
        write_report_figures(
            report_dir=tmp_path / "report",
            report_runs=pl.DataFrame(
                {
                    "run_id": ["r1"],
                    "metric_value": [0.9],
                    "primary_metric": ["mcc"],
                    "start_time": ["2026-01-01T00:00:00+00:00"],
                }
            ),
            report_ranking=pl.DataFrame(
                {
                    "rank": [1],
                    "run_id": ["r1"],
                    "metric_name": ["mcc"],
                    "metric_value": [0.9],
                }
            ),
        )


def test_write_run_figures_ignores_ensemble_model_probs_for_figure_generation(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1", "1"],
                "model_index": [0, 1, 0, 1],
                "species": ["sp1", "sp1", "sp2", "sp2"],
                "prob": [0.3, 0.3, 0.6, 0.6],
            }
        ),
        model_selection_trials=None,
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    assert not (figures_dir / "ensemble_uncertainty.svg").exists()
    assert warnings == []


def test_write_run_figures_ignores_model_selection_trials_with_all_null_metrics(
    tmp_path: Path,
) -> None:
    warnings = write_run_figures(
        run_dir=tmp_path / "run",
        metrics_cv=_minimal_metrics_cv(),
        oof_predictions=_minimal_oof(),
        feature_importance=_minimal_feature_importance(),
        coefficients=_minimal_coefficients(),
        ensemble_model_probs=None,
        model_selection_trials=pl.DataFrame(
            {
                "fold_id": ["0"],
                "sample_set_id": [0],
                "candidate_index": [0],
                "inner_fold_id": ["0"],
                "metric_name": ["mcc"],
                "metric_value": [None],
            }
        ),
    )

    figures_dir = tmp_path / "run" / "cv" / "figures"
    assert not (figures_dir / "model_selection_curve.svg").exists()
    assert warnings == []


def test_species_probability_by_trait_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="schema is invalid"):
        figures_mod._species_probability_by_trait(
            predictions=pl.DataFrame({"species": ["sp1"], "prob": [0.2]}),
            trait_col="label",
            out_path=tmp_path / "species_probability_by_trait.svg",
            title="CV Species Probability by Trait",
            subtitle="test",
            source_table_name="prediction_cv.tsv",
            figure_name="species_probability_by_trait.svg",
        )


def test_binary_trait_color_map_uses_expected_colors() -> None:
    assert figures_mod._binary_trait_color_map(
        [0, 1],
        source_table_name="prediction_cv.tsv",
        figure_name="species_probability_by_trait.svg",
    ) == {0: "#293449", 1: "#00865F"}


def test_binary_trait_color_map_rejects_non_binary_values() -> None:
    with pytest.raises(FigureError, match="non-binary trait values"):
        figures_mod._binary_trait_color_map(
            [0, 1, 2],
            source_table_name="prediction_cv.tsv",
            figure_name="species_probability_by_trait.svg",
        )


def test_species_probability_by_trait_writes_svg(tmp_path: Path) -> None:
    out_path = tmp_path / "species_probability_by_trait.svg"
    figures_mod._species_probability_by_trait(
        predictions=pl.DataFrame(
            {
                "species": ["sp1", "sp2", "sp3", "sp4"],
                "label": [0, 0, 1, 1],
                "prob": [0.2, 0.4, 0.7, 0.9],
            }
        ),
        trait_col="label",
        out_path=out_path,
        title="CV Species Probability by Trait",
        subtitle="test",
        source_table_name="prediction_cv.tsv",
        figure_name="species_probability_by_trait.svg",
    )
    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "n=2" in svg_text
    assert "mean=" not in svg_text
    assert "stroke-dasharray" in svg_text


def test_species_probability_cv_and_inference_writes_svg(tmp_path: Path) -> None:
    out_path = tmp_path / "species_probability_cv_and_inference.svg"
    figures_mod._species_probability_cv_and_inference(
        oof_predictions=pl.DataFrame(
            {
                "species": ["sp1", "sp2", "sp3", "sp4"],
                "label": [0, 0, 1, 1],
                "prob": [0.2, 0.4, 0.7, 0.9],
            }
        ),
        pred_inference=pl.DataFrame(
            {
                "species": ["sp5", "sp6", "sp7"],
                "prob": [0.1, 0.55, 0.95],
            }
        ),
        trait_name="C4",
        out_path=out_path,
    )

    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "C4" in svg_text
    assert "Unclassified" in svg_text
    assert "n=3" in svg_text
    assert "stroke-dasharray" in svg_text
    assert "#cbd0d6" in svg_text and "#737d89" in svg_text


def test_group_probability_figure_writes_all_groups(tmp_path: Path) -> None:
    out_path = tmp_path / "probability_by_family.svg"
    rows = [
        {
            "species": f"sp{i:02d}",
            "prob": 1.0 - (i * 0.01),
            "group_id": f"Family {i:02d}",
            "pred_label_fixed_threshold": 1 if i <= 20 else 0,
            "pred_label_selective": None if i == 31 else int(i <= 20),
        }
        for i in range(1, 32)
    ]

    figures_mod.write_group_probability_figure(
        grouped_predictions=pl.DataFrame(rows),
        out_path=out_path,
        group_label="family",
        source_table_name="prediction_inference.tsv",
        figure_name="probability_by_family.svg",
    )

    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "Family 01" in svg_text
    assert "Family 31" in svg_text
    assert "abstained" in svg_text
    assert "#cbd0d6" in svg_text and "#737d89" in svg_text
    first_group_y, _ = _svg_text_y_and_viewbox_height(out_path, "Family 01 (n=1)")
    legend_y, _ = _svg_text_y_and_viewbox_height(out_path, "pred 0")
    assert 0 < legend_y < first_group_y < 45


def test_cv_fold_trait_probability_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="schema is invalid"):
        figures_mod._cv_fold_trait_probability(
            oof_predictions=pl.DataFrame({"label": [0, 1], "prob": [0.2, 0.8]}),
            out_path=tmp_path / "species_probability_by_fold_and_trait.svg",
        )


def test_cv_fold_trait_probability_rejects_empty_table(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_cv.tsv is empty"):
        figures_mod._cv_fold_trait_probability(
            oof_predictions=pl.DataFrame(
                schema={
                    "fold_id": pl.String,
                    "label": pl.Int64,
                    "prob": pl.Float64,
                }
            ),
            out_path=tmp_path / "species_probability_by_fold_and_trait.svg",
        )


def test_cv_fold_trait_probability_writes_svg(tmp_path: Path) -> None:
    out_path = tmp_path / "species_probability_by_fold_and_trait.svg"
    figures_mod._cv_fold_trait_probability(
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1", "1"],
                "label": [0, 1, 0, 1],
                "prob": [0.2, 0.8, 0.3, 0.7],
            }
        ),
        out_path=out_path,
        trait_name="C4",
    )
    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "CV Fold Trait Probability" not in svg_text
    assert "Fold-wise probability distribution" not in svg_text
    assert "fold=0" not in svg_text
    assert "fold=1" not in svg_text
    assert ">C4: 0<" in svg_text and ">C4: 1<" in svg_text
    assert "C4=0" not in svg_text
    assert "C4=1" not in svg_text
    assert ">Mean<" in svg_text
    assert "#f7f7f7" not in svg_text


def test_non_zero_feature_count_by_fold_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="schema is invalid"):
        figures_mod._non_zero_feature_count_by_fold(
            model_sparsity=pl.DataFrame({"fold_id": ["0"]}),
            out_path=tmp_path / "nonzero_feature_count_by_fold.svg",
        )


def test_non_zero_feature_count_by_fold_writes_svg(tmp_path: Path) -> None:
    out_path = tmp_path / "nonzero_feature_count_by_fold.svg"
    figures_mod._non_zero_feature_count_by_fold(
        model_sparsity=_minimal_model_sparsity(),
        out_path=out_path,
    )
    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "Number of non-zero features per model" in svg_text
    assert "CV fold" in svg_text


@pytest.mark.parametrize("zero", [False, True])
def test_single_model_nonzero_counts_use_bars_without_redundant_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zero: bool,
) -> None:
    data = pl.DataFrame({
        "scope": ["outer_fold"] * 3 + ["final_refit"],
        "fold_id": ["10", "2", "1", "NA"],
        "n_nonzero_features": [0 if zero else 30, 0 if zero else 20, 0 if zero else 10, 999],
    })
    path = tmp_path / "nonzero_feature_count_by_fold.svg"
    figures = []
    save = figures_mod._save_figure

    def capture(fig, out_path):
        figures.append(fig)
        save(fig, out_path)

    monkeypatch.setattr(figures_mod, "_save_figure", capture)
    figures_mod._non_zero_feature_count_by_fold(data, path,
                                               fold_groups={"1": "A", "2": "B", "10": "C"})
    ax = figures[0].axes[0]
    assert [bar.get_height() for bar in ax.containers[0]] == ([0, 0, 0] if zero else [10, 20, 30])
    assert all(to_hex(bar.get_facecolor()) == "#666666" for bar in ax.containers[0])
    assert ax.get_ylim()[0] == 0
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B", "C"]
    text = _svg_text_values(path)
    assert "Number of non-zero features" in text and "Held-out group" in text
    assert "Number of non-zero features per model" not in text
    assert not any(label.startswith("n=") for label in text)


def test_mixed_model_counts_keep_model_distribution_labels(tmp_path: Path) -> None:
    data = _minimal_model_sparsity().head(3)
    path = tmp_path / "nonzero_feature_count_by_fold.svg"
    figures_mod._non_zero_feature_count_by_fold(data, path)
    text = _svg_text_values(path)
    assert "Number of non-zero features per model" in text
    assert {"n=1", "n=2"}.issubset(text)


def test_feature_importance_top_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="feature_importance.tsv schema is invalid"):
        figures_mod._feature_importance_top(
            feature_importance=pl.DataFrame({"feature": ["OG1"]}),
            out_path=tmp_path / "feature_importance_top.svg",
        )


def test_feature_importance_top_rejects_empty_table(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="feature_importance.tsv is empty"):
        figures_mod._feature_importance_top(
            feature_importance=pl.DataFrame(
                schema={
                    "feature": pl.String,
                    "importance_mean": pl.Float64,
                }
            ),
            out_path=tmp_path / "feature_importance_top.svg",
        )


def test_feature_importance_top_handles_zero_importances(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_importance_top.svg"
    figures_mod._feature_importance_top(
        feature_importance=pl.DataFrame(
            {
                "feature": ["OG1", "OG2"],
                "importance_mean": [0.0, 0.0],
            }
        ),
        out_path=out_path,
    )
    assert out_path.exists()
    svg_text = out_path.read_text()
    assert "Feature Importance Top" not in svg_text
    assert "importance_mean" not in svg_text
    assert "Orthogroup" in svg_text
    assert "Mean feature importance per fold" in svg_text
    assert "#009e73" not in svg_text
    assert "#666666" in svg_text


def test_feature_importance_top_uses_requested_feature_limit(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_importance_top.svg"
    figures_mod._feature_importance_top(
        feature_importance=pl.DataFrame(
            {
                "feature": ["OG1", "OG2", "OG3"],
                "importance_mean": [0.2, 0.9, 0.1],
            }
        ),
        out_path=out_path,
        top_features=1,
    )

    svg_text = out_path.read_text()
    assert "OG2" in svg_text
    assert "OG1" not in svg_text
    assert "OG3" not in svg_text


def test_feature_importance_top_fold_points_use_neutral_styling(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_importance_top.svg"
    figures_mod._feature_importance_top(
        feature_importance=pl.DataFrame(
            {
                "feature": ["OG1", "OG2"],
                "importance_mean": [0.4, 0.3],
            }
        ),
        feature_importance_by_fold=pl.DataFrame(
            {
                "fold_id": ["0", "1", "0", "1"],
                "feature": ["OG1", "OG1", "OG2", "OG2"],
                "importance_mean": [0.5, 0.3, 0.2, 0.4],
            }
        ),
        out_path=out_path,
    )

    svg_text = out_path.read_text()
    assert "Feature Importance Top" not in svg_text
    assert "fold-level importance_mean" not in svg_text
    assert "Orthogroup" in svg_text
    assert "Mean feature importance per fold" in svg_text
    assert "#009e73" not in svg_text
    assert "#d9f0e6" not in svg_text
    assert "#eeeeee" in svg_text
    assert "#666666" in svg_text


def test_feature_importance_top_writes_annotation_labels(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_importance_top.svg"
    figures_mod._feature_importance_top(
        feature_importance=_minimal_feature_importance(),
        out_path=out_path,
        orthogroup_annotations=_minimal_orthogroup_annotations(),
    )

    svg_text = out_path.read_text(encoding="utf-8")
    assert "Orthogroup" in svg_text
    assert "beta carbonic anhydrase" in svg_text
    assert "OG1" in svg_text
    assert "carbonic" in svg_text
    assert "photosynthetic" in svg_text
    assert "annotation" in svg_text


def test_feature_importance_by_fold_heatmap_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="feature_importance_by_fold.tsv schema is invalid"):
        figures_mod._feature_importance_by_fold_heatmap(
            feature_importance=_minimal_feature_importance(),
            feature_importance_by_fold=pl.DataFrame({"feature": ["OG1"]}),
            out_path=tmp_path / "feature_importance_by_fold_heatmap.svg",
        )


def test_feature_importance_by_fold_heatmap_writes_svg(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_importance_by_fold_heatmap.svg"
    figures_mod._feature_importance_by_fold_heatmap(
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        out_path=out_path,
    )

    assert out_path.exists()
    svg_text = out_path.read_text(encoding="utf-8")
    assert "CV fold" in svg_text
    assert "Orthogroup" in svg_text
    assert "Mean feature importance per fold" in svg_text
    assert "OG1" in svg_text
    assert "OG2" in svg_text


def test_feature_importance_by_fold_heatmap_writes_annotation_labels(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "feature_importance_by_fold_heatmap.svg"
    figures_mod._feature_importance_by_fold_heatmap(
        feature_importance=_minimal_feature_importance(),
        feature_importance_by_fold=_minimal_feature_importance_by_fold(),
        out_path=out_path,
        orthogroup_annotations=_minimal_orthogroup_annotations(),
    )

    svg_text = out_path.read_text(encoding="utf-8")
    assert "Orthogroup" in svg_text
    assert "beta carbonic anhydrase" in svg_text
    assert "OG1" in svg_text
    assert "carbonic" in svg_text
    assert "photosynthetic" in svg_text


def test_feature_importance_by_fold_heatmap_colormap_starts_at_white() -> None:
    cmap = figures_mod.sequential_heatmap_colormap("phenoradar_feature_importance_blues")

    assert to_hex(cmap(0.0)) == "#ffffff"
    assert to_hex(cmap(0.5)) != "#ffffff"


def test_feature_importance_by_fold_heatmap_uses_requested_feature_limit(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "feature_importance_by_fold_heatmap.svg"
    figures_mod._feature_importance_by_fold_heatmap(
        feature_importance=pl.DataFrame(
            {
                "feature": ["OG1", "OG2", "OG3"],
                "importance_mean": [0.2, 0.9, 0.1],
            }
        ),
        feature_importance_by_fold=pl.DataFrame(
            {
                "fold_id": ["0", "0", "0"],
                "feature": ["OG1", "OG2", "OG3"],
                "importance_mean": [0.2, 0.9, 0.1],
            }
        ),
        out_path=out_path,
        top_features=1,
    )

    svg_text = out_path.read_text(encoding="utf-8")
    assert "OG2" in svg_text
    assert "OG1" not in svg_text
    assert "OG3" not in svg_text


def test_coefficients_signed_top_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="coefficients.tsv schema is invalid"):
        figures_mod._coefficients_signed_top(
            coefficients=pl.DataFrame({"feature": ["OG1"]}),
            out_path=tmp_path / "feature_coefficients_signed_top.svg",
        )


def test_coefficients_signed_top_skips_when_no_coef_signed_rows(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients=pl.DataFrame(
            {
                "feature": ["OG1"],
                "coef_mean": [0.1],
                "method": ["permutation"],
            }
        ),
        out_path=out_path,
    )
    assert not out_path.exists()


def test_coefficients_signed_top_handles_zero_coefficients(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients=pl.DataFrame(
            {
                "feature": ["OG1", "OG2"],
                "coef_mean": [0.0, 0.0],
                "method": ["coef_signed", "coef_signed"],
            }
        ),
        out_path=out_path,
    )
    assert out_path.exists()
    svg_text = out_path.read_text()
    assert "Coefficients Signed Top" not in svg_text
    assert "Top 20 by |coef_mean|" not in svg_text
    assert "Orthogroup" in svg_text
    assert "#1f77b4" not in svg_text
    assert "#d62728" not in svg_text


def test_coefficients_signed_top_uses_requested_feature_limit(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients=pl.DataFrame(
            {
                "feature": ["OG1", "OG2", "OG3"],
                "coef_mean": [0.2, -0.9, 0.1],
                "method": ["coef_signed", "coef_signed", "coef_signed"],
            }
        ),
        out_path=out_path,
        top_features=1,
    )

    svg_text = out_path.read_text()
    assert "OG2" in svg_text
    assert "OG1" not in svg_text
    assert "OG3" not in svg_text


def test_coefficients_signed_top_fold_points_use_neutral_styling(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients=pl.DataFrame(
            {
                "feature": ["OG1", "OG2"],
                "coef_mean": [0.4, -0.3],
                "method": ["coef_signed", "coef_signed"],
            }
        ),
        coefficients_by_fold=pl.DataFrame(
            {
                "fold_id": ["0", "1", "0", "1"],
                "feature": ["OG1", "OG1", "OG2", "OG2"],
                "coef_mean": [0.5, 0.3, -0.2, -0.4],
                "method": ["coef_signed", "coef_signed", "coef_signed", "coef_signed"],
            }
        ),
        out_path=out_path,
    )

    svg_text = out_path.read_text()
    assert "Coefficients Signed Top" not in svg_text
    assert "Top 20 by |mean fold-level coef|" not in svg_text
    assert "Orthogroup" in svg_text
    assert "#1f77b4" not in svg_text
    assert "#d62728" not in svg_text
    assert "#eeeeee" in svg_text
    assert "#666666" in svg_text


def test_coefficients_signed_top_writes_annotation_labels(tmp_path: Path) -> None:
    out_path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients=_minimal_coefficients(),
        out_path=out_path,
        orthogroup_annotations=_minimal_orthogroup_annotations(),
    )

    svg_text = out_path.read_text(encoding="utf-8")
    assert "Orthogroup" in svg_text
    assert "beta carbonic anhydrase" in svg_text
    assert "OG1" in svg_text
    assert "carbonic" in svg_text
    assert "photosynthetic" in svg_text


def test_predict_probability_distribution_rejects_missing_prob_column(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_inference.tsv schema is invalid"):
        figures_mod._predict_probability_distribution(
            pred_predict=pl.DataFrame({"species": ["sp1"]}),
            out_path=tmp_path / "probability_distribution.svg",
        )


def test_predict_probability_distribution_uses_contiguous_histogram_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    original_subplots = figures_mod.plt.subplots

    def subplots_spy(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        captured["count_labels"] = ax.texts
        original_hist = ax.hist

        def hist_spy(x, *hist_args, **hist_kwargs):
            captured["bins"] = np.asarray(hist_kwargs["bins"], dtype=float)
            result = original_hist(x, *hist_args, **hist_kwargs)
            bars = list(result[2])
            captured["bar_lefts"] = np.array([bar.get_x() for bar in bars], dtype=float)
            captured["bar_widths"] = np.array([bar.get_width() for bar in bars], dtype=float)
            return result

        ax.hist = hist_spy
        return fig, ax

    monkeypatch.setattr(figures_mod.plt, "subplots", subplots_spy)
    out_path = tmp_path / "probability_distribution.svg"

    figures_mod._predict_probability_distribution(
        pred_predict=pl.DataFrame({"prob": [0.01] * 3000 + [0.11, 0.92]}),
        out_path=out_path,
    )

    np.testing.assert_allclose(captured["bins"], np.linspace(0.0, 1.0, 11))
    bar_lefts = np.asarray(captured["bar_lefts"], dtype=float)
    bar_widths = np.asarray(captured["bar_widths"], dtype=float)
    np.testing.assert_allclose(bar_widths, np.diff(np.linspace(0.0, 1.0, 11)))
    np.testing.assert_allclose(bar_lefts[1:], bar_lefts[:-1] + bar_widths[:-1])
    assert [label.get_text() for label in captured["count_labels"]] == [
        "3,000", "1", "0", "0", "0", "0", "0", "0", "0", "1",
    ]

    svg_text = out_path.read_text(encoding="utf-8")
    assert "Predicted probability" in svg_text
    assert "Number of species" in svg_text


def test_predict_uncertainty_rejects_empty_table_when_required(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_inference.tsv is empty"):
        figures_mod._predict_uncertainty(
            pred_predict=pl.DataFrame(schema={"species": pl.String, "uncertainty_std": pl.Float64}),
            out_path=tmp_path / "prediction_uncertainty.svg",
            required=True,
        )


def test_predict_uncertainty_handles_zero_values(tmp_path: Path) -> None:
    out_path = tmp_path / "prediction_uncertainty.svg"
    figures_mod._predict_uncertainty(
        pred_predict=pl.DataFrame(
            {
                "species": ["sp1", "sp2"],
                "uncertainty_std": [0.0, 0.0],
            }
        ),
        out_path=out_path,
        required=True,
    )
    assert out_path.exists()


def test_roc_pr_curves_rejects_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_cv.tsv schema is invalid"):
        figures_mod._roc_pr_curves_cv(
            oof_predictions=pl.DataFrame({"label": [0, 1], "prob": [0.2, 0.8]}),
            roc_out_path=tmp_path / "roc_curve_pooled.svg",
            pr_out_path=tmp_path / "pr_curve_pooled.svg",
        )


def test_roc_pr_curves_rejects_empty_table(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="prediction_cv.tsv is empty"):
        figures_mod._roc_pr_curves_cv(
            oof_predictions=pl.DataFrame(
                schema={
                    "fold_id": pl.String,
                    "label": pl.Int64,
                    "prob": pl.Float64,
                }
            ),
            roc_out_path=tmp_path / "roc_curve_pooled.svg",
            pr_out_path=tmp_path / "pr_curve_pooled.svg",
        )


def test_roc_pr_curves_preserves_pr_curve_threshold_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, np.ndarray | str] = {}
    original_subplots = figures_mod.plt.subplots

    def subplots_spy(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        original_plot = ax.plot

        def plot_spy(x, y, *plot_args, **plot_kwargs):
            if plot_kwargs.get("drawstyle") == "steps-post":
                captured["recall"] = np.asarray(x, dtype=float)
                captured["precision"] = np.asarray(y, dtype=float)
                captured["drawstyle"] = plot_kwargs.get("drawstyle")
            return original_plot(x, y, *plot_args, **plot_kwargs)

        ax.plot = plot_spy
        return fig, ax

    monkeypatch.setattr(figures_mod.plt, "subplots", subplots_spy)
    oof_predictions = pl.DataFrame(
        {
            "fold_id": ["0"] * 6,
            "label": [1, 1, 1, 0, 0, 0],
            "prob": [0.02, 0.81, 0.91, 0.61, 0.73, 0.54],
        }
    )

    figures_mod._roc_pr_curves_cv(
        oof_predictions=oof_predictions,
        roc_out_path=tmp_path / "roc_curve_pooled.svg",
        pr_out_path=tmp_path / "pr_curve_pooled.svg",
    )

    precision, recall, _ = figures_mod.precision_recall_curve(
        np.array([1, 1, 1, 0, 0, 0]),
        np.array([0.02, 0.81, 0.91, 0.61, 0.73, 0.54]),
    )
    recall_order = np.argsort(recall)
    assert not np.array_equal(precision[recall_order], precision)
    np.testing.assert_allclose(captured["recall"], recall)
    np.testing.assert_allclose(captured["precision"], precision)
    assert captured["drawstyle"] == "steps-post"


def test_roc_pr_curves_cv_use_square_publication_panels(tmp_path: Path) -> None:
    figures_mod._roc_pr_curves_cv(
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0"] * 6,
                "label": [0, 0, 0, 1, 1, 1],
                "prob": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
            }
        ),
        roc_out_path=tmp_path / "roc_curve_pooled.svg",
        pr_out_path=tmp_path / "pr_curve_pooled.svg",
    )

    for name in ("roc_curve_pooled.svg", "pr_curve_pooled.svg"):
        width, height = _svg_viewbox_size(tmp_path / name)
        assert width == pytest.approx(252.0, abs=10)
        assert width < height < width + 45
    assert "Average precision = 1.0000" in (tmp_path / "pr_curve_pooled.svg").read_text()


def test_predict_probability_distribution_handles_nan_only_probabilities(tmp_path: Path) -> None:
    out_path = tmp_path / "probability_distribution.svg"
    figures_mod._predict_probability_distribution(
        pred_predict=pl.DataFrame({"prob": [float("nan")]}),
        out_path=out_path,
    )

    assert out_path.exists()


def test_predict_uncertainty_optional_empty_table_returns_without_writing(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "prediction_uncertainty.svg"
    figures_mod._predict_uncertainty(
        pred_predict=pl.DataFrame(
            schema={
                "species": pl.String,
                "uncertainty_std": pl.Float64,
            }
        ),
        out_path=out_path,
        required=False,
    )

    assert not out_path.exists()


@pytest.mark.parametrize(("value", "expected"), [
    (1.0, "1.0000"), (0.99996032, "0.99996"), (-0.9999999, "-0.9999999"),
    (0.95341111, "0.9534"), (0.00000034, "3.4e-07"),
])
def test_performance_value_format_preserves_nonperfect_scores(value: float, expected: str) -> None:
    assert figures_mod._format_performance_value(value) == expected


def test_distribution_offsets_preserve_sorted_point_order() -> None:
    offsets = figures_mod._deterministic_offsets(100, 0.18)
    np.testing.assert_allclose(offsets, np.linspace(-0.18, 0.18, 100))
    np.testing.assert_array_equal(figures_mod._deterministic_offsets(1, 0.18), [0.0])


def test_mean_cv_curves_preserve_exact_fold_auc_and_ap() -> None:
    folds = [
        (np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.6, 0.9])),
        (np.array([0, 0, 0, 1, 1]), np.array([0.2, 0.4, 0.4, 0.4, 0.8])),
    ]
    roc_curves, pr_curves, aucs, aps = [], [], [], []
    for labels, probabilities in folds:
        fpr, tpr, _ = figures_mod.roc_curve(labels, probabilities)
        precision, recall, _ = figures_mod.precision_recall_curve(labels, probabilities)
        roc_curves.append((fpr, tpr))
        pr_curves.append((recall, precision))
        aucs.append(figures_mod.roc_auc_score(labels, probabilities))
        aps.append(figures_mod.average_precision_score(labels, probabilities))
    fpr, tpr = figures_mod._mean_roc_points(roc_curves)
    recall, precision = figures_mod._mean_pr_points(pr_curves)
    assert np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2) == pytest.approx(np.mean(aucs))
    assert np.sum(np.diff(recall) * precision[1:]) == pytest.approx(np.mean(aps))


def test_cv_metric_overview_retains_unequal_fold_scores_and_log_loss(tmp_path: Path) -> None:
    frame = pl.DataFrame({
        "fold_id": ["1", "1", "2", "2", "2", "2"],
        "label": [0, 1, 0, 0, 1, 1],
        "prob": [0.1, 0.9, 0.1, 0.9, 0.2, 0.8],
    })
    data = pl.DataFrame(figures_mod._cv_population_metric_rows(frame))
    log_loss = data.filter(pl.col("metric") == "log_loss")
    fold_losses = log_loss.filter(pl.col("aggregate_scope") == "NA").sort("fold_id")[
        "metric_value"
    ].to_numpy()
    assert log_loss.filter(pl.col("aggregate_scope") == "macro")["metric_value"][0] == (
        pytest.approx(np.mean(fold_losses))
    )
    assert log_loss.filter(pl.col("aggregate_scope") == "micro")["metric_value"][0] == (
        pytest.approx(np.average(fold_losses, weights=[2, 4]))
    )
    path = tmp_path / "performance_metrics.svg"
    figures_mod._cv_metrics_overview(data, path, fold_groups={"1": "Group A", "2": "Group B"})
    labels = _svg_text_values(path)
    assert {"Group A", "Group B", "Log loss", "Macro mean",
            "Pooled"}.issubset(labels)


@pytest.mark.parametrize("metric", ["balanced_accuracy", "roc_auc", "pr_auc"])
def test_performance_scores_use_full_unit_axis(metric: str) -> None:
    fig, ax = figures_mod.plt.subplots()
    try:
        figures_mod._performance_axis(ax, metric, [0.998, 0.999, 1.0])
        np.testing.assert_allclose(ax.get_xticks(), [0.0, 0.5, 1.0])
        assert ax.spines["bottom"].get_bounds() == (0.0, 1.0)
    finally:
        figures_mod.plt.close(fig)


def test_signed_coefficients_follow_mean_importance_ranking(tmp_path: Path) -> None:
    importance = pl.DataFrame({
        "feature": ["OG1", "OG2", "OG3"], "importance_mean": [0.2, 0.7, 0.1],
    })
    coefficients = pl.DataFrame({
        "feature": ["OG1", "OG2", "OG3"], "coef_mean": [0.3, -0.1, 9.0],
        "method": ["coef_signed"] * 3,
    })
    path = tmp_path / "feature_coefficients_signed_top.svg"
    figures_mod._coefficients_signed_top(
        coefficients, path, feature_importance=importance, top_features=2,
    )
    assert _svg_text_y_and_viewbox_height(path, "OG2")[0] < (
        _svg_text_y_and_viewbox_height(path, "OG1")[0]
    )
    assert "OG3" not in _svg_text_values(path)
    assert figures_mod.figure_annotation_features(
        feature_importance=importance, coefficients=coefficients, top_features=2,
    ) == ["OG1", "OG2"]
