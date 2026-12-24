from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from matplotlib.figure import Figure

import phenoradar.study as study_module
from phenoradar.provenance import dataset_fingerprint
from phenoradar.study import (
    _build_training_group_sensitivity,
    _condition_metric_figure,
    _ranked_feature_sensitivity_figures,
    _ranked_sensitivity_metadata,
    generate_study_report,
)

pytestmark = pytest.mark.usefixtures("svg_figures")


_METRICS = (
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
    "mcc",
    "brier",
    "log_loss",
)


def _sequence_metadata(*, sequence: str = "a", tpm: str | None = None) -> dict:
    inputs = {"metadata": "b" * 64, "alignment:OG1": sequence * 64}
    if tpm:
        inputs["sequence_tpm"] = tpm * 64
    return {
        "feature_mode": "amino_acid",
        "aggregation": "tpm_weighted_frequency" if tpm else "aa_frequency",
        "input_sha256": inputs,
        "dataset_fingerprint": dataset_fingerprint(inputs, feature_mode="amino_acid"),
    }


def test_sequence_weighting_is_a_comparable_study_condition() -> None:
    assert study_module._datasets_are_comparable(
        [
            _sequence_metadata(),
            _sequence_metadata(tpm="c"),
        ]
    )


def test_joint_and_single_mode_comparison_verifies_shared_inputs() -> None:
    aa = _sequence_metadata(tpm="c")
    expr_inputs = {"metadata": "b" * 64, "tpm": "e" * 64}
    expr = {"feature_mode": "expression", "input_sha256": expr_inputs,
            "dataset_fingerprint": dataset_fingerprint(expr_inputs)}
    inputs = {**aa["input_sha256"], **expr_inputs}
    joint = {**aa, "feature_mode": "combined", "input_sha256": inputs,
             "dataset_fingerprint": dataset_fingerprint(inputs, feature_mode="combined")}
    assert study_module._datasets_are_comparable([expr, aa, joint])
    changed = {**inputs, "tpm": "f" * 64}
    joint = {**joint, "input_sha256": changed,
             "dataset_fingerprint": dataset_fingerprint(changed, feature_mode="combined")}
    assert not study_module._datasets_are_comparable([expr, aa, joint])


@pytest.mark.parametrize("case", ["alignment", "tpm", "metadata", "unverified", "expression"])
def test_sequence_comparison_rejects_changed_or_unverified_inputs(case: str) -> None:
    first = _sequence_metadata(tpm="c")
    second = _sequence_metadata(
        tpm="d" if case == "tpm" else "c", sequence="d" if case == "alignment" else "a"
    )
    if case == "metadata":
        second["input_sha256"]["metadata"] = "d" * 64
        second["dataset_fingerprint"] = dataset_fingerprint(
            second["input_sha256"], feature_mode="amino_acid"
        )
    elif case == "unverified":
        second["dataset_fingerprint"] = "d" * 64
    elif case == "expression":
        second["feature_mode"] = "expression"
        second["dataset_fingerprint"] = "d" * 64
    assert not study_module._datasets_are_comparable([first, second])


def _write_condition(
    run_dir: Path,
    *,
    points: dict[str, float | None],
) -> None:
    cv_tables = run_dir / "cv" / "tables"
    split_tables = run_dir / "split" / "tables"
    cv_tables.mkdir(parents=True)
    split_tables.mkdir(parents=True)
    (run_dir / "resolved_config.yml").write_text("runtime:\n  n_jobs: 1\n", encoding="utf-8")
    pl.DataFrame(
        {
            "aggregate_scope": [scope for scope in ("fold", "pooled", "macro") for _ in _METRICS],
            "fold_id": [1] * len(_METRICS) + [None] * (2 * len(_METRICS)),
            "metric": list(_METRICS) * 3,
            "metric_value": [points[metric] for metric in _METRICS] * 3,
            "n_valid_folds": [None] * len(_METRICS)
            + [int(points[metric] is not None) for metric in _METRICS] * 2,
        }
    ).write_csv(cv_tables / "metrics_cv.tsv", separator="\t", null_value="NA")
    pl.DataFrame(
        {
            "species": ["sp1"],
            "pool": ["validation"],
            "fold_id": ["0"],
            "group_id": ["g1"],
            "contrast_group_id": ["g1"],
            "label": [1],
        }
    ).write_csv(split_tables / "split_manifest.tsv", separator="\t")
    pl.DataFrame(
        {"fold_id": ["0"], "sample_id": ["sp1"], "true_label": [1], "prob": [0.8],
         "pred_label_fixed_threshold": [1]}
    ).write_csv(cv_tables / "prediction_cv.tsv", separator="\t")
    (run_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "status": "cv_completed",
                "dataset_fingerprint": "a" * 64,
                "split_fingerprint": "b" * 64,
            }
        ),
        encoding="utf-8",
    )


def test_generate_study_report_preserves_order_and_uses_pooled_metric_differences(
    tmp_path: Path,
) -> None:
    run_a = tmp_path / "conditions" / "a"
    run_b = tmp_path / "conditions" / "b"
    points_a = {
        "roc_auc": 0.9,
        "average_precision": 0.8,
        "balanced_accuracy": 0.75,
        "mcc": 0.7,
        "brier": 0.1,
        "log_loss": 0.2,
    }
    points_b = {
        "roc_auc": 0.7,
        "average_precision": 0.6,
        "balanced_accuracy": 0.55,
        "mcc": 0.4,
        "brier": 0.3,
        "log_loss": 0.5,
    }
    _write_condition(run_a, points=points_a)
    _write_condition(run_b, points=points_b)
    manifest_rows = [
        {
            "condition_index": 1,
            "condition_id": "cond_a",
            "condition_label": "first",
            "status": "completed",
            "run_dir": str(run_a),
        },
        {
            "condition_index": 2,
            "condition_id": "cond_b",
            "condition_label": "second",
            "status": "completed",
            "run_dir": str(run_b),
        },
    ]

    artifacts = generate_study_report(tmp_path, manifest_rows)

    assert (
        artifacts.condition_metrics.select("condition_index")
        .unique(maintain_order=True)
        .get_column("condition_index")
        .to_list()
        == [1, 2]
    )
    comparisons = artifacts.pairwise_comparisons
    assert comparisons.get_column("condition_a_id").unique().to_list() == ["cond_a"]
    assert comparisons.get_column("condition_b_id").unique().to_list() == ["cond_b"]
    assert comparisons.filter(pl.col("improvement_a_over_b") <= 0).height == 0
    assert artifacts.figure_paths == (tmp_path / "figures" / "condition_metrics.svg",)
    assert all(path.exists() for path in artifacts.figure_paths)
    assert not (tmp_path / "figures" / "pairwise_improvement.svg").exists()
    condition_svg = (tmp_path / "figures" / "condition_metrics.svg").read_text(
        encoding="utf-8"
    )
    assert "first" in condition_svg
    assert "second" in condition_svg
    assert "Condition" in condition_svg
    assert "ROC AUC" in condition_svg
    assert "Multi-condition OOF performance" not in condition_svg


@pytest.mark.parametrize(
    ("condition_labels", "expected_axis_label", "expected_labels"),
    [
        (("first", "second"), "Condition settings", ("first", "second")),
        (
            (
                "preprocess.expression.ranked_feature_filter.max_features=null",
                "preprocess.expression.ranked_feature_filter.max_features=1000",
            ),
            "max_features",
            ("null", "1000"),
        ),
        (
            (
                "preprocess.expression.sparse_feature_filter.min_nonzero_fraction=0.9",
                "preprocess.expression.sparse_feature_filter.min_nonzero_fraction=1.0",
            ),
            "min_nonzero_fraction",
            ("0.9", "1"),
        ),
        (
            ("abstention.threshold=1.0", "abstention.threshold=0.8"),
            "abstention.threshold",
            ("1", "0.8"),
        ),
        (
            (
                'preprocess.expression.expression_transform.method="log1p"',
                'preprocess.expression.expression_transform.method="none"',
            ),
            "expression_transform.method",
            ("log1p", "none"),
        ),
        (
            (
                "preprocess.expression.sparse_feature_filter.enabled=true",
                "preprocess.expression.sparse_feature_filter.enabled=false",
            ),
            "sparse_feature_filter.enabled",
            ("true", "false"),
        ),
        (
            (
                'preprocess.expression.ranked_feature_filter.method="within_contrast_group"; '
                "preprocess.expression.ranked_feature_filter.max_features=100",
                'preprocess.expression.ranked_feature_filter.method="within_contrast_group"; '
                "preprocess.expression.ranked_feature_filter.max_features=50",
            ),
            "max_features",
            ("100", "50"),
        ),
        (
            (
                'preprocess.expression.ranked_feature_filter.method="none"; '
                "preprocess.expression.ranked_feature_filter.max_features=null",
                'preprocess.expression.ranked_feature_filter.method="within_contrast_group"; '
                "preprocess.expression.ranked_feature_filter.max_features=100",
            ),
            "ranked_feature_filter.method",
            ("none", "within_contrast_group"),
        ),
        (
            (
                "sampling.training_group_count=5; sampling.subsample_repeat_index=2",
                "sampling.training_group_count=null; sampling.subsample_repeat_index=1",
            ),
            "training_group_count",
            ("5 (repeat 2)", "null (repeat 1)"),
        ),
        (
            (
                "sampling.training_group_count=5; sampling.subsample_repeat_index=1",
                "sampling.training_group_count=5; sampling.subsample_repeat_index=2",
            ),
            "subsample_repeat_index",
            ("1", "2"),
        ),
        (
            (
                'preprocess.expression.ranked_feature_filter.method="within_contrast_group"; '
                'preprocess.expression.expression_transform.method="log1p"',
                'preprocess.expression.ranked_feature_filter.method="unpaired"; '
                'preprocess.expression.expression_transform.method="none"',
            ),
            "Condition settings",
            (
                "Expression / ranked feature filter / method: within_contrast_group "
                "Expression / expression transform / method: log1p",
                "Expression / ranked feature filter / method: unpaired "
                "Expression / expression transform / method: none",
            ),
        ),
    ],
)
def test_condition_metric_figure_uses_conditions_on_y_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    condition_labels: tuple[str, str],
    expected_axis_label: str,
    expected_labels: tuple[str, str],
) -> None:
    rows = [
        {
            "condition_index": condition_index,
            "condition_id": condition_id,
            "condition_label": condition_label,
            "metric": metric,
            "point_estimate": point_estimate,
        }
        for condition_index, condition_id, condition_label, point_estimate in (
            (1, "cond_a", condition_labels[0], 0.8),
            (2, "cond_b", condition_labels[1], 0.6),
        )
        for metric in _METRICS
    ]
    captured: dict[str, Figure] = {}

    def capture_figure(figure: Figure, base_path: Path) -> tuple[Path, ...]:
        captured["figure"] = figure
        return (base_path.with_suffix(".svg"),)

    monkeypatch.setattr(study_module, "_save_figure_formats", capture_figure)

    _condition_metric_figure(pl.DataFrame(rows), output_dir=tmp_path)

    figure = captured["figure"]
    axis = figure.axes[0]
    assert axis.get_xlabel() == "ROC AUC"
    assert axis.get_ylabel() == expected_axis_label
    assert [" ".join(label.get_text().split()) for label in axis.get_yticklabels()] == list(
        expected_labels
    )
    assert axis.yaxis_inverted()
    assert axis.collections[0].get_offsets()[:, 0].tolist() == [0.8]
    assert axis.collections[0].get_offsets()[:, 1].tolist() == [axis.get_yticks()[0]]
    assert not figure.axes[1].get_yticklabels()
    assert not figure.axes[2].get_yticklabels()
    assert [label.get_text() for label in figure.axes[3].get_yticklabels()] == [
        label.get_text() for label in axis.get_yticklabels()
    ]
    figure.canvas.draw()
    label_bounds = [label.get_window_extent() for label in axis.get_yticklabels()]
    assert label_bounds[0].y0 > label_bounds[1].y1
    assert all(bounds.x0 >= 0 for bounds in label_bounds)
    assert all(panel.get_window_extent().width > 150 for panel in figure.axes)
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "OOF point estimate",
    ]
    study_module.plt.close(figure)


def test_ranked_feature_sensitivity_figures_use_matched_feature_counts(
    tmp_path: Path,
) -> None:
    condition_specs = [
        (1, "pair_50", "within_contrast_group", 50, 0.70),
        (2, "pair_100", "within_contrast_group", 100, 0.72),
        (3, "unpaired_50", "unpaired", 50, 0.80),
        (4, "unpaired_100", "unpaired", 100, 0.84),
    ]
    metric_rows = [
        {
            "condition_index": index,
            "condition_id": condition_id,
            "condition_label": f"method={method}; max_features={max_features}",
            "metric": metric,
            "point_estimate": point,
        }
        for index, condition_id, method, max_features, point in condition_specs
        for metric in _METRICS
    ]
    pairwise_rows = [
        {
            "condition_a_id": f"pair_{max_features}",
            "condition_b_id": f"unpaired_{max_features}",
            "metric": metric,
            "improvement_a_over_b": -0.1,
        }
        for max_features in (50, 100)
        for metric in _METRICS
    ]
    manifest_rows = [
        {
            "condition_id": condition_id,
            "varying_parameters_json": json.dumps(
                {
                    "preprocess.expression.ranked_feature_filter.method": method,
                    "preprocess.expression.ranked_feature_filter.max_features": max_features,
                }
            ),
        }
        for _index, condition_id, method, max_features, _point in condition_specs
    ]
    output_dir = tmp_path / "figures"
    output_dir.mkdir()

    paths = _ranked_feature_sensitivity_figures(
        pl.DataFrame(metric_rows),
        pl.DataFrame(pairwise_rows),
        manifest_rows,
        output_dir=output_dir,
    )

    assert {path.name for path in paths} == {
        "ranked_feature_sensitivity.svg", "ranked_feature_method_difference.svg",
    }
    assert all(path.exists() for path in paths)
    sensitivity_svg = (output_dir / "ranked_feature_sensitivity.svg").read_text(
        encoding="utf-8"
    )
    difference_svg = (
        output_dir / "ranked_feature_method_difference.svg"
    ).read_text(encoding="utf-8")
    assert "within_contrast_group" in sensitivity_svg
    assert "unpaired" in sensitivity_svg
    assert "unpaired improvement over within_contrast_group" in difference_svg


def test_ranked_sensitivity_metadata_rejects_additional_direction_axis() -> None:
    manifest_rows = [
        {
            "condition_id": f"condition_{index}",
            "varying_parameters_json": json.dumps(
                {
                    "preprocess.expression.ranked_feature_filter.method": method,
                    "preprocess.expression.ranked_feature_filter.max_features": max_features,
                    "preprocess.expression.ranked_feature_filter.higher_in_trait": direction,
                }
            ),
        }
        for index, (method, max_features, direction) in enumerate(
            [
                ("within_contrast_group", 50, None),
                ("within_contrast_group", 50, 1),
                ("unpaired", 50, None),
                ("unpaired", 50, 1),
            ],
            start=1,
        )
    ]

    assert _ranked_sensitivity_metadata(manifest_rows) == []


def test_generate_study_report_aggregates_training_subsample_repeats(
    tmp_path: Path,
) -> None:
    specs = [
        (1, "limited_1", 2, 1, 0.60),
        (2, "limited_2", 2, 2, 0.80),
        (3, "full", None, 1, 0.90),
    ]
    manifest_rows: list[dict[str, object]] = []
    for index, condition_id, training_group_count, repeat, point in specs:
        run_dir = tmp_path / "conditions" / condition_id
        points = {
            metric: None if repeat == 2 and metric == "mcc" else point for metric in _METRICS
        }
        _write_condition(run_dir, points=points)
        model_tables = run_dir / "model" / "tables"
        model_tables.mkdir(parents=True)
        effective_count = 4 if training_group_count is None else training_group_count
        counts = [
            {
                "scope": f"outer_fold_{fold}" if repeat == 2 else "outer_fold",
                "fold_id": f"outer_fold_{fold}" if repeat == 2 else fold,
                "subsample_repeat_index": repeat,
                "training_group_count_requested": training_group_count,
                "n_training_groups_selected": effective_count,
                "n_sampled_species": index + n_positive if group else 0,
                "n_sampled_label0": index if group else 0,
                "n_sampled_label1": n_positive if group else 0,
            }
            for fold, n_positive in (("01", 1), ("2", 2))
            for group in range(effective_count + 1)
        ]
        counts.append({**counts[-1], "scope": "final_refit", "fold_id": "NA"})
        pl.DataFrame(counts).write_csv(
            model_tables / "training_group_subsets.tsv",
            separator="\t",
        )
        varying: dict[str, int | None] = {"sampling.subsample_repeat_index": repeat}
        if repeat == 1:
            varying["sampling.training_group_count"] = training_group_count
        manifest_rows.append(
            {
                "condition_index": index,
                "condition_id": condition_id,
                "condition_label": condition_id,
                "varying_parameters_json": json.dumps(varying),
                "status": "completed",
                "run_dir": str(run_dir),
            }
        )

    artifacts = generate_study_report(tmp_path, manifest_rows)

    assert artifacts.training_group_sensitivity is not None
    sensitivity = artifacts.training_group_sensitivity
    limited = sensitivity.filter(
        (pl.col("training_group_count") == 2) & (pl.col("metric") == "roc_auc")
    ).row(0, named=True)
    assert limited["n_subset_repeats"] == 2
    assert limited["point_estimate_mean"] == pytest.approx(0.7)
    assert limited["point_estimate_q1"] == pytest.approx(0.65)
    assert limited["point_estimate_q3"] == pytest.approx(0.75)
    full = sensitivity.filter(
        pl.col("full_training_set") & (pl.col("metric") == "roc_auc")
    ).row(0, named=True)
    assert full["training_group_count_label"] == "All available"
    assert full["effective_training_groups_mean"] == 4.0
    assert "point_estimates_json" not in sensitivity.columns
    assert (tmp_path / "tables" / "training_group_sensitivity.tsv").exists()
    by_repeat = pl.read_csv(
        tmp_path / "tables/training_group_sensitivity_by_repeat.tsv",
        separator="\t", null_values="NA",
    )
    assert by_repeat.height == len(specs) * 2 * len(_METRICS)
    assert by_repeat.select("condition_id", "aggregation", "metric").is_duplicated().sum() == 0
    roc = by_repeat.filter(
        (pl.col("aggregation") == "macro") & (pl.col("metric") == "roc_auc")
    )
    assert roc.select("condition_id", "subsample_repeat_index", "point_estimate").rows() == [
        ("limited_1", 1, 0.60), ("limited_2", 2, 0.80), ("full", 1, 0.90),
    ]
    assert by_repeat.filter(pl.col("point_estimate").is_null()).select(
        "condition_id", "metric", "n_valid_folds"
    ).rows() == [("limited_2", "mcc", 0)] * 2
    composition = pl.read_csv(
        tmp_path / "tables/training_set_composition_by_fold.tsv", separator="\t", null_values="NA",
        schema_overrides={"fold_id": pl.String},
    )
    assert composition.select(
        "condition_id", "subsample_repeat_index", "fold_id", "n_training_groups_selected",
        "n_training_samples", "n_training_label0", "n_training_label1",
    ).rows() == [
        ("limited_1", 1, "01", 2, 4, 2, 2),
        ("limited_1", 1, "2", 2, 6, 2, 4),
        ("limited_2", 2, "01", 2, 6, 4, 2),
        ("limited_2", 2, "2", 2, 8, 4, 4),
        ("full", 1, "01", 4, 16, 12, 4),
        ("full", 1, "2", 4, 20, 12, 8),
    ]
    assert limited["training_runs_median"] == 6
    for variation in ("points", "iqr"):
        sensitivity_svg = (
            tmp_path / "figures" / f"training_group_sensitivity_pooled_{variation}.svg"
        ).read_text(encoding="utf-8")
        assert "Number of training groups" in sensitivity_svg
    assert "ROC AUC" in sensitivity_svg
    assert "Training-group count sensitivity" not in sensitivity_svg
    assert "Maximum training groups" not in sensitivity_svg

    repeat_only = _build_training_group_sensitivity(
        by_repeat.select(
            "condition_index", "condition_id", "aggregation", "metric",
            "point_estimate", "n_valid_folds", pl.lit("").alias("condition_label"),
        ),
        manifest_rows[:2],
    )
    assert repeat_only is not None
    assert repeat_only[0].filter(pl.col("metric") == "roc_auc").row(0, named=True)[
        "n_subset_repeats"
    ] == 2
