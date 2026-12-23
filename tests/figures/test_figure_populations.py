from math import log
from pathlib import Path
from xml.etree import ElementTree as ET

import polars as pl
import pytest
from matplotlib.figure import Figure

from phenoradar import figures
from phenoradar.tree_prediction import _write_tree_prediction_svg

pytestmark = pytest.mark.usefixtures("svg_figures")


def predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "species": ["tp", "fp", "tn", "fn"],
            "true_label": [1, 0, 0, 1],
            "prob": [0.9, 0.8, 0.1, 0.2],
            "pred_label_fixed_threshold": [1, 1, 0, 0],
            "pred_label_selective": [1, None, 0, None],
            "decision_status": ["accepted", "abstained", "accepted", "abstained"],
        }
    )


def text(path: Path) -> set[str]:
    return {
        "".join(e.itertext()) for e in ET.parse(path).getroot().iter() if e.tag.endswith("text")
    }


def test_confusion_and_comparison_evaluate_the_same_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    external = predictions()
    original = external.clone()
    cv = external.rename({"true_label": "label"}).with_columns(pl.lit("0").alias("fold_id"))
    rendered: dict[Path, Figure] = {}
    save_svg = figures._save_figure

    def capture(fig: Figure, path: Path, **kwargs) -> None:
        rendered[path] = fig
        save_svg(fig, path, **kwargs)

    monkeypatch.setattr(figures, "_save_figure", capture)
    figures._prediction_confusion_matrix(
        external, tmp_path / "confusion.svg", label_col="true_label"
    )
    figures._cv_external_comparison_by_population(cv, external, tmp_path / "comparison.svg")
    assert external.equals(original)
    expected = {
        "": ([[50, 50], [50, 50]], [0.5, 0.0, 0.75, 5 / 6, 0.325, -(log(0.9) + log(0.2)) / 2]),
        "accepted_only": ([[100, 0], [0, 100]], [1.0, 1.0, 1.0, 1.0, 0.01, -log(0.9)]),
    }
    metric_titles = [
        "Balanced accuracy", "MCC", "ROC AUC", "Average precision", "Brier score", "Log loss",
    ]
    for subdir, (matrix, scores) in expected.items():
        confusion = tmp_path / subdir / "confusion.svg"
        comparison = tmp_path / subdir / "comparison.svg"
        assert rendered[confusion].axes[0].images[0].get_array().tolist() == matrix
        axes = rendered[comparison].axes
        n = 1 if subdir == "accepted_only" else 2
        assert [label.get_text() for label in axes[0].get_yticklabels()] == [
            "CV (macro)", "CV (pooled)", f"Test set\n0 (n = {n})\n1 (n = {n})",
        ]
        assert [ax.get_title().replace("\n", " ") for ax in axes] == metric_titles
        # The one CV fold and the external test contain identical predictions.
        for ax, score in zip(axes, scores, strict=True):
            points = {float(y): float(x) for collection in ax.collections
                      for x, y in collection.get_offsets()}
            assert set(points) == set(ax.get_yticks())
            assert list(points.values()) == pytest.approx([score] * 3)
        assert not any("abstained" in value for value in text(confusion) | text(comparison))


@pytest.mark.parametrize("all_abstained", [False, True])
def test_accepted_curves_explain_undefined_populations(tmp_path: Path, all_abstained: bool) -> None:
    frame = predictions().with_columns(
        pl.when((pl.col("true_label") == 1) & pl.lit(not all_abstained))
        .then(pl.lit("accepted"))
        .otherwise(pl.lit("abstained"))
        .alias("decision_status")
    )
    figures._external_roc_pr_curves(
        frame,
        roc_out_path=tmp_path / "roc.svg",
        pr_out_path=tmp_path / "pr.svg",
    )
    for name in ("roc", "pr"):
        assert (tmp_path / f"{name}.svg").exists()
        messages = " ".join(text(tmp_path / "accepted_only" / f"{name}.svg"))
        assert ("No accepted species" if all_abstained else "fewer than two labels") in messages
    figures._prediction_confusion_matrix(frame, tmp_path / "confusion.svg", label_col="true_label")
    if all_abstained:
        assert "Accuracy = 1.000" not in text(tmp_path / "accepted_only/confusion.svg")


def test_histogram_and_group_counts_exclude_abstained_species(tmp_path: Path) -> None:
    frame = predictions().with_columns(
        pl.lit("Family").alias("group_id")
    )
    figures._predict_probability_distribution(frame, tmp_path / "hist.svg")
    figures.write_group_probability_figure(
        grouped_predictions=frame,
        out_path=tmp_path / "group.svg",
        group_display_name="Family",
        source_table_name="prediction.tsv",
        figure_name="group.svg",
    )
    assert "Family (n=4)" in text(tmp_path / "group.svg")
    assert "Family (n=2)" in text(tmp_path / "accepted_only/group.svg")


@pytest.mark.parametrize("enabled", [False, True])
def test_pair_generation_depends_on_policy_not_rejection_count(
    tmp_path: Path, enabled: bool
) -> None:
    frame = predictions().with_columns(pl.lit("accepted").alias("decision_status"))
    if not enabled:
        frame = frame.drop("decision_status", "pred_label_selective")
    figures._predict_probability_distribution(frame, tmp_path / "hist.svg")
    accepted = tmp_path / "accepted_only/hist.svg"
    assert accepted.exists() == enabled
    if enabled:
        assert text(accepted) == text(tmp_path / "hist.svg")


def test_population_figures_keep_original_canvas_without_subtitles(tmp_path: Path) -> None:
    frame = predictions()
    figures._predict_probability_distribution(
        frame.drop("decision_status", "pred_label_selective"), tmp_path / "baseline.svg"
    )
    figures._predict_probability_distribution(frame, tmp_path / "hist.svg")
    baseline = ET.parse(tmp_path / "baseline.svg").getroot()
    for name in ("hist.svg", "accepted_only/hist.svg"):
        root = ET.parse(tmp_path / name).getroot()
        for attribute in ("viewBox", "width", "height"):
            assert root.attrib[attribute] == baseline.attrib[attribute]
        assert not any(e.get("id") == "phenoradar-population" for e in root.iter())
        assert not any(
            phrase in value
            for value in text(tmp_path / name)
            for phrase in ("All species", "Accepted only", "abstained=")
        )


def test_expression_confusion_uses_raw_decisions_and_external_axis(tmp_path: Path) -> None:
    frame = predictions()
    expression = pl.DataFrame(
        {"species": frame["species"], "feature": ["OG"] * 4, "tpm": [1.0, 2.0, 3.0, 4.0]}
    )
    figures._top_feature_expression_by_confusion(
        oof_predictions=frame,
        top_feature_expression=expression,
        feature_importance=pl.DataFrame({"feature": ["OG"], "importance_mean": [1.0]}),
        coefficients=pl.DataFrame(
            {"feature": ["OG"], "coef_mean": [1.0], "method": ["coef_signed"]}
        ),
        out_path=tmp_path / "expression.svg",
        label_col="true_label",
    )
    for subdir in ("", "accepted_only"):
        values = text(tmp_path / subdir / "expression.svg")
        assert "Classification outcome" in values
        assert not (tmp_path / subdir / "expression.caption.txt").exists()
        assert "OOF confusion group" not in values
        assert "FP" in values
        assert not any(value.startswith("n=") for value in values)


def test_tree_population_filters_tips_and_restores_raw_labels(tmp_path: Path) -> None:
    tree = tmp_path / "tree.nwk"
    tree.write_text("((tp,fp),(tn,fn));")
    frame = predictions().with_columns(pl.col("pred_label_selective").alias("pred_label"))
    warnings = _write_tree_prediction_svg(
        tree_path=tree,
        annotation=frame,
        out_path=tmp_path / "tree.svg",
        title="",
        tracks=["true_label", "prob", "pred_label"],
    )
    assert warnings == []
    assert {"tp", "fp", "tn", "fn"} <= text(tmp_path / "tree.svg")
    accepted = text(tmp_path / "accepted_only/tree.svg")
    assert {"tp", "tn"} <= accepted
    assert "fp" not in accepted and "fn" not in accepted
    assert "abstained" not in text(tmp_path / "tree.svg")


def test_regeneration_removes_legacy_flat_duplicate_only_after_success(tmp_path: Path) -> None:
    legacy = tmp_path / "hist_accepted_only.svg"
    legacy.write_text("legacy")
    figures._predict_probability_distribution(predictions(), tmp_path / "hist.svg")
    assert (tmp_path / "accepted_only/hist.svg").exists()
    assert not legacy.exists()
    assert (tmp_path / "hist.svg").exists()


def test_renamed_figures_remove_obsolete_names_in_matching_populations(tmp_path: Path) -> None:
    full = tmp_path / "cv/figures"
    accepted = full / "accepted_only"
    accepted.mkdir(parents=True)
    stale = [
        full / "cv_confusion_matrix.svg", full / "cv_confusion_matrix.pdf",
        accepted / "cv_confusion_matrix.svg", accepted / "cv_confusion_matrix.pdf",
        full / "cv_confusion_matrix_accepted_only.svg",
        full / "cv_confusion_matrix_accepted_only.pdf",
    ]
    unrelated = full / "unrelated.pdf"
    for path in [*stale, unrelated]:
        path.write_text("old")
    figures._prediction_confusion_matrix(
        predictions(), full / "confusion_matrix.svg", label_col="true_label",
    )
    assert (full / "confusion_matrix.svg").exists()
    assert (accepted / "confusion_matrix.svg").exists()
    assert all(not path.exists() for path in stale)
    assert unrelated.read_text() == "old"
