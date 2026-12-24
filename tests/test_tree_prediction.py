from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET

import polars as pl
import pytest

from phenoradar.colors import use_figure_colors
from phenoradar.config.schema import FigureColorsConfig
from phenoradar.figure_runtime import use_trait_state_labels, use_tree_axis
from phenoradar.timing import TimingRecorder
from phenoradar.tree_prediction import (
    TreePredictionError,
    _ensure_svg_white_background,
    _load_expression_for_heatmap,
    _oof_confusion_group,
    _write_tree_feature_heatmap_svg,
    build_contrast_pair_tree_annotation,
    build_cv_tree_prediction_annotation,
    build_external_tree_prediction_annotation,
    build_predict_tree_prediction_annotation,
    build_tree_feature_heatmap_annotation,
    write_run_tree_prediction_artifacts,
)

pytestmark = pytest.mark.usefixtures("svg_figures")


def _svg_text_absolute_y(svg_text: str, text: str) -> float:
    root = ET.fromstring(svg_text)
    parent_by_child = {child: parent for parent in root.iter() for child in parent}
    element = next(
        element
        for element in root.iter()
        if element.tag.endswith("text") and "".join(element.itertext()) == text
    )
    y = float(element.attrib.get("y", "0"))
    current = element
    while current in parent_by_child:
        current = parent_by_child[current]
        for match in re.finditer(
            r"translate\([^ ,]+(?:[ ,]+([^ )]+))?\)",
            current.attrib.get("transform", ""),
        ):
            if match.group(1) is not None:
                y += float(match.group(1))
    return y


def _metadata() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "species": ["sp1", "sp2", "sp3"],
            "C4": [0, 1, 0],
            "contrast_pair_id": ["g1", "g1", None],
        }
    )


def test_tree_heatmap_rotates_groups_and_keeps_order_when_pruning(tmp_path: Path) -> None:
    tree = tmp_path / "ordered.nwk"
    tree.write_text("(((A:1,excluded:1):1,B:2):1,(C:1,D:1):2);\n")
    annotation = pl.DataFrame({
        "species": ["B", "A", "C", "D"],
        "group_id": ["2", "2", "10", "10"],
        "decision_status": ["accepted", "accepted", "abstained", "accepted"],
        "prob": [.2, .3, .4, .6],
        "true_label": [0, 0, 1, 1],
        "feature": ["OG1"] * 4,
        "feature_rank": [1] * 4,
        "orthogroup_annotation": [None] * 4,
        "log2_tpm_plus_1": [1., 2., 3., 4.],
    })
    out = tmp_path / "heatmap.svg"
    _write_tree_feature_heatmap_svg(
        tree_path=tree, annotation=annotation, value_col="log2_tpm_plus_1",
        out_path=out, title="", cmap_name="viridis",
    )
    for path, tips in [(out, ["B", "A", "D", "C"]),
                       (out.parent / "accepted_only" / out.name, ["B", "A", "D"])]:
        svg = path.read_text()
        assert "stroke-width:1.4" in svg and "stroke-dasharray:4,3" in svg
        y_positions = [_svg_text_absolute_y(svg, tip) for tip in tips]
        assert y_positions == sorted(y_positions)
        assert len(set(y_positions)) == len(tips)


def _thresholds() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "threshold_name": ["fixed_probability_threshold"],
            "threshold_value": [0.5],
        }
    )


def _feature_importance() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG2", "OG1", "OG3"],
            "importance_mean": [0.9, 0.5, 0.1],
            "importance_std": [0.0, 0.0, 0.0],
            "n_models": [1, 1, 1],
            "method": ["coef_abs_l1_norm", "coef_abs_l1_norm", "coef_abs_l1_norm"],
        }
    )


def _coefficients() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "coef_mean": [0.2, -0.4],
            "coef_std": [0.0, 0.0],
            "n_models": [1, 1],
            "method": ["coef_signed", "coef_signed"],
            "reason": ["NA", "NA"],
        }
    )


def _orthogroup_annotations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": ["OG1", "OG2"],
            "orthogroup_annotation_taxid": ["3193", "3193"],
            "orthogroup_annotation": [
                "beta carbonic anhydrase with a deliberately long wrapped annotation",
                "hypothetical protein",
            ],
        }
    )


def _write_tpm(path: Path) -> None:
    pl.DataFrame(
        {
            "species": ["sp1", "sp1", "sp2", "sp2", "sp3", "sp3"],
            "orthogroup": ["OG1", "OG2", "OG1", "OG2", "OG1", "OG2"],
            "tpm": [0.0, 3.0, 3.0, 15.0, 7.0, 0.0],
        }
    ).write_csv(path, separator="\t")


@pytest.mark.parametrize(
    ("true_label", "probability", "expected"),
    [
        (1, 0.8, "TP"),
        (1, 0.2, "FN"),
        (0, 0.2, "TN"),
        (0, 0.8, "FP"),
        (None, 0.8, None),
        (1, float("nan"), None),
    ],
)
def test_oof_confusion_group(
    true_label: object,
    probability: object,
    expected: str | None,
) -> None:
    assert _oof_confusion_group(true_label, probability) == expected


@pytest.mark.parametrize(
    ("raw_value", "reason"),
    [
        ("", "missing"),
        ("bad", "non-numeric"),
        ("NaN", "non-finite"),
        ("-0.1", "negative"),
    ],
)
def test_load_expression_for_heatmap_rejects_invalid_tpm(
    tmp_path: Path,
    raw_value: str,
    reason: str,
) -> None:
    tpm_path = tmp_path / "invalid_tpm.tsv"
    tpm_path.write_text(
        "\n".join(
            [
                "species\torthogroup\ttpm",
                f"sp1\tOG1\t{raw_value}",
                "sp2\tOG1\t1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        TreePredictionError,
        match=rf"first_invalid_line=2.*\({reason}\)",
    ):
        _load_expression_for_heatmap(
            tpm_path=tpm_path,
            species=["sp1"],
            features=["OG1"],
            sample_id_col="species",
            feature_col="orthogroup",
            value_col="tpm",
        )


def test_load_expression_for_heatmap_sums_valid_duplicate_rows(tmp_path: Path) -> None:
    tpm_path = tmp_path / "duplicate_tpm.tsv"
    tpm_path.write_text(
        "\n".join(
            [
                "species\torthogroup\ttpm",
                "sp1\tOG1\t1.0",
                "sp1\tOG1\t2.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    data = _load_expression_for_heatmap(
        tpm_path=tpm_path,
        species=["sp1"],
        features=["OG1"],
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
    )

    assert data.select("tpm").item() == 3.0


def test_load_expression_for_heatmap_rejects_non_finite_duplicate_sum(
    tmp_path: Path,
) -> None:
    tpm_path = tmp_path / "overflow_duplicate_tpm.tsv"
    tpm_path.write_text(
        "\n".join(
            [
                "species\torthogroup\ttpm",
                "sp1\tOG1\t1e308",
                "sp1\tOG1\t1e308",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        TreePredictionError,
        match=r"first_invalid_line=2.*\(non-finite-after-sum\)",
    ):
        _load_expression_for_heatmap(
            tpm_path=tpm_path,
            species=["sp1"],
            features=["OG1"],
            sample_id_col="species",
            feature_col="orthogroup",
            value_col="tpm",
        )


def test_load_expression_for_heatmap_wraps_ragged_expression_row(tmp_path: Path) -> None:
    tpm_path = tmp_path / "ragged_tpm.tsv"
    tpm_path.write_text(
        "species\torthogroup\ttpm\nsp1\tOG1\t1.0\textra\n",
        encoding="utf-8",
    )

    with pytest.raises(TreePredictionError, match="Failed to read expression TSV"):
        _load_expression_for_heatmap(
            tpm_path=tpm_path,
            species=["sp1"],
            features=["OG1"],
            sample_id_col="species",
            feature_col="orthogroup",
            value_col="tpm",
        )


def test_ensure_svg_white_background_inserts_single_root_rect(tmp_path: Path) -> None:
    svg_path = tmp_path / "tree.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><g id="content" /></svg>',
        encoding="utf-8",
    )

    _ensure_svg_white_background(svg_path)
    _ensure_svg_white_background(svg_path)

    root = ET.parse(svg_path).getroot()
    children = list(root)
    backgrounds = [child for child in children if child.get("id") == "phenoradar-svg-background"]
    assert len(backgrounds) == 1
    assert children[0] is backgrounds[0]
    assert backgrounds[0].tag == "{http://www.w3.org/2000/svg}rect"
    assert backgrounds[0].get("fill") == "#ffffff"
    assert backgrounds[0].get("width") == "100%"
    assert backgrounds[0].get("height") == "100%"


def test_build_contrast_pair_tree_annotation_filters_to_grouped_species() -> None:
    metadata = _metadata().with_columns(pl.col("C4").alias("true_label"))

    annotation = build_contrast_pair_tree_annotation(
        metadata=metadata,
        group_col="contrast_pair_id",
    )

    assert annotation.to_dicts() == [
        {
            "label": "sp1",
            "species": "sp1",
            "true_label": 0,
            "group_id": "g1",
        },
        {
            "label": "sp2",
            "species": "sp2",
            "true_label": 1,
            "group_id": "g1",
        },
    ]


def test_build_tree_feature_heatmap_annotation_outputs_log2_and_zscore(tmp_path: Path) -> None:
    tpm_path = tmp_path / "tpm.tsv"
    _write_tpm(tpm_path)
    metadata = _metadata().with_columns(pl.col("C4").alias("true_label"))

    annotation = build_tree_feature_heatmap_annotation(
        metadata=metadata,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        group_col="contrast_pair_id",
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        feature_limit=2,
    )

    assert annotation.select("feature").unique().sort("feature").to_series().to_list() == [
        "OG1",
        "OG2",
    ]
    assert annotation.height == 4
    first = annotation.filter((pl.col("species") == "sp1") & (pl.col("feature") == "OG2"))
    assert first.select("feature_rank").item() == 1
    assert first.select("prob").item() is None
    assert first.select("log2_tpm_plus1").item() == 2.0
    assert first.select("coef_mean").item() == -0.4
    zscore_sum = (
        annotation.filter(pl.col("feature") == "OG2").select("z_score_log2_tpm").sum().item()
    )
    assert zscore_sum == 0.0


def test_build_tree_feature_heatmap_annotation_reuses_complete_expression_cache(
    tmp_path: Path,
) -> None:
    tpm_path = tmp_path / "tpm.tsv"
    _write_tpm(tpm_path)
    metadata = _metadata().with_columns(pl.col("C4").alias("true_label"))
    expected = build_tree_feature_heatmap_annotation(
        metadata=metadata,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        group_col="contrast_pair_id",
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        feature_limit=2,
    )
    cached_expression = pl.DataFrame(
        {
            "species": ["sp1", "sp1", "sp2", "sp2"],
            "feature": ["OG1", "OG2", "OG1", "OG2"],
            "tpm": [0.0, 3.0, 3.0, 15.0],
        }
    )

    cached = build_tree_feature_heatmap_annotation(
        metadata=metadata,
        tpm_path=tmp_path / "not_read.tsv",
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        group_col="contrast_pair_id",
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        feature_limit=2,
        top_feature_expression=cached_expression,
    )

    assert cached.to_dicts() == expected.to_dicts()


def test_build_tree_feature_heatmap_annotation_falls_back_for_incomplete_cache(
    tmp_path: Path,
) -> None:
    tpm_path = tmp_path / "tpm.tsv"
    _write_tpm(tpm_path)
    metadata = _metadata().with_columns(pl.col("C4").alias("true_label"))

    annotation = build_tree_feature_heatmap_annotation(
        metadata=metadata,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        group_col="contrast_pair_id",
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        feature_limit=2,
        top_feature_expression=pl.DataFrame(
            {"species": ["sp1"], "feature": ["OG1"], "tpm": [0.0]}
        ),
    )

    assert annotation.height == 4
    assert annotation.filter(
        (pl.col("species") == "sp2") & (pl.col("feature") == "OG2")
    ).get_column("tpm").item() == 15.0


def test_build_tree_feature_heatmap_annotation_joins_orthogroup_annotations(
    tmp_path: Path,
) -> None:
    tpm_path = tmp_path / "tpm.tsv"
    _write_tpm(tpm_path)
    metadata = _metadata().with_columns(pl.col("C4").alias("true_label"))

    annotation = build_tree_feature_heatmap_annotation(
        metadata=metadata,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        group_col="contrast_pair_id",
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        feature_limit=2,
        orthogroup_annotations=_orthogroup_annotations(),
    )

    first = annotation.filter((pl.col("species") == "sp1") & (pl.col("feature") == "OG1"))
    assert first.select("orthogroup_annotation_taxid").item() == "3193"
    assert "carbonic anhydrase" in first.select("orthogroup_annotation").item()


def test_build_cv_tree_prediction_annotation_filters_to_groups() -> None:
    annotation = build_cv_tree_prediction_annotation(
        metadata=_metadata(),
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1"],
                "species": ["sp1", "sp2", "sp3"],
                "label": [0, 1, 0],
                "prob": [0.2, 0.8, 0.9],
            }
        ),
        thresholds=_thresholds(),
        group_col="contrast_pair_id",
    )

    assert annotation.select("species").to_series().to_list() == ["sp1", "sp2"]
    assert annotation.select("pred_label").to_series().to_list() == [0, 1]
    assert annotation.columns == [
        "label",
        "species",
        "true_label",
        "prob",
        "pred_label_fixed_threshold",
        "pred_label",
        "uncertainty_std",
        "group_id",
        "fold_id",
    ]


def test_build_cv_tree_prediction_annotation_uses_taxon_name_for_group_display() -> None:
    metadata = pl.DataFrame(
        {
            "species": ["sp1", "sp2"],
            "C4": [0, 1],
            "family": ["Poaceae", "Poaceae"],
        }
    )

    annotation = build_cv_tree_prediction_annotation(
        metadata=metadata,
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0"],
                "species": ["sp1", "sp2"],
                "label": [0, 1],
                "prob": [0.2, 0.8],
            }
        ),
        thresholds=_thresholds(),
        group_col="family",
    )

    assert annotation.select(["group_id"]).unique().to_dicts() == [
        {"group_id": "Poaceae"}
    ]


def test_build_external_tree_prediction_annotation_keeps_external_species() -> None:
    annotation = build_external_tree_prediction_annotation(
        metadata=_metadata(),
        pred_external_test=pl.DataFrame(
            {
                "species": ["sp3"],
                "true_label": [0],
                "prob": [0.9],
                "pred_label_fixed_threshold": [1],
            }
        ),
        group_col="contrast_pair_id",
    )

    assert annotation.to_dicts() == [
        {
            "label": "sp3",
            "species": "sp3",
            "true_label": 0,
            "prob": 0.9,
            "pred_label_fixed_threshold": 1,
            "pred_label": 1,
            "uncertainty_std": None,
            "group_id": None,
        }
    ]


def test_build_predict_tree_prediction_annotation_preserves_fixed_prediction_label() -> None:
    annotation = build_predict_tree_prediction_annotation(
        metadata=_metadata(),
        pred_predict=pl.DataFrame(
            {
                "species": ["sp1", "sp4"],
                "true_label": [0, None],
                "prob": [0.2, 0.6],
                "pred_label_fixed_threshold": [0, 1],
                "pred_label_selective": [0, None],
                "decision_status": ["accepted", "abstained"],
            }
        ),
        group_col="contrast_pair_id",
    )

    assert annotation.select("species").to_series().to_list() == ["sp1", "sp4"]
    assert annotation.select("pred_label_fixed_threshold").to_series().to_list() == [0, 1]
    assert annotation["pred_label_selective"].to_list() == [0, None]
    assert annotation["decision_status"].to_list() == ["accepted", "abstained"]


def test_write_run_tree_prediction_artifacts_writes_annotation_without_tree_extra(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.tsv"
    tpm_path = tmp_path / "tpm.tsv"
    tree_path = tmp_path / "tree.nwk"
    _metadata().write_csv(metadata_path, separator="\t")
    _write_tpm(tpm_path)
    tree_path.write_text("(sp1,sp2,sp3);\n", encoding="utf-8")
    figures_dir = tmp_path / "run" / "cv" / "figures"
    figures_dir.mkdir(parents=True)

    warnings = write_run_tree_prediction_artifacts(
        run_dir=tmp_path / "run",
        tree_path=tree_path,
        metadata_path=metadata_path,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        trait_state_col="C4",
        group_col="contrast_pair_id",
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1"],
                "species": ["sp1", "sp2", "sp3"],
                "label": [0, 1, 0],
                "prob": [0.2, 0.8, 0.9],
            }
        ),
        thresholds=_thresholds(),
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        pred_external_test=None,
    )

    cv_tables_dir = tmp_path / "run" / "cv" / "tables"
    assert (cv_tables_dir / "tree_prediction_cv_annotation.tsv").exists()
    assert (cv_tables_dir / "tree_contrast_pairs_annotation.tsv").exists()
    assert (cv_tables_dir / "tree_feature_heatmap_annotation.tsv").exists()
    cv_figures_dir = figures_dir
    assert not (cv_figures_dir / "tree_contrast_pairs.svg").exists()
    assert not (cv_figures_dir / "tree_group.svg").exists()
    assert not (cv_figures_dir / "tree_prediction_cv.svg").exists()
    assert not (cv_figures_dir / "tree_prediction_cv_accepted_only.svg").exists()
    assert not (cv_figures_dir / "accepted_only/tree_prediction_cv.svg").exists()
    log2_heatmap_svg = cv_figures_dir / "tree_feature_heatmap_log2_tpm.svg"
    if log2_heatmap_svg.exists():
        svg_text = log2_heatmap_svg.read_text(encoding="utf-8")
        assert "Tree Feature Heatmap (log2 TPM + 1)" not in svg_text
        assert "rotate(-90.0)" in svg_text
        assert 'rotate(-90.0)"><text x="0"' in svg_text
        assert "rotate(90.0)" not in svg_text
        assert "rotate(65.0)" not in svg_text
        assert ">C4<" in svg_text
        assert "sp1 C4=0" in svg_text
        assert "sp2 C4=1" in svg_text
        assert ">Probability<" in svg_text
        assert ">0.20<" in svg_text
        assert ">0.80<" in svg_text
        assert "sp1 Probability=0.2000" in svg_text
        assert "sp2 Probability=0.8000" in svg_text
        assert ">OG1<" in svg_text
        assert ">OG2<" in svg_text
        assert "linearGradient" in svg_text
        assert ">log2(TPM + 1)<" not in svg_text
        assert ">0.00<" in svg_text
        assert ">4.00<" in svg_text
        assert "Missing value" in svg_text
        assert ">NA<" in svg_text
        assert "Classification outcome" not in svg_text
        assert "OOF confusion group" not in svg_text
        svg_root = ET.fromstring(svg_text)
        for parent in svg_root.iter():
            labels = [element for element in parent if element.tag.endswith("text")]
            if [element.text for element in labels] == ["log", "2", "(TPM + 1)"]:
                assert float(labels[1].get("y", "0")) > float(labels[0].get("y", "0"))
                break
        else:
            pytest.fail("Heatmap legend does not typeset the base of the logarithm as a subscript")
        text_styles = {
            element.text: element.get("style", "")
            for element in svg_root.iter()
            if element.tag.endswith("text") and element.text is not None
        }
        assert "fill:rgb(0%,0%,0%)" in text_styles["sp1"]
        assert "fill:rgb(0%,0%,0%)" in text_styles["sp2"]
    else:
        assert any("Toytree is unavailable" in warning for warning in warnings)


def test_write_run_tree_prediction_artifacts_parallel_workers_write_outputs(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.tsv"
    tpm_path = tmp_path / "tpm.tsv"
    tree_path = tmp_path / "tree.nwk"
    _metadata().write_csv(metadata_path, separator="\t")
    _write_tpm(tpm_path)
    tree_path.write_text("(sp1:80,sp2:80,sp3:80);\n", encoding="utf-8")
    timing = TimingRecorder()

    with (
        use_tree_axis("age"),
        use_figure_colors(FigureColorsConfig(trait_0="#330099", trait_1="#996600")),
        use_trait_state_labels({0: "C₃", 1: "C₄"}),
    ):
        warnings = write_run_tree_prediction_artifacts(
            run_dir=tmp_path / "run",
            tree_path=tree_path,
            metadata_path=metadata_path,
            tpm_path=tpm_path,
            sample_id_col="species",
            feature_col="orthogroup",
            value_col="tpm",
            trait_state_col="C4",
            group_col="contrast_pair_id",
            oof_predictions=pl.DataFrame(
                {
                    "fold_id": ["0", "0", "1"],
                    "species": ["sp1", "sp2", "sp3"],
                    "label": [0, 1, 0],
                    "prob": [0.2, 0.8, 0.9],
                }
            ),
            thresholds=_thresholds(),
            feature_importance=_feature_importance(),
            coefficients=_coefficients(),
            pred_external_test=pl.DataFrame(
                {
                    "species": ["sp1", "sp2", "sp3"],
                    "true_label": [0, 1, 0],
                    "prob": [0.2, 0.8, 0.9],
                    "pred_label_fixed_threshold": [0, 1, 1],
                    "decision_status": ["accepted", "accepted", "abstained"],
                }
            ),
            parallel_workers=2,
            timing_recorder=timing,
            final_feature_importance=_feature_importance(),
            final_coefficients=_coefficients(),
        )

    assert {"external_test_tree_feature_heatmap_log2_tpm",
            "external_test_tree_feature_heatmap_zscore"} <= set(
        timing.to_frame()["stage"]
    )
    cv_tables_dir = tmp_path / "run" / "cv" / "tables"
    cv_figures_dir = tmp_path / "run" / "cv" / "figures"
    assert (cv_tables_dir / "tree_contrast_pairs_annotation.tsv").exists()
    assert (cv_tables_dir / "tree_feature_heatmap_annotation.tsv").exists()
    assert (cv_tables_dir / "tree_prediction_cv_annotation.tsv").exists()
    assert not (cv_figures_dir / "tree_group.svg").exists()
    assert not (cv_figures_dir / "tree_prediction_cv.svg").exists()
    if (cv_figures_dir / "tree_feature_heatmap_zscore.svg").exists():
        assert (cv_figures_dir / "tree_feature_heatmap_zscore.svg").exists()
        assert (cv_figures_dir / "tree_feature_heatmap_log2_tpm.svg").exists()
        external = tmp_path / "run" / "external_test" / "figures"
        assert not (external / "tree_prediction_external.svg").exists()
        for path in (cv_figures_dir / "tree_feature_heatmap_zscore.svg",
                     external / "tree_feature_heatmap_log2_tpm.svg",
                     external / "accepted_only/tree_feature_heatmap_log2_tpm.svg"):
            svg = path.read_text()
            assert "Age (Ma)" in svg
            assert "rgb(20%,0%,60%)" in svg
            assert "rgb(60%,40%,0%)" in svg
            assert "C₄ probability=" in svg
            assert ">prob<" not in svg
            root = ET.fromstring(svg)
            assert any(
                "rotate(-90.0)" in element.get("transform", "")
                and "".join(element.itertext()) == "C4 probability"
                for element in root.iter()
            )
        full_tree = ET.parse(external / "tree_feature_heatmap_log2_tpm.svg").getroot()
        accepted_tree = ET.parse(
            external / "accepted_only" / "tree_feature_heatmap_log2_tpm.svg"
        ).getroot()
        assert "sp3" in set(full_tree.itertext())
        assert "sp3" not in set(accepted_tree.itertext())
    else:
        assert any("Toytree is unavailable" in warning for warning in warnings)


def test_write_run_tree_prediction_artifacts_uses_requested_feature_limit(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.tsv"
    tpm_path = tmp_path / "tpm.tsv"
    tree_path = tmp_path / "tree.nwk"
    _metadata().write_csv(metadata_path, separator="\t")
    _write_tpm(tpm_path)
    tree_path.write_text("(sp1,sp2,sp3);\n", encoding="utf-8")
    figures_dir = tmp_path / "run" / "cv" / "figures"
    figures_dir.mkdir(parents=True)

    write_run_tree_prediction_artifacts(
        run_dir=tmp_path / "run",
        tree_path=tree_path,
        metadata_path=metadata_path,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        trait_state_col="C4",
        group_col="contrast_pair_id",
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1"],
                "species": ["sp1", "sp2", "sp3"],
                "label": [0, 1, 0],
                "prob": [0.2, 0.8, 0.9],
            }
        ),
        thresholds=_thresholds(),
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        pred_external_test=None,
        feature_limit=1,
    )

    annotation = pl.read_csv(
        tmp_path / "run" / "cv" / "tables" / "tree_feature_heatmap_annotation.tsv",
        separator="\t",
        null_values=["NA"],
    )
    assert annotation.select("feature").unique().to_series().to_list() == ["OG2"]


def test_write_run_tree_prediction_artifacts_uses_annotations_in_standard_heatmaps(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.tsv"
    tpm_path = tmp_path / "tpm.tsv"
    tree_path = tmp_path / "tree.nwk"
    _metadata().write_csv(metadata_path, separator="\t")
    _write_tpm(tpm_path)
    tree_path.write_text("(sp1,sp2,sp3);\n", encoding="utf-8")

    warnings = write_run_tree_prediction_artifacts(
        run_dir=tmp_path / "run",
        tree_path=tree_path,
        metadata_path=metadata_path,
        tpm_path=tpm_path,
        sample_id_col="species",
        feature_col="orthogroup",
        value_col="tpm",
        trait_state_col="C4",
        group_col="contrast_pair_id",
        oof_predictions=pl.DataFrame(
            {
                "fold_id": ["0", "0", "1"],
                "species": ["sp1", "sp2", "sp3"],
                "label": [0, 1, 0],
                "prob": [0.2, 0.8, 0.9],
            }
        ),
        thresholds=_thresholds(),
        feature_importance=_feature_importance(),
        coefficients=_coefficients(),
        pred_external_test=None,
        orthogroup_annotations=_orthogroup_annotations(),
    )

    cv_figures_dir = tmp_path / "run" / "cv" / "figures"
    log2_svg = cv_figures_dir / "tree_feature_heatmap_log2_tpm.svg"
    if log2_svg.exists():
        svg_text = log2_svg.read_text(encoding="utf-8")
        assert "OG1: beta carbonic" in svg_text
        assert (cv_figures_dir / "tree_feature_heatmap_zscore.svg").exists()
        assert not (cv_figures_dir / "tree_feature_heatmap_log2_tpm_annotated.svg").exists()
        assert not (cv_figures_dir / "tree_feature_heatmap_zscore_annotated.svg").exists()
    else:
        assert any("Toytree is unavailable" in warning for warning in warnings)
