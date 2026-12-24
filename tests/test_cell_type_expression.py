import gzip
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl
import pytest
import yaml
from scipy import sparse
from test_amino_acid import fixture_config, settings
from test_combined import combined_config
from typer.testing import CliRunner

from phenoradar.amino_acid import AASite, AATransform
from phenoradar.amino_acid_run import AAMember
from phenoradar.cell_type_enrichment import (
    _null_means,
    amino_acid_candidates,
    expression_candidates,
    write_cell_type_enrichment,
)
from phenoradar.cell_type_expression import (
    _read_cpm,
    rank_site_orthogroups,
    row_zscores,
    write_cell_type_expression_figures,
)
from phenoradar.cli import app
from phenoradar.config import AppConfig
from phenoradar.config.schema import CellTypeAtlasConfig
from phenoradar.figure_runtime import use_figure_formats
from phenoradar.figures import FigureError
from phenoradar.glmnet import GlmnetLogisticRegression
from phenoradar.model_selection import Candidate


@pytest.mark.parametrize("representation", ["dense", "sparse", "layer"])
def test_cpm_pools_counts_and_preserves_missing_values(
    tmp_path: Path, representation: str,
) -> None:
    ad = pytest.importorskip("anndata")
    counts = np.array([[1, 3, 6], [2, 1, 7], [0, 1, 4], [0, 0, 0], [50, 0, 0]])
    atlas = ad.AnnData(X=sparse.csr_matrix(counts) if representation == "sparse" else counts)
    atlas.obs["custom_type"] = ["A", "A", "B", "Empty", "Unknown"]
    atlas.var_names = ["gene1", "gene2", "background"]
    layer = None
    if representation == "layer":
        layer = "counts"
        atlas.layers[layer] = sparse.csr_matrix(counts)
        atlas.X = np.log1p(counts)
    path = tmp_path / "atlas.h5ad"
    atlas.write_h5ad(path)
    mapping = tmp_path / "mapping.tsv.gz"
    with gzip.open(mapping, "wt") as handle:
        handle.write(
            "gene_id\torthogroup\n"
            "gene1\tOG_A\ngene1\tOG_A\ngene2\tOG_A\ngene1\tOG_B\n"
            "absent\tOG_absent\n",
        )
    config = CellTypeAtlasConfig(
        h5ad_path=str(path), gene_to_orthogroup_path=str(mapping), cell_type_col="custom_type",
        counts_layer=layer,
    )
    labels, cpm, warnings = _read_cpm(
        config, ["OG_A", "OG_B", "OG_absent"], cell_types=["B", "A", "Empty"],
    )
    assert labels == ["B", "A", "Empty"]
    np.testing.assert_allclose(
        cpm, [[200_000, 350_000, np.nan], [0, 150_000, np.nan], [np.nan] * 3],
    )
    expected_z = 1 / np.sqrt(2)
    np.testing.assert_allclose(
        row_zscores(cpm), [[-expected_z, expected_z, np.nan]] * 2 + [[np.nan] * 3],
    )
    assert np.isnan(row_zscores(np.array([[1.0, 1.0], [np.nan, 0.0]]))).all()
    assert "2 of 3" in warnings[0]
    assert _read_cpm(config, ["OG_A"])[0] == ["A", "B", "Empty"]
    if representation == "layer":
        config.counts_layer = None
        with pytest.raises(FigureError, match="nonnegative raw counts"):
            _read_cpm(config, ["OG_A"])


def test_rank_og_sums_sites_before_applying_limit(tmp_path: Path) -> None:
    (tmp_path / "amino_acid_site_scores.tsv").write_text(
        "orthogroup\tnormalized_pss\nOG1\t0.4\nOG2\t0.3\nOG2\t0.2\nOG3\t0\n",
    )
    assert rank_site_orthogroups(tmp_path, 1) == ["OG2"]


def test_disabled_report_does_not_read_atlas_inputs(tmp_path: Path) -> None:
    config = AppConfig.model_validate({
        "report": {
            "phylogenetic_imputation": {"enabled": False},
            "figures": {"top_features": 2, "formats": ["svg"]},
            "cell_type_expression": {
                "enabled": False,
                "atlas": {
                        "h5ad_path": "absent.h5ad", "gene_to_orthogroup_path": "absent.tsv",
                    },
            },
        },
    })
    importance = pl.DataFrame({"feature": ["OG1"], "importance_mean": [1.0]})

    warnings = write_cell_type_expression_figures(
        tmp_path, config, expression_importance=importance,
    )
    assert warnings == []
    assert not list(tmp_path.iterdir())


def test_site_weighted_null_draws_distinct_ogs_with_successive_weights() -> None:
    draws = _null_means(np.eye(3), 2, np.array([1., 2., 5.]), 48, 30_000)
    assert np.isin(draws, [0., 0.5]).all()
    np.testing.assert_array_equal(draws.sum(axis=1), 1)
    # The missing OG probabilities are obtained by summing both possible draw orders.
    expected = 1 - np.array([2 / 8 * 5 / 6 + 5 / 8 * 2 / 3,
                             1 / 8 * 5 / 7 + 5 / 8 * 1 / 3,
                             1 / 8 * 2 / 7 + 2 / 8 * 1 / 6])
    np.testing.assert_allclose(2 * draws.mean(axis=0), expected, atol=0.012, rtol=0)


def test_signed_enrichment_uses_shared_retained_background(tmp_path: Path) -> None:
    candidates = expression_candidates(pl.DataFrame({
        "feature": ["OG1", "OG2", "OG3", "OG4", "OG5"],
        "coef_mean": [2., -1., 0., -2., 1.],
        "method": ["coef_signed"] * 5,
    }))
    cpm = np.array([[90., 10.], [10., 90.], [50., 50.], [np.nan, np.nan], [70., 30.]])
    for name in ("model/tables", "model/figures"):
        (tmp_path / name).mkdir(parents=True)
    with use_figure_formats(["svg"]):
        warnings = write_cell_type_enrichment(
            tmp_path, candidates, ["A", "B"], cpm, seed=42,
            coefficient_groups=["positive", "negative", "all"],
        )
    assert warnings == [
        "Cell-type enrichment (negative coefficients): 1 of 2 selected OGs have atlas expression.",
        "Cell-type enrichment (all coefficients): 3 of 4 selected OGs have atlas expression.",
    ]
    for sign, count, observed in (
        ("positive", 2, [80., 20.]),
        ("negative", 1, [10., 90.]),
        ("all", 3, [170 / 3, 130 / 3]),
    ):
        table = pl.read_csv(
            tmp_path / f"model/tables/cell_type/cell_type_enrichment_{sign}.tsv", separator="\t",
        )
        assert table["n_selected_analyzed"].to_list() == [count] * 2
        assert table["n_eligible_analyzed"].to_list() == [4, 4]
        np.testing.assert_allclose(table["observed_pct"], observed)
        np.testing.assert_allclose(table["expected_pct"], [55., 45.])
        assert table["p_holm"].min() == pytest.approx(min(1, 2 * table["p_enrichment"].min()))
        figure = tmp_path / f"model/figures/cell_type/cell_type_enrichment_null_{sign}.svg"
        label = "All selected OGs" if sign == "all" else f"{sign.capitalize()} coefficients"
        assert label in list(ET.parse(figure).getroot().itertext())


def test_amino_acid_coefficient_groups_can_overlap() -> None:
    active = np.arange(20) < 2
    sites = [AASite(og, 0, 1., 0, 0, 0., known=active, active=active)
             for og in ("OG1", "OG2", "OG3")]
    transform = AATransform(settings(), sites, [])
    members = []
    for index, beta in enumerate(([2., 0., 0., -1., 0., 0.], [0., -3., 0., 0., 0., 0.])):
        model = GlmnetLogisticRegression()
        model.coef_ = np.array(beta)
        members.append(AAMember(transform, model, "final_refit", index, Candidate(0, {})))
    assert amino_acid_candidates(members).rows() == [
        ("OG1", 1, True, True), ("OG2", 1, False, True), ("OG3", 1, False, False),
    ]


@pytest.mark.parametrize(
    ("mode", "stage", "formats"),
    [
        ("expression", "cv_only", None),
        ("expression", "full_run", None),
        ("amino_acid", "cv_only", None),
        ("amino_acid", "full_run", None),
        ("amino_acid", "full_run", ["svg", "pdf"]),
        ("combined", "cv_only", None),
        ("combined", "full_run", None),
        ("expression", "cv_only", ["pdf"]),
        ("amino_acid", "cv_only", ["svg", "pdf"]),
        ("combined", "cv_only", ["svg"]),
    ],
)
def test_run_writes_atlas_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, stage: str,
    formats: list[str] | None,
) -> None:
    ad = pytest.importorskip("anndata")
    path = (fixture_config(tmp_path, "aa_frequency") if mode == "amino_acid"
            else combined_config(tmp_path))
    config = yaml.safe_load(path.read_text())
    config["feature_mode"] = mode
    config["runtime"]["execution_stage"] = stage
    config["report"]["figures"] = {"top_features": 1}
    if formats is not None:
        config["report"]["figures"]["formats"] = formats
    expect_enrichment = stage == "full_run" and mode in {"expression", "amino_acid"}
    if expect_enrichment and mode == "amino_acid":
        config["preprocess"]["amino_acid"]["ranked_site_filter"] = {"method": "none"}
        alignments = Path(config["dataset"]["amino_acid"]["alignment_dir"])
        extension = next(alignments.iterdir()).suffix
        (alignments / f"NOISE{extension}").write_text("".join(
            f">s{i}_gene\n{'AAA' if (i // 2) % 2 else 'VVV'}\n" for i in range(8)
        ))
    if formats is not None:
        tree = tmp_path / "tree.nwk"
        tree.write_text("((s0,s1),(s2,s3),(s4,s5),(s6,s7),external,unknown);\n")
        config["dataset"]["tree_path"] = str(tree)
        config["runtime"]["n_jobs"] = 2
        if mode == "amino_acid":
            tpm = tmp_path / "expression.tsv"
            tpm.write_text("species\torthogroup\ttpm\n" + "".join(
                f"s{i}\tOG1\t{i + 1}\n" for i in range(8)
            ))
            config["dataset"].setdefault("orthogroup_tpm", {})["path"] = str(tpm)
    config["report"]["cell_type_expression"] = {
        "enabled": True,
        "atlas": {"h5ad_path": "atlas.h5ad", "gene_to_orthogroup_path": "mapping.tsv"},
        "cell_types": ["type_b", "type_a"],
    }
    # Expression and residues encode the same signal. At this penalty the
    # combined fit attributes the signal to expression alone.
    if mode == "combined":
        config["model_selection"]["search_space"]["amino_acid_penalty_ratio"] = [1]
    elif mode == "expression":
        config["model_selection"]["search_space"].pop("amino_acid_penalty_ratio")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    annotation = tmp_path / "cache/phenoradar/orthodb/odb12v2_OGs.tab.gz"
    annotation.parent.mkdir(parents=True)
    annotation.write_bytes(gzip.compress(
        b"OG1\t3193\tSequence group\nEXPR\t3193\tExpression group\n"
    ))
    config["dataset"]["orthodb_release"] = "v12.2"
    path.write_text(yaml.safe_dump(config))
    atlas = ad.AnnData(X=np.array([[2, 1, 3, 4], [1, 3, 1, 5]]))
    atlas.obs["cell_type"] = ["type_a", "type_b"]
    atlas.var_names = ["seq_gene", "expr_gene", "noise_gene", "background"]
    atlas.write_h5ad(tmp_path / "atlas.h5ad")
    (tmp_path / "mapping.tsv").write_text(
        "gene_id\torthogroup\nseq_gene\tOG1\nexpr_gene\tEXPR\nnoise_gene\tNOISE\n",
    )

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "-c", str(path), "--quiet"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    run = next(directory for directory in (tmp_path / "runs").iterdir() if directory.is_dir()
               and not directory.name.startswith("."))
    figure_dir = run / ("model" if stage == "full_run" else "cv") / "figures" / "cell_type"
    selected = formats or ["pdf"]
    assert not list(run.glob("*/figures/cell_type_*.*"))
    assert not list(run.glob("*/tables/cell_type_*.tsv"))
    expression = pl.read_csv(
        figure_dir.parent.parent / "tables/cell_type/cell_type_expression.tsv",
        separator="\t", null_values="NA",
    )
    og, expected_cpm = ("OG1", [100_000, 200_000]) if mode == "amino_acid" else (
        "EXPR", [300_000, 100_000],
    )
    plotted = expression.filter(pl.col("orthogroup") == og)
    assert plotted["cell_type"].to_list() == ["type_b", "type_a"]
    np.testing.assert_allclose(plotted["cpm"], expected_cpm)
    np.testing.assert_allclose(plotted["z_score"], row_zscores(np.array([expected_cpm], float))[0])
    stems = {"cell_type_expression_cpm": "CPM", "cell_type_expression_zscore": "Row z-score"}
    assert set(run.glob("*/figures/cell_type/cell_type_expression_*")) == {
        figure_dir / f"{stem}.{extension}" for extension in selected for stem in stems
    }
    for stem, scale in stems.items():
        if "pdf" in selected:
            assert (figure_dir / f"{stem}.pdf").read_bytes().startswith(b"%PDF-")
        if "svg" in selected:
            figure = figure_dir / f"{stem}.svg"
            labels = [node.text for node in ET.parse(figure).iter("{http://www.w3.org/2000/svg}text")]
            assert scale in labels
            assert labels.index("Type b") < labels.index("Type a")
            assert ("Sequence group (OG1)" in labels) == (mode == "amino_acid")
            assert ("Expression group (EXPR)" in labels) == (mode != "amino_acid")
    suffix = "_positive" if mode == "expression" else "_all"
    enrichment = run / f"model/tables/cell_type/cell_type_enrichment{suffix}.tsv"
    assert enrichment.is_file() == expect_enrichment
    assert set(run.glob("*/figures/cell_type/cell_type_enrichment*")) == (
        {figure_dir / f"cell_type_enrichment_null{suffix}.{extension}" for extension in selected}
        if expect_enrichment else set()
    )
    if expect_enrichment:
        table = pl.read_csv(enrichment, separator="\t")
        assert table["cell_type"].to_list() == ["type_b", "type_a"]
        assert table["n_draws"].to_list() == [50_000, 50_000]
        assert table["n_selected_analyzed"].to_list() == [1, 1]
        assert table["n_eligible_analyzed"].to_list() == [2, 2]
        p = table["p_enrichment"].min()
        assert table["p_holm"].min() == pytest.approx(min(1, 2 * p))
        if mode == "expression":
            assert table["observed_pct"][0] == pytest.approx(75)
            assert table["expected_pct"][0] == pytest.approx(50)
        else:
            assert table["observed_pct"][0] == pytest.approx(100 / 3)
            assert table["expected_pct"][0] == pytest.approx(0.4 * 100 / 3 + 0.6 * 25, abs=0.1)
        if "svg" in selected:
            root = ET.parse(figure_dir / f"cell_type_enrichment_null{suffix}.svg").getroot()
            labels = list(root.itertext())
            assert "Null distribution" in labels and "Mean OG expression fraction (%)" in labels
            assert "Type b" in labels and "Type a" in labels
            assert not any("selected OGs analyzed" in text or " mode" in text for text in labels)
        if "pdf" in selected:
            assert (figure_dir / f"cell_type_enrichment_null{suffix}.pdf").read_bytes().startswith(
                b"%PDF-",
            )
    if formats is not None:
        cv_figures = run / "cv/figures"
        expected = ["confusion_matrix", "og_expression_by_group_trait_heatmap"]
        if mode == "expression":
            expected.append("tree_feature_heatmap_zscore")
        elif mode == "amino_acid":
            expected.append("tree_feature_heatmap_amino_acid")
        for stem in expected:
            assert {path.suffix for path in cv_figures.glob(f"{stem}.*")} == {
                f".{extension}" for extension in selected
            }
        distributions = cv_figures / "og_expression_by_group_trait"
        assert {p.suffix for p in distributions.iterdir()} == {
            f".{extension}" for extension in selected
        }
        assert not distributions.with_suffix(".pdf").exists()


def test_combined_atlas_uses_both_rankings_and_displays_overlap_once(tmp_path: Path) -> None:
    ad = pytest.importorskip("anndata")
    atlas_path = tmp_path / "atlas.h5ad"
    data = ad.AnnData(X=np.array([[1, 2, 3, 4], [3, 2, 1, 4]]))
    data.obs["cell_type"] = ["A", "B"]
    data.var_names = ["g1", "g2", "g3", "background"]
    data.write_h5ad(atlas_path)
    mapping = tmp_path / "mapping.tsv"
    mapping.write_text("gene_id\torthogroup\ng1\tOG1\ng2\tOG2\ng3\tOG3\n")
    config = AppConfig.model_validate({
        "feature_mode": "combined",
        "dataset": {"amino_acid": {"alignment_dir": "unused"}},
        "model_selection": {"search_space": {"alpha": [1]}},
        "runtime": {"execution_stage": "full_run"},
        "report": {
            "phylogenetic_imputation": {"enabled": False},
            "figures": {"top_features": 2, "formats": ["svg"]},
            "cell_type_expression": {
                "enabled": True,
                "atlas": {
                        "h5ad_path": str(atlas_path), "gene_to_orthogroup_path": str(mapping),
                    },
            },
        },
        "preprocess": {
            "amino_acid": {"aggregation": "aa_frequency"},
            "expression": {
                    "missing_expression": {"method": "neutral"}, "absent_feature_fill": "nan",
                },
        },
    })
    tables = tmp_path / "model/tables"
    tables.mkdir(parents=True)
    (tables / "amino_acid_site_scores.tsv").write_text(
        "orthogroup\tnormalized_pss\nOG3\t0.6\nOG2\t0.3\nOG4\t0.1\n",
    )
    importance = pl.DataFrame({
        "feature": ['["expression","OG1"]', '["expression","OG2"]', '["expression","OG0"]',
                    '["OG5",1,"A"]'],
        "importance_mean": [0.7, 0.2, 0.1, 0.9],
    })
    warnings = write_cell_type_expression_figures(
        tmp_path, config, expression_importance=importance,
    )
    assert warnings == []
    figure = tmp_path / "model/figures/cell_type/cell_type_expression_cpm.svg"
    labels = [node.text for node in ET.parse(figure).iter("{http://www.w3.org/2000/svg}text")]
    assert [label for label in labels if label and label.startswith("OG")] == ["OG1", "OG2", "OG3"]
