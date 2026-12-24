from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phenoradar.cli import app
from phenoradar.provenance import sha256_file


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize("schema", [1, 2])
def test_mapman_uses_ancestors_at_a_single_depth(tmp_path: Path, schema: int) -> None:
    run = tmp_path / "run"
    _write(
        run / "resolved_config.yml",
        "dataset: {orthodb_release: v12.2}\nruntime: {execution_stage: full_run}\n"
        "report: {mapman_enrichment: {coefficient_groups: [positive, negative, all]}}\n",
    )
    features = ("A", "B", "C", "D", "E")
    _write(
        run / "model/tables/retained_features.tsv", "scope\tfold_id\tfeature\n"
        + "".join(f"{scope}\t{fold}\t{og}\n" for scope, fold in
                  [("outer_fold", "1"), ("final_refit", "")] for og in features),
    )
    coeff = dict(zip(features, (1, 0, -1, 1, 1), strict=True))
    _write(
        run / "cv/tables/coefficients_by_fold.tsv", "fold_id\tfeature\tcoef_mean\tmethod\n"
        + "".join(f"1\t{og}\t{value}\tcoef_signed\n" for og, value in coeff.items()),
    )
    _write(
        run / "model/tables/final_refit_coefficients.tsv", "feature\tcoef_mean\tmethod\n"
        + "".join(f"{og}\t{value}\tcoef_signed\n" for og, value in coeff.items()),
    )
    annotation = tmp_path / "annotation"
    assignment_rows = (
        "A\t3.10.1\tassigned\nB\t3.10.2\tassigned\nC\t24.2\tancestor\n"
        "D\t24\tancestor\nE\t\tno_hit\n"
        if schema == 1 else
        "A\t3.10.1\tassigned\nA\t3.10.2\tassigned\nA\t24.2\tassigned\n"
        "B\t3.10.2\tassigned\nC\t24.2\tassigned\nD\t24\tassigned\nE\t\tunassigned\n"
    )
    data = _write(
        annotation / "og_mapman.tsv", "orthogroup\tbin_id\tassignment_status\n" + assignment_rows,
    )
    bins = _write(
        annotation / "bins.tsv", "bin_id\tname\n3.10\tgluconeogenesis\n3.10.1\tenzyme 1\n"
        "3.10.2\tenzyme 2\n24\ttransport\n24.2\tcarrier-mediated transport\n",
    )
    source = (
        {"plaza_release": "5.0", "panel": ["monocots_05:zma"]} if schema == 1
        else {"method": "Mercator", "mercator_version": "v9.0"}
    )
    provenance = _write(annotation / "provenance.json", json.dumps({
        "schema_version": schema, "annotation_scope": "orthogroup", "orthodb_release": "v12",
        **source,
        "results": [{"path": path.name, "sha256": sha256_file(path)} for path in (data, bins)],
    }))

    result = CliRunner().invoke(
        app, ["mapman-enrichment", str(run), "--annotation-dir", str(annotation)]
    )
    assert result.exit_code == 0, result.output
    with (run / "mapman_enrichment/final_refit/positive.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {row["bin_id"] for row in rows} == {"3.10", "24.2"}
    row = next(row for row in rows if row["bin_id"] == "3.10")
    assert [row[key] for key in ("n_background", "background_hits", "selected_ogs")] == [
        "3", "2", "A",
    ]
    if schema == 2:
        transport = next(row for row in rows if row["bin_id"] == "24.2")
        assert [transport[key] for key in ("n_background", "background_hits", "selected_ogs")] == [
            "3", "2", "A",
        ]
        metadata = json.loads((run / "mapman_enrichment/metadata.json").read_text())
        assert metadata["mercator_version"] == "v9.0"
    assert (run / "cv/figures/mapman_enrichment/summary_positive.pdf").is_file()
    assert (run / "model/figures/mapman_enrichment/positive.pdf").is_file()
    assert (run / "model/figures/mapman_enrichment/enrichment_summary.pdf").is_file()
    with (run / "mapman_enrichment/enrichment_summary.tsv").open() as handle:
        assert list(csv.DictReader(handle, delimiter="\t")) == []
    with (run / "mapman_enrichment/final_refit/all.tsv").open() as handle:
        all_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {row["n_selected"] for row in all_rows} == {"2"}
    assert {row["selected_ogs"] for row in all_rows} == (
        {"A", "C"} if schema == 1 else {"A", "A,C"}
    )
    assert (run / "cv/figures/mapman_enrichment/summary_all.pdf").is_file()

    config = run / "resolved_config.yml"
    config.write_text(config.read_text().replace("[positive, negative, all]", "[all]"))
    result = CliRunner().invoke(
        app, ["mapman-enrichment", str(run), "--annotation-dir", str(annotation)]
    )
    assert result.exit_code == 0, result.output
    assert not list((run / "mapman_enrichment").rglob("*positive.tsv"))
    assert not list((run / "cv/figures/mapman_enrichment").rglob("*negative.pdf"))
    assert (run / "model/figures/mapman_enrichment/all.pdf").is_file()
    with (run / "mapman_enrichment/coverage.tsv").open() as handle:
        assert {row["sign"] for row in csv.DictReader(handle, delimiter="\t")} == {"all"}

    data.write_text(data.read_text() + "F\t3.10\tassigned\n")
    result = CliRunner().invoke(
        app, ["mapman-enrichment", str(run), "--annotation-dir", str(annotation)]
    )
    assert result.exit_code != 0
    assert "checksum differs" in result.output

    if schema == 2:
        data.write_text("orthogroup\tbin_id\tassignment_status\n" + assignment_rows.replace(
            "E\t\tunassigned\n", ""
        ))
        info = json.loads(provenance.read_text())
        info["results"][0]["sha256"] = sha256_file(data)
        provenance.write_text(json.dumps(info))
        result = CliRunner().invoke(
            app, ["mapman-enrichment", str(run), "--annotation-dir", str(annotation)]
        )
        assert result.exit_code != 0
        assert "missing 1 model-input OGs" in result.output


def test_summary_shows_selected_og_counts_and_tested_fold_fraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phenoradar import enrichment_figures
    from phenoradar.colors import coefficient_group_colors
    from phenoradar.enrichment_figures import plot_enrichment_summary
    from phenoradar.orthogroup_enrichment import EnrichmentTest, _mapman_summary_rows

    significant = EnrichmentTest("1", 100, 10, 10, 3, 3., .001, .01, "A,B,C")
    not_significant = EnrichmentTest("1", 100, 10, 10, 1, 1., .5, .5, "A")
    final_only = EnrichmentTest("2", 100, 10, 5, 2, 4., .001, .01, "D,E")
    destination = tmp_path / "summary"
    save = enrichment_figures._save

    def check_colors(fig, destination, formats):
        labels = {label.get_text(): label.get_color() for label in fig.axes[0].get_yticklabels()}
        assert labels["Positive coefficients"] == coefficient_group_colors()["positive"]
        assert labels["Negative coefficients"] == coefficient_group_colors()["negative"]
        assert labels["First bin (1)"] == labels["Second bin (2)"] == enrichment_figures._AXIS_COLOR
        save(fig, destination, formats)

    monkeypatch.setattr(enrichment_figures, "_save", check_colors)
    rows = _mapman_summary_rows(
        {"positive": {"1": [significant, not_significant]}, "negative": {}},
        {"positive": [not_significant, final_only], "negative": [final_only]},
        {"positive": {"1": 1, "2": 2}, "negative": {"2": 2}},
        {"1": "First bin", "2": "Second bin"}, .05,
    )
    plot_enrichment_summary(destination, rows, .05, ["svg"])
    svg = destination.with_suffix(".svg").read_text()
    assert "1 OG" in svg and "2 OGs" in svg
    assert "1/2" in svg and "NA" in svg
    assert "First bin" in svg and "Second bin" in svg


def test_mapman_summary_tsv_uses_tested_folds_and_final_counts(tmp_path: Path) -> None:
    from phenoradar.orthogroup_enrichment import (
        EnrichmentScope,
        EnrichmentScopes,
        write_enrichment_report,
    )

    first = {"A", "B", "C", "D"}
    second = {"E", "F", "G", "H"}
    other = {f"OG{i}" for i in range(24)}
    scope_first = EnrichmentScope(first | other, positive=first, negative=set())
    scope_second = EnrichmentScope(first | second | other, positive=second, negative=set())
    bins = {og: {"3.10"} for og in first} | {og: {"4.20"} for og in second}
    bins.update({og: set() for og in other})
    output = tmp_path / "mapman_enrichment"
    write_enrichment_report(
        tmp_path, output, EnrichmentScopes({"5": scope_first, "9": scope_second}, scope_first),
        bins, {"3.10": "First bin", "4.20": "Second bin"}, id_column="bin_id", term_kind="BIN",
        fdr=.05, formats=["svg"], coefficient_groups=["positive"],
    )
    with (output / "enrichment_summary.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["bin_id"] for row in rows] == ["3.10", "4.20"]
    final_test, cv_only = rows
    assert final_test["coefficient_group"] == "positive"
    assert final_test["final_selected_ogs"] == "4"
    assert float(final_test["final_fold_enrichment"]) == pytest.approx(7.0)
    assert float(final_test["final_adjusted_p_value"]) < .05
    assert [final_test[key] for key in ("n_folds_significant", "n_folds_tested")] == ["1", "2"]
    assert float(final_test["significant_cv_folds_pct"]) == 50.0
    assert cv_only["final_selected_ogs"] == "0"
    assert cv_only["final_fold_enrichment"] == cv_only["final_adjusted_p_value"] == "NA"
    assert [cv_only[key] for key in ("n_folds_significant", "n_folds_tested")] == ["1", "1"]
