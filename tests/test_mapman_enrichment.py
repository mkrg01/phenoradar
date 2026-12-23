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
    from phenoradar.colors import coefficient_group_colors, figure_colors
    from phenoradar.enrichment_figures import plot_enrichment_summary
    from phenoradar.orthogroup_enrichment import EnrichmentTest

    significant = EnrichmentTest("1", 100, 10, 10, 3, 3., .001, .01, "A,B,C")
    not_significant = EnrichmentTest("1", 100, 10, 10, 1, 1., .5, .5, "A")
    final_only = EnrichmentTest("2", 100, 10, 5, 2, 4., .001, .01, "D,E")
    destination = tmp_path / "summary"
    save = enrichment_figures._save

    def check_colors(fig, destination, formats):
        labels = {label.get_text(): label.get_color() for label in fig.axes[0].get_yticklabels()}
        assert labels["Positive coefficients"] == coefficient_group_colors()["positive"]
        assert labels["Negative coefficients"] == coefficient_group_colors()["negative"]
        assert labels["First bin (1)"] != figure_colors().enrichment_significant
        assert labels["Second bin (2)"] == figure_colors().enrichment_significant
        save(fig, destination, formats)

    monkeypatch.setattr(enrichment_figures, "_save", check_colors)
    plot_enrichment_summary(
        destination, {"positive": {"1": [significant, not_significant]}, "negative": {}},
        {"positive": [not_significant, final_only], "negative": [final_only]},
        {"positive": {"1": 1, "2": 2}, "negative": {"2": 2}},
        {"1": "First bin", "2": "Second bin"}, .05, ["svg"],
    )
    svg = destination.with_suffix(".svg").read_text()
    assert "1 OG" in svg and "2 OGs" in svg
    assert "1/2" in svg and "NA" in svg
    assert "First bin" in svg and "Second bin" in svg
