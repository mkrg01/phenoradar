from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from math import comb
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phenoradar.cli import app
from phenoradar.orthogroup_enrichment import test_overrepresentation as overrepresentation

_ONTOLOGY = """format-version: 1.2
data-version: releases/2026-12-14

[Term]
id: GO:0008150
name: biological process
namespace: biological_process

[Term]
id: GO:0003674
name: molecular function
namespace: molecular_function

[Term]
id: GO:0005575
name: cellular component
namespace: cellular_component

[Term]
id: GO:0000010
name: Child process
namespace: biological_process
alt_id: GO:0000020
relationship: part_of GO:0000011 ! Parent process
relationship: regulates GO:0000012 ! Other process

[Term]
id: GO:0000011
name: Parent process
namespace: biological_process
is_a: GO:0008150 ! biological process

[Term]
id: GO:0000012
name: Other process
namespace: biological_process
is_a: GO:0008150 ! biological process

[Term]
id: GO:0000040
name: Example activity
namespace: molecular_function
is_a: GO:0003674 ! molecular function

[Term]
id: GO:0000050
name: Example compartment
namespace: cellular_component
is_a: GO:0005575 ! cellular component
"""


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_go_adjustment_includes_terms_without_selected_hits() -> None:
    counts = Counter({"hit": 2, "zero_hits": 3, "universal": 20})
    tests = {row.term_id: row for row in overrepresentation(counts, {"hit": ["a", "b"]}, 20, 2)}
    expected = 1 / comb(20, 2)
    assert set(tests) == {"hit", "zero_hits"}
    assert tests["hit"].p_value == pytest.approx(expected)
    assert tests["hit"].adjusted_p_value == pytest.approx(2 * expected)
    assert tests["zero_hits"].adjusted_p_value == pytest.approx(1)
    assert overrepresentation(counts, {}, 20, 0) == []


@pytest.mark.parametrize(
    ("full_run", "aspect_config", "aspects", "adjusted_p"),
    [
        (False, "", ["BP", "MF", "CC"], 1.0),
        (True, "", ["BP", "MF", "CC"], 1.0),
        (True, "report: {go_enrichment: {aspects: [BP], "
               "coefficient_groups: [positive, negative, all]}}\n", ["BP"], 0.75),
        (False, "report: {go_enrichment: {aspects: [MF, CC]}}\n", ["MF", "CC"], 1.0),
    ],
)
def test_go_report_uses_annotated_og_background_per_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_run: bool,
    aspect_config: str,
    aspects: list[str],
    adjusted_p: float,
) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    _write(cache / "phenoradar/go/go-basic.2026-12-14.obo", _ONTOLOGY)
    archive = cache / "phenoradar/orthodb/odb12v2_OG_xrefs.tab.gz"
    archive.parent.mkdir(parents=True)
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        handle.write(
            "A\tbiological_process\tGO:0000020\t1\n"
            "A\tbiological_process\tGO:0000010\t2\n"
            "B\tbiological_process\tGO:0000012\t1\n"
            "B\tmolecular_function\tGO:0000040\t1\n"
            "B\tcellular_component\tGO:0000050\t1\n"
            "U\tbiological_process\tGO:1234567\t1\n"
        )

    run = tmp_path / "run"
    stage = "full_run" if full_run else "cv_only"
    _write(
        run / "resolved_config.yml",
        f"dataset: {{orthodb_release: v12.2}}\nruntime: {{execution_stage: {stage}}}\n"
        + aspect_config,
    )
    _write(
        run / "model/tables/retained_features.tsv",
        "scope\tfold_id\tsample_set_id\tfeature\n"
        "outer_fold\t1\t0\tA\nouter_fold\t1\t0\tB\nouter_fold\t1\t0\tU\n"
        "outer_fold\t2\t0\tA\nouter_fold\t2\t0\tB\n"
        + ("final_refit\tNA\t0\tA\nfinal_refit\tNA\t0\tB\n" if full_run else ""),
    )
    _write(
        run / "cv/tables/coefficients_by_fold.tsv",
        "fold_id\tfeature\tcoef_mean\tmethod\n"
        "1\tA\t1\tcoef_signed\n1\tB\t-1\tcoef_signed\n1\tU\t1\tcoef_signed\n"
        "2\tA\t0\tcoef_signed\n2\tB\t-1\tcoef_signed\n",
    )
    if full_run:
        _write(
            run / "model/tables/final_refit_coefficients.tsv",
            "feature\tcoef_mean\tmethod\nA\t1\tcoef_signed\nB\t-1\tcoef_signed\n",
        )

    result = CliRunner().invoke(app, ["go-enrichment", str(run)])
    assert result.exit_code == 0, result.output
    out = run / "go_enrichment"
    positive = _rows(out / "cv/fold_1/positive.tsv")
    by_term = {row["go_id"]: row for row in positive}
    expected_terms = {
        "BP": {"GO:0000010", "GO:0000011", "GO:0000012"},
        "MF": {"GO:0000040"},
        "CC": {"GO:0000050"},
    }
    assert set(by_term) == set.union(*(expected_terms[aspect] for aspect in aspects))
    assert {row["n_background"] for row in positive} == {"2"}
    assert {row["n_selected"] for row in positive} == {"1"}
    if "BP" in aspects:
        assert by_term["GO:0000010"]["selected_hits"] == "1"
        assert by_term["GO:0000011"]["selected_ogs"] == "A"
        assert by_term["GO:0000012"]["selected_hits"] == "0"
        assert float(by_term["GO:0000010"]["adjusted_p_value"]) == pytest.approx(adjusted_p)
    assert _rows(out / "cv/fold_2/positive.tsv") == []
    assert {row["n_folds_tested"] for row in _rows(out / "cv/summary_positive.tsv")} == {"1"}
    assert {row["n_folds_tested"] for row in _rows(out / "cv/summary_negative.tsv")} == {"2"}
    coverage = _rows(out / "coverage.tsv")
    assert coverage[0]["n_selected_total"] == "2"
    assert coverage[0]["n_selected_annotated"] == "1"
    assert (out / "final_refit").exists() is full_run
    cv_figures = run / "cv/figures/go_enrichment"
    assert (cv_figures / "fold_1/positive.pdf").read_bytes().startswith(b"%PDF-")
    assert (cv_figures / "summary_negative.pdf").is_file()
    assert (run / "model/figures/go_enrichment/positive.pdf").is_file() is full_run
    assert not list(out.rglob("*.pdf"))
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["unresolved_go_ids"] == ["GO:1234567"]
    assert metadata["aspects"] == aspects
    groups = ["positive", "negative"]
    if "coefficient_groups" in aspect_config:
        groups.append("all")
        assert _rows(out / "cv/fold_1/all.tsv") == []  # All annotated OGs were selected.
        assert {row["n_selected"] for row in _rows(out / "cv/fold_2/all.tsv")} == {"1"}
        all_coverage = [row for row in coverage if row["sign"] == "all"]
        assert all_coverage[0]["n_selected_total"] == "3"
        assert all_coverage[0]["n_selected_annotated"] == "2"
        assert (cv_figures / "summary_all.pdf").is_file()
        assert (run / "model/figures/go_enrichment/all.pdf").is_file()
    assert metadata["coefficient_groups"] == groups
