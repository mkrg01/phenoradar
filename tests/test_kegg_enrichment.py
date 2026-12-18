from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phenoradar.cli import app


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("full_run", [False, True])
def test_kegg_enrichment_uses_one_og_per_term_and_separate_bh_families(
    tmp_path: Path,
    full_run: bool,
) -> None:
    annotation = tmp_path / "annotation"
    other = [f"C{i}" for i in range(48)]
    _write(
        annotation / "og_kos.tsv",
        "orthogroup\tko\taccepted\n"
        "A\tK00001\t1\nA\tK00002\t1\nB\tK00003\t1\nD\tK00001\t0\n"
        + "".join(f"{og}\tK00004\t1\n" for og in other),
    )
    _write(
        annotation / "ko_modules.tsv",
        "ko\tmodule\nK00001\tM00001\nK00002\tM00001\nK00003\tM00002\n",
    )
    _write(
        annotation / "ko_pathways.tsv",
        "ko\tpathway\nK00001\tmap00010\nK00002\tmap00010\nK00003\tmap00020\nK00003\tmap00030\n",
    )
    _write(annotation / "module_names.tsv", "M00001\tExample module\n")

    run = tmp_path / "run"
    stage = "full_run" if full_run else "cv_only"
    _write(
        run / "resolved_config.yml", f"runtime: {{execution_stage: {stage}}}\n"
        + ("report: {kegg_enrichment: {coefficient_groups: [positive, negative, all]}}\n"
           if full_run else ""),
    )
    features = ["A", "B", "D", *other]
    retained = "".join(f"outer_fold\t{fold}\t0\t{og}\n" for fold in (1, 2) for og in features)
    if full_run:
        retained += "".join(f"final_refit\tNA\t0\t{og}\n" for og in features)
    _write(
        run / "model/tables/retained_features.tsv",
        "scope\tfold_id\tsample_set_id\tfeature\n" + retained,
    )
    signs = {"A": 1, "B": -1, "D": 1}
    other_fold = {"C0": 1, "B": -1}
    _write(
        run / "cv/tables/coefficients_by_fold.tsv",
        "fold_id\tfeature\tcoef_mean\tmethod\n"
        + "".join(
            f"{fold}\t{og}\t{selected.get(og, 0)}\tcoef_signed\n"
            for fold, selected in [(1, signs), (2, other_fold)]
            for og in features
        ),
    )
    if full_run:
        _write(
            run / "model/tables/final_refit_coefficients.tsv",
            "feature\tcoef_mean\tmethod\n"
            + "".join(f"{og}\t{signs.get(og, 0)}\tcoef_signed\n" for og in features),
        )

    result = CliRunner().invoke(
        app, ["kegg-enrichment", str(run), "--annotation-dir", str(annotation)]
    )
    assert result.exit_code == 0, result.output
    root = run / "kegg_enrichment"
    module, pathway = root / "module", root / "pathway"
    m = _rows(module / "cv/fold_1/positive.tsv")[0]
    p = _rows(pathway / "cv/fold_1/positive.tsv")[0]
    assert m["name"] == "Example module"
    assert p["name"] == "map00010"
    for row in (m, p):
        assert row["background_hits"] == row["selected_hits"] == "1"
        assert row["n_background"] == "50"
        assert row["n_selected"] == "1"
        assert row["selected_ogs"] == "A"
        assert float(row["p_value"]) == pytest.approx(0.02)
    assert float(m["adjusted_p_value"]) == pytest.approx(0.04)
    assert float(p["adjusted_p_value"]) == pytest.approx(0.06)
    assert {row["selected_ogs"] for row in _rows(module / "cv/fold_2/positive.tsv")} == {""}

    for directory, expected in ((module, "1"), (pathway, "0")):
        summary = _rows(directory / "cv/summary_positive.tsv")[0]
        assert summary["n_folds_significant"] == expected
        assert summary["n_folds_tested"] == "2"
        cv_figures = run / "cv/figures/kegg_enrichment" / directory.name
        model_figures = run / "model/figures/kegg_enrichment" / directory.name
        assert (cv_figures / "summary_positive.pdf").read_bytes().startswith(b"%PDF-")
        assert (cv_figures / "fold_1/negative.pdf").is_file()
        assert (model_figures / "negative.pdf").is_file() is full_run
        assert (directory / "final_refit").exists() is full_run
        if full_run:
            rows = _rows(directory / "final_refit/all.tsv")
            assert {row["n_selected"] for row in rows} == {"2"}
            assert {row["n_background"] for row in rows} == {"50"}
            assert {row["selected_ogs"] for row in rows} == {"A", "B"}
            assert (cv_figures / "summary_all.pdf").is_file()
            assert (model_figures / "all.pdf").is_file()

    assert not list(root.rglob("*.pdf"))
    metadata = json.loads((root / "metadata.json").read_text())
    assert metadata["collections"] == ["module", "pathway"]
    assert metadata["cv_fold_count"] == 2
    assert metadata["final_refit"] is full_run
    assert metadata["coefficient_groups"] == (["positive", "negative", "all"] if full_run
                                              else ["positive", "negative"])
