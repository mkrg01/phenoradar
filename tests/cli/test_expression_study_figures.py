"""Per-condition rendering is optional, including after a study resumes."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from phenoradar.cli import app
from phenoradar.example_data import write_example_data


def test_skip_condition_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_example_data(tmp_path)
    runner = CliRunner()
    args = ["run", "-c", "config.yml", "--quiet"]
    flag = "--skip-condition-figures"
    single = runner.invoke(app, [*args, flag])
    assert single.exit_code == 2
    assert not (tmp_path / "runs").exists()

    config = tmp_path / "config.yml"
    data = yaml.safe_load(config.read_text())
    data["report"]["figures"].update(formats=["svg"], top_features=2)
    data["runtime"] = {"n_jobs": 1}
    data["study"] = {"conditions": [
        {"name": "All", "sampling": {"strategy": "all_samples"}},
        {"name": "One", "sampling": {
            "strategy": "group_balanced", "max_samples_per_trait_state_per_group": 1,
        }},
    ]}
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, [*args, flag])
    assert result.exit_code == 0, (result.output, result.exception)
    study, = (tmp_path / "runs").glob("*_study_*")
    assert (study / "tables/condition_metrics.tsv").is_file()
    assert list((study / "figures").rglob("*.svg"))
    conditions = study / "conditions"
    assert not list(conditions.rglob("*.svg"))
    assert not list(conditions.rglob("*.pdf"))
    for table in (
        "roc_curve_macro", "pr_curve_macro", "prediction_cv",
        "og_expression_species", "og_expression_group_trait_summary",
    ):
        assert len(list(conditions.glob(f"*/cv/tables/{table}.tsv"))) == 2, table
    resumed = runner.invoke(app, [*args, "--resume", str(study)])
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    metadata = json.loads((study / "study_metadata.json").read_text())
    assert metadata["skip_condition_figures"] is True
    assert not list(conditions.rglob("*.svg"))

    # Reproduce a single condition from its saved report, without source matrices.
    condition = sorted(conditions.iterdir())[0]
    (tmp_path / "tpm.tsv").unlink()
    (tmp_path / "species_metadata.tsv").unlink()
    output = tmp_path / "plots"
    plot = ["plot-cv", str(condition), "--out-dir", str(output), "--species-evidence"]
    result = runner.invoke(app, plot, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (output / "cv/figures/roc_curve_macro.svg").is_file()
    assert list((output / "cv/figures").rglob("*OG*.svg"))
    assert list((output / "cv/figures").rglob("species_manifest.tsv"))
    for curve in ("roc", "pr"):
        table = f"cv/tables/{curve}_curve_macro.tsv"
        assert (condition / table).read_bytes() == (output / table).read_bytes()
    assert not list(conditions.rglob("*.svg"))
    assert runner.invoke(app, plot).exit_code == 2
