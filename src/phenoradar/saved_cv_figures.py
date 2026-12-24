"""Render selected expression CV diagnostics from a completed run's report tables."""

import csv
from pathlib import Path

import polars as pl

from phenoradar.config import AppConfig
from phenoradar.cv_display import fold_group_labels
from phenoradar.figure_runtime import FigureWorkers, use_figure_settings
from phenoradar.figures import write_cv_species_evidence_figures, write_run_figures
from phenoradar.og_expression_figures import render_group_trait_expression
from phenoradar.table_io import read_predictions

_IDS = {
    "species", "target_species", "group_id", "fold_id", "feature", "orthogroup",
    "orthogroup_annotation",
}


def _table(path: Path) -> pl.DataFrame:
    # Preserve leading zeroes and literal IDs such as "NA".
    with path.open(encoding="utf-8", newline="") as handle:
        columns = set(next(csv.reader(handle, delimiter="\t")))
    return pl.read_csv(
        path, separator="\t", infer_schema_length=None,
        schema_overrides={key: pl.String for key in columns & _IDS},
        null_values={key: "NA" for key in columns - _IDS},
    )


def render_saved_cv(
    run_dir: Path, output: Path, config: AppConfig, *, species_evidence: bool, workers: int,
) -> list[str]:
    """Keep original run tables and figures intact, including the macro curve TSVs."""
    tables = run_dir / "cv/tables"
    predictions = read_predictions(tables / "prediction_cv.tsv").rename({"true_label": "label"})
    groups = _table(run_dir / "split/tables/fold_validation_groups.tsv")

    def optional(name: str) -> pl.DataFrame | None:
        path = tables / f"{name}.tsv"
        return _table(path) if path.is_file() else None

    summary = optional("og_expression_group_trait_summary")
    annotations = None if summary is None else summary.select(
        pl.col("orthogroup").alias("feature"), "orthogroup_annotation",
    ).unique()
    ensemble = optional("ensemble_model_probs")
    trait = config.dataset.metadata.trait_state_col
    output.mkdir(parents=True, exist_ok=False)
    with use_figure_settings(config.report.figures), FigureWorkers(workers) as pool:
        warnings = write_run_figures(
            run_dir=output, oof_predictions=predictions, cv_group_labels=fold_group_labels(groups),
            metrics_cv=_table(tables / "metrics_cv.tsv"),
            feature_importance=_table(tables / "feature_importance.tsv"),
            coefficients=_table(tables / "coefficients.tsv"),
            feature_importance_by_fold=optional("feature_importance_by_fold"),
            coefficients_by_fold=optional("coefficients_by_fold"),
            loss_by_split_cv=optional("loss_by_split_cv"),
            ensemble_model_probs=ensemble, model_selection_trials=None,
            top_features=config.report.figures.top_features, trait_name=trait,
            orthogroup_annotations=annotations, parallel_workers=workers, workers=pool,
        )
        accepted = optional("accepted_only/og_expression_group_trait_summary")
        for suffix, data in (("", summary), ("accepted_only", accepted)):
            if data is not None:
                render_group_trait_expression(
                    data, _table(tables / suffix / "og_expression_species.tsv"),
                    output / "cv/figures" / suffix, config,
                )
        if species_evidence and (tables / "cv_species_evidence.tsv").is_file():
            _, messages = write_cv_species_evidence_figures(
                run_dir=output, species_evidence=_table(tables / "cv_species_evidence.tsv"),
                features=_table(tables / "cv_species_feature_evidence.tsv"),
                reference_expression=_table(tables / "cv_species_reference_expression.tsv"),
                ensemble_model_probs=ensemble, trait_name=trait, orthogroup_annotations=annotations,
                model_input_standardized=(
                    config.preprocess.expression.feature_scaling.method == "standard"
                ),
                parallel_workers=workers, workers=pool,
            )
            warnings.extend(messages)
    return warnings
