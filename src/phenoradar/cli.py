"""CLI entry points for PhenoRadar."""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import polars as pl
import typer

from phenoradar import RANDOM_SEED, __version__
from phenoradar.abstention import (
    ABSTENTION_COLUMNS,
    prediction_label_expr,
    write_abstention_artifacts,
)
from phenoradar.bundle import (
    BundleError,
    BundlePredictionContext,
    export_model_bundle,
    load_model_bundle,
    predict_with_bundle,
)
from phenoradar.candidate_evidence import (
    CandidateEvidenceArtifacts,
    build_candidate_evidence_artifacts,
)
from phenoradar.config import (
    AppConfig,
    ConfigConditionSet,
    ConfigError,
    ExecutionStage,
    PredictConfig,
    has_condition_dimensions,
    load_and_resolve_config,
    load_config_conditions,
    load_predict_config,
    write_resolved_config,
)
from phenoradar.config.schema import DEFAULT_FIGURE_FORMATS, FigureFormat
from phenoradar.cv import (
    CVError,
    RunExpressionCache,
    external_test_metrics,
    run_final_refit,
    run_outer_cv,
)
from phenoradar.cv_display import fold_group_labels
from phenoradar.expression_input_cache import (
    ExpressionCacheError,
    ExpressionSource,
    identify_source,
    source_signature,
)
from phenoradar.figure_runtime import FigureWorkers, use_figure_formats, use_figure_settings
from phenoradar.figures import (
    FigureError,
    figure_annotation_features,
    write_candidate_evidence_figures,
    write_cv_species_evidence_figures,
    write_predict_figures,
    write_run_figures,
)
from phenoradar.group_bootstrap import (
    GroupBootstrapArtifacts,
    GroupBootstrapError,
    run_oof_group_bootstrap,
)
from phenoradar.group_summary_outputs import (
    write_group_summary_artifacts as _write_group_summary_artifacts,
)
from phenoradar.metrics import (
    FIXED_PROBABILITY_THRESHOLD_NAME,
    binary_probability_metrics,
    evaluation_metric_contract,
    evaluation_metric_contract_rows,
)
from phenoradar.orthodb import OrthoDBDownloadError
from phenoradar.orthogroup_annotation import (
    OrthogroupAnnotationError,
    load_orthogroup_annotations,
)
from phenoradar.phylogenetic_imputation import (
    add_phylogenetic_evidence,
    background_phylogenetic_fit,
    interpret_unknown_predictions,
)
from phenoradar.predict_evidence import build_predict_evidence_artifacts
from phenoradar.provenance import (
    FINGERPRINT_SCHEMA_VERSION,
    ProvenanceError,
    bundle_payload_sha256,
    collect_input_files,
    dataset_fingerprint,
    experiment_fingerprint,
    input_hashes_by_role,
    phenoradar_build_snapshot,
    runtime_environment_snapshot,
    split_fingerprint,
)
from phenoradar.reporting import (
    AggregateScope,
    IncludeStage,
    OutputFormat,
    PrimaryMetric,
    ReportError,
    ReportOptions,
    generate_report,
)
from phenoradar.split import SplitArtifacts, SplitError, build_split_artifacts
from phenoradar.study import (
    StudyError,
    condition_run_is_complete,
    generate_study_report,
    load_condition_manifest,
    new_condition_manifest,
    prepare_condition_attempt,
    validate_resume_manifest,
    write_condition_manifest,
    write_config_differences,
)
from phenoradar.testdata import (
    BUNDLED_C4_TINY_SOURCE,
    TestDataError,
    fetch_c4_tiny_test_data,
    resolve_c4_tiny_base_url,
)
from phenoradar.timing import TimingRecorder, run_timing_summary
from phenoradar.tree_prediction import (
    TreePredictionError,
    write_predict_tree_prediction_artifacts,
    write_run_tree_prediction_artifacts,
)

app = typer.Typer(
    help="PhenoRadar: orthogroup TPM-based phenotype prediction CLI",
    context_settings={"help_option_names": ["-h", "--help"]},
)


LogVerbosity = Literal["quiet", "normal", "verbose"]
_ARTIFACT_PARALLEL_WORKER_CAP = 4
_EVALUATION_CONTRACT_VERSION = 1


def _build_run_fingerprint_metadata(
    *,
    config: AppConfig,
    split_manifest: pl.DataFrame,
    input_files: list[dict[str, Any]],
) -> dict[str, Any]:
    input_hashes = input_hashes_by_role(
        input_files,
        {
            "metadata": Path(config.dataset.metadata.path),
            "tpm": Path(config.dataset.orthogroup_tpm.path),
        },
    )
    dataset_sha256 = dataset_fingerprint(input_hashes)
    split_sha256 = split_fingerprint(split_manifest)
    evaluation_contract = {
        "evaluation_contract_version": _EVALUATION_CONTRACT_VERSION,
        "label_unit": "species",
        "trait_state_col": config.dataset.metadata.trait_state_col,
        "group_col": config.dataset.metadata.split_group_col,
        "metric_contract": evaluation_metric_contract(),
    }
    experiment_sha256 = experiment_fingerprint(
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        evaluation_contract=evaluation_contract,
    )
    return {
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "feature_mode": "expression",
        "input_sha256": input_hashes,
        "dataset_fingerprint": dataset_sha256,
        "split_fingerprint": split_sha256,
        "experiment_fingerprint": experiment_sha256,
        "evaluation_contract": evaluation_contract,
    }


def _artifact_parallel_workers(config: AppConfig | PredictConfig) -> int:
    runtime_n_jobs = int(getattr(config.runtime, "n_jobs", 1))
    return max(1, min(runtime_n_jobs, _ARTIFACT_PARALLEL_WORKER_CAP))


def _prepare_run_inputs(
    *,
    config_paths: list[Path],
    config: AppConfig,
    timing_recorder: TimingRecorder,
    split_artifacts_override: SplitArtifacts | None = None,
) -> tuple[list[dict[str, Any]], SplitArtifacts, ExpressionSource | None]:
    """Hash run inputs while independently constructing split artifacts."""

    tree_path = config.dataset.tree_path
    annotation_path = config.dataset.resolve_annotation_path()
    tpm_path = Path(config.dataset.orthogroup_tpm.path).resolve()
    provenance_paths = [
        *config_paths,
        Path(config.dataset.metadata.path),
        tpm_path,
        *([] if tree_path is None else [Path(tree_path)]),
        *([] if annotation_path is None else [annotation_path]),
    ]

    def _collect_provenance() -> tuple[list[dict[str, Any]], ExpressionSource | None]:
        started = timing_recorder.start()
        try:
            # Capture the file's identity on both sides of the provenance hash.
            # The cache can then reuse the hash and still reject input changes.
            signature = source_signature(tpm_path) if tpm_path.exists() else None
            files = collect_input_files(provenance_paths)
            record = next((row for row in files if row["path"] == str(tpm_path)), None)
            if record is None:
                return files, None
            if signature is None:
                raise ProvenanceError(f"Expression input appeared during provenance: {tpm_path}")
            return files, identify_source(
                Path(config.dataset.orthogroup_tpm.path), digest=record["sha256"],
                expected_signature=signature,
            )
        finally:
            timing_recorder.record_since(
                started,
                scope="run",
                stage="input_provenance",
            )

    def _build_splits() -> SplitArtifacts:
        started = timing_recorder.start()
        try:
            if split_artifacts_override is not None:
                return split_artifacts_override
            return build_split_artifacts(config)
        finally:
            timing_recorder.record_since(
                started,
                scope="run",
                stage="split_construction",
            )

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="phenoradar-input") as executor:
        provenance_future = executor.submit(_collect_provenance)
        split_future = executor.submit(_build_splits)
        input_files, cache_source = provenance_future.result()
        return input_files, split_future.result(), cache_source


def _feature_filter_funnel_stage_order(config: AppConfig) -> list[str]:
    stages = ["n_features_before"]
    if config.preprocess.expression.sparse_feature_filter.enabled:
        stages.append("n_features_after_sparse_feature_filter")
    if config.preprocess.expression.low_variance_filter.enabled:
        stages.append("n_features_after_low_variance")
    if config.preprocess.expression.ranked_feature_filter.method != "none":
        stages.append("n_features_after_ranked_feature_filter")
    if config.preprocess.expression.correlation_filter.enabled:
        stages.append("n_features_after_correlation")
    return stages


def _stage_tables_dir(run_dir: Path, stage: str) -> Path:
    tables_dir = run_dir / stage / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir


def _run_table_dirs(run_dir: Path) -> dict[str, Path]:
    table_dirs = {
        "split": run_dir / "split" / "tables",
        "cv": run_dir / "cv" / "tables",
        "external_test": run_dir / "external_test" / "tables",
        "inference": run_dir / "inference" / "tables",
        "model": run_dir / "model" / "tables",
        "summary": run_dir / "summary" / "tables",
        "runtime": run_dir / "runtime" / "tables",
    }
    for tables_dir in table_dirs.values():
        tables_dir.mkdir(parents=True, exist_ok=True)
    return table_dirs


ConfigPathsArg = Annotated[
    list[Path],
    typer.Option(
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="YAML config file.",
    ),
]
OptionalConfigPathsArg = Annotated[
    list[Path] | None,
    typer.Option(
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="YAML config file. If omitted, built-in defaults are used.",
    ),
]
ExecutionStageArg = Annotated[
    ExecutionStage | None,
    typer.Option(
        "--execution-stage",
        help="Execution stage override for run command.",
    ),
]
ModelBundleArg = Annotated[
    Path,
    typer.Option(
        "--model-bundle",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        help="Path to exported model bundle directory.",
    ),
]
ReportRunDirArg = Annotated[
    list[Path] | None,
    typer.Option(
        "--run-dir",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        help="Explicit run directory. Can be specified multiple times.",
    ),
]
ReportRunsRootArg = Annotated[
    Path | None,
    typer.Option(
        "--runs-root",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        help="Root directory to scan for run directories.",
    ),
]
VerboseArg = Annotated[
    bool,
    typer.Option(
        "--verbose",
        "-v",
        help="Emit detailed stage-level progress logs.",
    ),
]
QuietArg = Annotated[
    bool,
    typer.Option(
        "--quiet",
        "-q",
        help="Suppress progress logs and print only final summaries/warnings.",
    ),
]
ResumeStudyArg = Annotated[
    Path | None,
    typer.Option(
        "--resume",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        writable=True,
        help="Resume a multi-condition study directory.",
    ),
]


def _version_callback(value: bool) -> None:
    if not value:
        return
    typer.echo(f"phenoradar {__version__}")
    raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    """PhenoRadar CLI root options."""


def _build_run_dir(prefix: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    shortid = uuid4().hex[:8]
    run_dir = Path("runs") / f"{timestamp}_{prefix}_{shortid}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _build_report_dir() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    shortid = uuid4().hex[:8]
    return Path("reports") / f"{timestamp}_report_{shortid}"


def _write_metadata(run_dir: Path, payload: dict[str, Any]) -> None:
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _utc_iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _resolve_log_verbosity(*, verbose: bool, quiet: bool) -> LogVerbosity:
    if verbose and quiet:
        raise typer.BadParameter("`--verbose` and `--quiet` cannot be used together.")
    if verbose:
        return "verbose"
    if quiet:
        return "quiet"
    return "normal"


def _should_emit_progress(log_verbosity: LogVerbosity, *, detail: bool) -> bool:
    if log_verbosity == "quiet":
        return False
    return not (log_verbosity == "normal" and detail)


def _progress_log(
    command: str,
    message: str,
    *,
    start_time: datetime | None = None,
    log_verbosity: LogVerbosity = "normal",
    detail: bool = False,
) -> None:
    if not _should_emit_progress(log_verbosity, detail=detail):
        return
    now = datetime.now(UTC)
    log_line = f"[{_utc_iso(now)}] [{command}] {message}"
    if start_time is not None:
        elapsed_sec = (now - start_time).total_seconds()
        log_line += f" (elapsed={elapsed_sec:.1f}s)"
    typer.echo(log_line)


def _warning_log(command: str, message: str, *, start_time: datetime | None = None) -> None:
    now = datetime.now(UTC)
    log_line = f"[{_utc_iso(now)}] [{command}] WARNING: {message}"
    if start_time is not None:
        elapsed_sec = (now - start_time).total_seconds()
        log_line += f" (elapsed={elapsed_sec:.1f}s)"
    typer.echo(log_line)


def _emit_warning_summary(
    command: str,
    warnings: list[str],
    *,
    metadata_path: Path,
    start_time: datetime | None = None,
    max_items: int = 5,
) -> None:
    count = len(warnings)
    if count == 0:
        return
    _warning_log(
        command,
        f"Recorded {count} warning(s). See {metadata_path} for the full list.",
        start_time=start_time,
    )
    for index, warning in enumerate(warnings[:max_items], start=1):
        _warning_log(command, f"{index}/{count}: {warning}", start_time=start_time)
    if count > max_items:
        _warning_log(
            command,
            f"... and {count - max_items} more warning(s).",
            start_time=start_time,
        )


def _extract_macro_metric(metrics_cv: pl.DataFrame, metric: str) -> float | None:
    values = (
        metrics_cv.filter(
            (pl.col("aggregate_scope") == "macro")
            & (pl.col("fold_id") == "NA")
            & (pl.col("metric") == metric)
        )
        .select("metric_value")
        .to_series()
        .to_list()
    )
    if len(values) != 1:
        return None
    value = values[0]
    if not isinstance(value, (int, float)):
        return None
    metric_value = float(value)
    if metric_value != metric_value:
        return None
    return metric_value


def _emit_run_metric_summary(
    metrics_cv: pl.DataFrame,
    *,
    start_time: datetime,
    log_verbosity: LogVerbosity,
) -> None:
    metric_names = ("mcc", "balanced_accuracy", "roc_auc", "pr_auc", "brier", "log_loss")
    parts: list[str] = []
    for metric_name in metric_names:
        metric_value = _extract_macro_metric(metrics_cv, metric_name)
        if metric_value is not None:
            parts.append(f"{metric_name}={metric_value:.4f}")
    if parts:
        _progress_log(
            "run",
            f"CV metric summary (macro): {', '.join(parts)}.",
            start_time=start_time,
            log_verbosity=log_verbosity,
        )


def _emit_predict_summary(
    pred_predict: pl.DataFrame,
    *,
    start_time: datetime,
    log_verbosity: LogVerbosity,
) -> None:
    n_species = pred_predict.height
    n_positive = None
    if "pred_label_fixed_threshold" in pred_predict.columns:
        n_positive = int(pred_predict.filter(prediction_label_expr(pred_predict) == 1).height)
    message = f"Prediction summary (n_species={n_species}"
    if n_positive is not None:
        message += f", n_pred_positive={n_positive}"
    if "decision_status" in pred_predict.columns:
        n_abstained = pred_predict.filter(pl.col("decision_status") == "abstained").height
        message += f", n_abstained={n_abstained}"
    message += ")."
    _progress_log("predict", message, start_time=start_time, log_verbosity=log_verbosity)


def _emit_report_summary(
    *,
    output_dir: Path,
    start_time: datetime,
    log_verbosity: LogVerbosity,
) -> None:
    manifest_path = output_dir / "report_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except json.JSONDecodeError:
        return
    if not isinstance(manifest, dict):
        return
    included = manifest.get("included_runs")
    ranked = manifest.get("ranked_run_count")
    included_count = len(included) if isinstance(included, list) else None
    ranked_count = int(ranked) if isinstance(ranked, int) else None
    parts: list[str] = []
    if included_count is not None:
        parts.append(f"included_runs={included_count}")
    if ranked_count is not None:
        parts.append(f"ranked_runs={ranked_count}")
    if parts:
        _progress_log(
            "report",
            f"Report summary ({', '.join(parts)}).",
            start_time=start_time,
            log_verbosity=log_verbosity,
        )


def _emit_report_warning_summary(
    *,
    output_dir: Path,
    start_time: datetime,
    max_types: int = 8,
) -> None:
    warning_path = output_dir / "report_warnings.tsv"
    if not warning_path.exists():
        return
    try:
        warning_rows = pl.read_csv(warning_path, separator="\t")
    except Exception as exc:  # noqa: BLE001
        _warning_log(
            "report",
            f"Failed to read report warnings from {warning_path}: {exc}",
            start_time=start_time,
        )
        return
    count = warning_rows.height
    if count == 0:
        return
    _warning_log(
        "report",
        f"Recorded {count} warning row(s). See {warning_path} for the full list.",
        start_time=start_time,
    )
    if "warning_type" not in warning_rows.columns:
        _warning_log(
            "report",
            "report_warnings.tsv does not contain warning_type; skipped type summary.",
            start_time=start_time,
        )
        return

    if "run_id" in warning_rows.columns:
        type_counts = warning_rows.group_by("warning_type").agg(
            pl.len().alias("row_count"),
            pl.col("run_id").n_unique().alias("run_count"),
        )
    else:
        type_counts = warning_rows.group_by("warning_type").agg(pl.len().alias("row_count"))

    type_counts = type_counts.sort(["row_count", "warning_type"], descending=[True, False])
    type_total = type_counts.height
    _warning_log(
        "report",
        f"Warning type summary ({type_total} type(s)).",
        start_time=start_time,
    )
    for index, row in enumerate(type_counts.iter_rows(named=True), start=1):
        if index > max_types:
            break
        warning_type = str(row.get("warning_type", "warning"))
        row_count = int(row.get("row_count", 0))
        if "run_count" in row:
            run_count = int(row["run_count"])
            _warning_log(
                "report",
                f"{index}/{type_total}: type={warning_type}, rows={row_count}, runs={run_count}",
                start_time=start_time,
            )
        else:
            _warning_log(
                "report",
                f"{index}/{type_total}: type={warning_type}, rows={row_count}",
                start_time=start_time,
            )
    if type_total > max_types:
        _warning_log(
            "report",
            f"... and {type_total - max_types} more warning type(s).",
            start_time=start_time,
        )


def _normalize_config_paths(config: Sequence[Path] | None) -> list[Path]:
    config_paths = [] if config is None else list(config)
    if len(config_paths) > 1:
        raise typer.BadParameter("`--config` / `-c` can be specified at most once.")
    return config_paths


def _threshold_lookup(thresholds: pl.DataFrame) -> dict[str, float]:
    required = {"threshold_name", "threshold_value"}
    if not required.issubset(thresholds.columns):
        raise typer.BadParameter("thresholds table does not contain required columns")

    values: dict[str, float] = {}
    for row in thresholds.iter_rows(named=True):
        name = str(row["threshold_name"])
        raw_value = row["threshold_value"]
        if raw_value is None:
            continue
        values[name] = float(raw_value)
    for required_name in (FIXED_PROBABILITY_THRESHOLD_NAME,):
        if required_name not in values:
            raise typer.BadParameter(f"{required_name} was not found in thresholds table")
    return values


def _append_classification_summary_rows(
    rows: list[dict[str, str | float | int | None]],
    *,
    pool: str,
    fold_id: str,
    label: pl.Series,
    prob: pl.Series,
    thresholds: dict[str, float],
) -> None:
    if label.len() != prob.len():
        raise typer.BadParameter("Prediction summary received mismatched label/prob lengths")
    if label.len() == 0:
        return

    labels = label.cast(pl.Int8, strict=True)
    probs = prob.cast(pl.Float64, strict=True)
    n_total = int(labels.len())
    n_positive = int(labels.sum())

    for threshold_name, threshold_value in sorted(thresholds.items()):
        pred = (probs >= threshold_value).cast(pl.Int8)
        tp = int(((pred == 1) & (labels == 1)).sum())
        tn = int(((pred == 0) & (labels == 0)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        n_pred_positive = int(tp + fp)
        n_correct = int(tp + tn)

        accuracy = float(n_correct / n_total)
        precision: float | None = None
        if n_pred_positive > 0:
            precision = float(tp / n_pred_positive)
        recall: float | None = None
        if n_positive > 0:
            recall = float(tp / n_positive)
        f1: float | None = None
        if precision is not None and recall is not None and (precision + recall) > 0.0:
            f1 = float(2.0 * precision * recall / (precision + recall))
        performance = binary_probability_metrics(
            labels.to_numpy(), probs.to_numpy(), threshold=threshold_value,
        )
        rows.append(
            {
                "pool": pool,
                "fold_id": fold_id,
                "threshold_name": threshold_name,
                "threshold_value": float(threshold_value),
                "n_total": n_total,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                **{name: value if isfinite(value) else None
                   for name, value in performance.items()},
            }
        )


def _classification_summary(
    *,
    oof_predictions: pl.DataFrame,
    thresholds: pl.DataFrame,
    pred_external_test: pl.DataFrame | None,
) -> pl.DataFrame:
    required_oof = {"fold_id", "label", "prob"}
    if not required_oof.issubset(oof_predictions.columns):
        raise typer.BadParameter(
            "prediction_cv.tsv schema is invalid for classification_summary.tsv"
        )

    threshold_values = _threshold_lookup(thresholds)
    rows: list[dict[str, str | float | int | None]] = []

    # Validation pooled summary from out-of-fold predictions.
    _append_classification_summary_rows(
        rows,
        pool="validation_oof",
        fold_id="NA",
        label=oof_predictions.get_column("label"),
        prob=oof_predictions.get_column("prob"),
        thresholds=threshold_values,
    )

    # Validation per-fold summary.
    fold_values = oof_predictions.select("fold_id").unique().to_series().to_list()

    def _fold_sort_key(value: str) -> tuple[int, str]:
        text = str(value)
        try:
            return (0, f"{int(text):010d}")
        except ValueError:
            return (1, text)

    for fold_id in sorted((str(v) for v in fold_values), key=_fold_sort_key):
        fold_df = oof_predictions.filter(pl.col("fold_id") == fold_id)
        _append_classification_summary_rows(
            rows,
            pool="validation_oof",
            fold_id=fold_id,
            label=fold_df.get_column("label"),
            prob=fold_df.get_column("prob"),
            thresholds=threshold_values,
        )

    # External test pooled summary (full_run only).
    if pred_external_test is not None:
        required_external_pred = {"prob", "true_label"}
        if not required_external_pred.issubset(pred_external_test.columns):
            raise typer.BadParameter(
                "prediction_external_test.tsv schema is invalid for classification_summary.tsv"
            )
        missing_label_count = pred_external_test.filter(pl.col("true_label").is_null()).height
        if missing_label_count > 0:
            raise typer.BadParameter(
                "prediction_external_test.tsv contains species with missing external_test labels"
            )
        _append_classification_summary_rows(
            rows,
            pool="external_test",
            fold_id="NA",
            label=pred_external_test.get_column("true_label"),
            prob=pred_external_test.get_column("prob"),
            thresholds=threshold_values,
        )

    if not rows:
        return pl.DataFrame(
            schema={
                "pool": pl.String,
                "fold_id": pl.String,
                "threshold_name": pl.String,
                "threshold_value": pl.Float64,
                "n_total": pl.Int64,
                "tp": pl.Int64,
                "fp": pl.Int64,
                "tn": pl.Int64,
                "fn": pl.Int64,
                "accuracy": pl.Float64,
                "precision": pl.Float64,
                "recall": pl.Float64,
                "f1": pl.Float64,
                "mcc": pl.Float64,
                "balanced_accuracy": pl.Float64,
                "roc_auc": pl.Float64,
                "pr_auc": pl.Float64,
                "brier": pl.Float64,
                "log_loss": pl.Float64,
            }
        )

    return pl.DataFrame(rows).sort(["pool", "fold_id", "threshold_name"])


def _run_single(
    config: ConfigPathsArg,
    execution_stage: ExecutionStageArg = None,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
    *,
    resolved_override: AppConfig | None = None,
    split_artifacts_override: SplitArtifacts | None = None,
    run_dir_override: Path | None = None,
    study_context: dict[str, Any] | None = None,
    study_expression_cache: RunExpressionCache | None = None,
) -> Path:
    """Run training/evaluation pipeline."""
    start_time = datetime.now(UTC)
    timing_recorder = TimingRecorder()
    run_total_started = timing_recorder.start()
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)
    config_paths = _normalize_config_paths(config)

    def _log(message: str, *, detail: bool = False) -> None:
        _progress_log(
            "run",
            message,
            start_time=start_time,
            log_verbosity=log_verbosity,
            detail=detail,
        )

    _log("Start training/evaluation pipeline.")
    _log("Load and resolve configuration.")
    config_started = timing_recorder.start()
    if resolved_override is None:
        try:
            resolved = load_and_resolve_config(
                config_paths,
                execution_stage_override=execution_stage,
                allow_empty=False,
                require_split_group_col=True,
            )
        except ConfigError as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        resolved = resolved_override
    timing_recorder.record_since(
        config_started,
        scope="run",
        stage="config_resolution",
    )
    _log(f"Configuration resolved (execution_stage={resolved.runtime.execution_stage}).")

    atlas_enabled = resolved.report.cell_type_expression.enabled
    if atlas_enabled:
        from phenoradar.cell_type_expression import validate_atlas_inputs

        atlas_config = resolved.report.cell_type_expression.atlas
        assert atlas_config is not None
        try:
            validate_atlas_inputs(atlas_config)
        except FigureError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if resolved.feature_mode in {"amino_acid", "combined"}:
        from phenoradar.amino_acid import AlignmentError
        from phenoradar.amino_acid_run import run_amino_acid

        try:
            destination = run_dir_override or _build_run_dir("run")
            result = run_amino_acid(
                resolved, destination, split_override=split_artifacts_override,
                study_context=study_context, progress=_log,
            )
        except (
            AlignmentError, CVError, FigureError, OrthoDBDownloadError, SplitError, OSError,
        ) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(f"Wrote {resolved.feature_mode} run artifacts at {result}")
        return result

    tree_path = resolved.dataset.tree_path
    try:
        annotation_path = resolved.dataset.resolve_annotation_path(progress=_log)
    except OrthoDBDownloadError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _log("Collect input file identities and build split artifacts.")
    try:
        input_files, split_artifacts, expression_source = _prepare_run_inputs(
            config_paths=config_paths,
            config=resolved,
            timing_recorder=timing_recorder,
            split_artifacts_override=split_artifacts_override,
        )
    except (
        ExpressionCacheError, OrthoDBDownloadError, OSError, ProvenanceError, SplitError,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
    fold_count = getattr(split_artifacts, "fold_count", "unknown")
    excluded_rows = getattr(split_artifacts, "expression_rows_excluded", "unknown")
    _log(
        "Split artifacts ready "
        f"(fold_count={fold_count}, excluded_expression_rows={excluded_rows})."
    )
    single_label_validation_folds = split_artifacts.fold_diagnostics.filter(
        ~pl.col("two_class_validation_metrics_defined")
    ).height
    single_label_validation_groups = split_artifacts.fold_validation_groups.filter(
        pl.col("validation_label_profile") != "both"
    ).height
    _log(
        "Split diagnostics ready "
        f"(single_label_validation_folds={single_label_validation_folds}, "
        f"single_label_validation_groups={single_label_validation_groups})."
    )
    fingerprint_started = timing_recorder.start()
    try:
        fingerprint_metadata = _build_run_fingerprint_metadata(
            config=resolved,
            split_manifest=split_artifacts.split_manifest,
            input_files=input_files,
        )
    except ProvenanceError as exc:
        raise typer.BadParameter(str(exc)) from exc
    timing_recorder.record_since(
        fingerprint_started,
        scope="run",
        stage="fingerprint_generation",
    )

    candidate_evidence_artifacts: CandidateEvidenceArtifacts | None = None
    external_species_evidence: CandidateEvidenceArtifacts | None = None
    phylogenetic_artifacts = None
    with ExitStack() as background:
        expression_cache = study_expression_cache
        if expression_cache is None:
            expression_cache = background.enter_context(
                RunExpressionCache(cache_directory=Path("runs/.phenoradar_cache/expression"))
            )
        expression_cache.use_source(expression_source)
        if resolved.runtime.execution_stage == "full_run":
            _log("Prepare shared expression input for CV and final refit.")
            input_started = timing_recorder.start()
            try:
                expression_cache.prepare(
                    resolved, split_artifacts.split_manifest, timing_recorder
                )
                expression_cache.validate_input_identity(input_files)
            except CVError as exc:
                raise typer.BadParameter(str(exc)) from exc
            timing_recorder.record_since(
                input_started, scope="run", stage="expression_preparation"
            )
        phylogenetic_fit = background.enter_context(background_phylogenetic_fit(
            resolved, split_artifacts.split_manifest,
            run_root=run_dir_override.parent if run_dir_override is not None else Path("runs"),
            timing_recorder=timing_recorder,
        ))
        training_config = resolved
        if phylogenetic_fit is not None:
            _log("Run phylogenetic imputation alongside model fitting.")
            training_config = resolved.model_copy()
            if not phylogenetic_fit.done():
                training_config._worker_limit = resolved.runtime.n_jobs - 1
        _log("Run outer cross-validation.")

        def _outer_cv_progress(message: str) -> None:
            _log(message, detail=message.startswith("Outer CV fold stage"))

        outer_cv_started = timing_recorder.start()
        try:
            cv_artifacts = run_outer_cv(
                training_config,
                split_artifacts.split_manifest,
                progress_callback=_outer_cv_progress,
                timing_recorder=timing_recorder,
                expression_cache=expression_cache,
            )
            expression_cache.validate_input_identity(input_files)
        except CVError as exc:
            raise typer.BadParameter(str(exc)) from exc
        timing_recorder.record_since(
            outer_cv_started,
            scope="run",
            stage="outer_cv",
        )
        _log("Outer cross-validation completed.")

        _emit_run_metric_summary(
            cv_artifacts.metrics_cv,
            start_time=start_time,
            log_verbosity=log_verbosity,
        )

        warnings = list(cv_artifacts.warnings)
        group_bootstrap_artifacts: GroupBootstrapArtifacts | None = None
        group_bootstrap_config = resolved.report.group_bootstrap
        if group_bootstrap_config.enabled:
            _log(
                "Run OOF group bootstrap "
                f"(group_col={resolved.dataset.metadata.split_group_col}, "
                f"n_resamples={group_bootstrap_config.n_resamples})."
            )
            group_bootstrap_started = timing_recorder.start()
            try:
                group_bootstrap_artifacts = run_oof_group_bootstrap(
                    oof_predictions=cv_artifacts.oof_predictions,
                    split_manifest=split_artifacts.split_manifest,
                    group_col=resolved.dataset.metadata.split_group_col,
                    n_resamples=int(group_bootstrap_config.n_resamples),
                    confidence_level=float(group_bootstrap_config.confidence_level),
                    runtime_seed=RANDOM_SEED,
                )
            except GroupBootstrapError as exc:
                raise typer.BadParameter(str(exc)) from exc
            timing_recorder.record_since(
                group_bootstrap_started,
                scope="run",
                stage="group_bootstrap",
            )
            warnings.extend(group_bootstrap_artifacts.warnings)
            _log(
                "OOF group bootstrap completed "
                f"(n_groups={group_bootstrap_artifacts.n_groups}, "
                f"seed={group_bootstrap_artifacts.seed})."
            )
        else:
            _log("Skip OOF group bootstrap (report.group_bootstrap.enabled=false).")

        status = "cv_completed"
        final_refit_artifacts = None
        if resolved.runtime.execution_stage == "full_run":
            _log("Run final refit stage.")
            if phylogenetic_fit is not None and phylogenetic_fit.done():
                training_config._worker_limit = None
            final_refit_started = timing_recorder.start()
            try:
                final_refit_artifacts = run_final_refit(
                    config=training_config,
                    split_manifest=split_artifacts.split_manifest,
                    timing_recorder=timing_recorder,
                    expression_cache=expression_cache,
                )
            except CVError as exc:
                raise typer.BadParameter(str(exc)) from exc
            timing_recorder.record_since(
                final_refit_started,
                scope="run",
                stage="final_refit",
            )
            warnings.extend(final_refit_artifacts.warnings)
            status = "full_run_completed"
            _log("Final refit completed.")
            inference_predictions_by_fold = getattr(
                cv_artifacts, "inference_predictions_by_fold", None
            )
            try:
                with timing_recorder.measure(scope="artifacts", stage="candidate_evidence"):
                    candidate_evidence_artifacts = build_candidate_evidence_artifacts(
                        config=resolved,
                        split_manifest=split_artifacts.split_manifest,
                        final_refit=final_refit_artifacts,
                        cross_fold_predictions=(
                            inference_predictions_by_fold
                            if isinstance(inference_predictions_by_fold, pl.DataFrame)
                            else None
                        ),
                        top_features=resolved.report.figures.top_features,
                        include_model_reference=True,
                        expression_builder=expression_cache.prepared_builder,
                    )
                    if not final_refit_artifacts.pred_external_test.is_empty():
                        external_species_evidence = build_candidate_evidence_artifacts(
                            config=training_config,
                            split_manifest=split_artifacts.split_manifest,
                            final_refit=final_refit_artifacts,
                            cross_fold_predictions=None,
                            top_features=resolved.report.figures.top_features,
                            expression_builder=expression_cache.prepared_builder,
                            stage="external_test",
                            external_predictors=getattr(cv_artifacts, "external_predictors", None),
                        )
            except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                raise typer.BadParameter(str(exc)) from exc
        else:
            _log("Skip final refit stage (execution_stage=cv_only).")

        _log("Create run directory and write core tabular artifacts.")
        artifact_writing_started = timing_recorder.start()
        if run_dir_override is None:
            run_dir = _build_run_dir("run")
        else:
            run_dir = run_dir_override
            run_dir.mkdir(parents=True, exist_ok=False)
        if phylogenetic_fit is not None and final_refit_artifacts is not None:
            try:
                with timing_recorder.measure(scope="inference", stage="phylogenetic_imputation"):
                    phylogenetic_artifacts = interpret_unknown_predictions(
                        resolved, predictions=final_refit_artifacts.pred_inference, run_dir=run_dir,
                        external_test_predictions=final_refit_artifacts.pred_external_test,
                        background_fit=phylogenetic_fit,
                        fold_predictions=inference_predictions_by_fold,
                    )
            except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                raise typer.BadParameter(str(exc)) from exc
    table_dirs = _run_table_dirs(run_dir)
    split_tables_dir = table_dirs["split"]
    cv_tables_dir = table_dirs["cv"]
    external_test_tables_dir = table_dirs["external_test"]
    inference_tables_dir = table_dirs["inference"]
    model_tables_dir = table_dirs["model"]
    summary_tables_dir = table_dirs["summary"]
    runtime_tables_dir = table_dirs["runtime"]
    write_resolved_config(resolved, run_dir / "resolved_config.yml")
    split_artifacts.split_manifest.write_csv(
        split_tables_dir / "split_manifest.tsv", separator="\t"
    )
    split_artifacts.fold_validation_groups.write_csv(
        split_tables_dir / "fold_validation_groups.tsv", separator="\t"
    )
    split_artifacts.fold_diagnostics.write_csv(
        split_tables_dir / "fold_diagnostics.tsv", separator="\t"
    )
    cv_artifacts.metrics_cv.write_csv(
        cv_tables_dir / "metrics_cv.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    cv_artifacts.loss_by_split_cv.write_csv(
        cv_tables_dir / "loss_by_split_cv.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    if group_bootstrap_artifacts is not None:
        group_bootstrap_artifacts.summary.write_csv(
            cv_tables_dir / "group_bootstrap_metrics.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        group_bootstrap_artifacts.replicates.write_csv(
            cv_tables_dir / "group_bootstrap_replicates.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    cv_artifacts.thresholds.write_csv(
        model_tables_dir / "thresholds.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    pl.DataFrame(evaluation_metric_contract_rows()).sort("metric_name").write_csv(
        model_tables_dir / "evaluation_contract.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    cv_artifacts.feature_importance.write_csv(
        cv_tables_dir / "feature_importance.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    cv_artifacts.feature_importance_by_fold.write_csv(
        cv_tables_dir / "feature_importance_by_fold.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    cv_artifacts.coefficients.write_csv(
        cv_tables_dir / "coefficients.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    cv_artifacts.coefficients_by_fold.write_csv(
        cv_tables_dir / "coefficients_by_fold.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    cv_artifacts.feature_stability_by_feature.write_csv(
        cv_tables_dir / "feature_stability_by_feature.tsv",
        separator="\t",
        float_precision=12,
        null_value="NA",
    )
    cv_artifacts.feature_stability_by_fold_pair.write_csv(
        cv_tables_dir / "feature_stability_by_fold_pair.tsv",
        separator="\t",
        float_precision=12,
        null_value="NA",
    )
    cv_artifacts.feature_stability_summary.write_csv(
        cv_tables_dir / "feature_stability_summary.tsv",
        separator="\t",
        float_precision=12,
        null_value="NA",
    )
    cv_artifacts.oof_predictions.write_csv(
        cv_tables_dir / "prediction_cv.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    write_abstention_artifacts(cv_artifacts.oof_predictions, cv_tables_dir)
    cv_species_evidence = getattr(cv_artifacts, "cv_species_evidence", None)
    cv_species_feature_evidence = getattr(
        cv_artifacts, "cv_species_feature_evidence", None
    )
    cv_species_reference_expression = getattr(
        cv_artifacts, "cv_species_reference_expression", None
    )
    if (
        isinstance(cv_species_evidence, pl.DataFrame)
        and isinstance(cv_species_feature_evidence, pl.DataFrame)
        and isinstance(cv_species_reference_expression, pl.DataFrame)
        and cv_species_feature_evidence.height > 0
    ):
        cv_species_evidence.write_csv(
            cv_tables_dir / "cv_species_evidence.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        cv_species_feature_evidence.write_csv(
            cv_tables_dir / "cv_species_feature_evidence.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        cv_species_reference_expression.write_csv(
            cv_tables_dir / "cv_species_reference_expression.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    if cv_artifacts.ensemble_model_probs is not None:
        cv_artifacts.ensemble_model_probs.write_csv(
            cv_tables_dir / "ensemble_model_probs.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    if cv_artifacts.model_selection_trials is not None:
        cv_artifacts.model_selection_trials.write_csv(
            cv_tables_dir / "model_selection_trials.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    if cv_artifacts.model_selection_trials_summary is not None:
        cv_artifacts.model_selection_trials_summary.write_csv(
            cv_tables_dir / "model_selection_trials_summary.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
    bundle_export_result = None
    selected_tables: list[pl.DataFrame] = []
    if cv_artifacts.model_selection_selected is not None:
        selected_tables.append(cv_artifacts.model_selection_selected)
    if final_refit_artifacts is not None:
        write_abstention_artifacts(
            final_refit_artifacts.pred_external_test, external_test_tables_dir
        )
        write_abstention_artifacts(final_refit_artifacts.pred_inference, inference_tables_dir)
        final_refit_artifacts.pred_external_test.write_csv(
            external_test_tables_dir / "prediction_external_test.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        external_test_metrics(final_refit_artifacts.pred_external_test).write_csv(
            external_test_tables_dir / "metrics_external_test.tsv",
            separator="\t", float_precision=8, null_value="NA",
        )
        final_refit_artifacts.pred_inference.write_csv(
            inference_tables_dir / "prediction_inference.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        inference_predictions_by_fold = getattr(cv_artifacts, "inference_predictions_by_fold", None)
        if isinstance(inference_predictions_by_fold, pl.DataFrame):
            inference_predictions_by_fold.write_csv(
                inference_tables_dir / "prediction_inference_by_fold.tsv",
                separator="\t",
                float_precision=8,
                null_value="NA",
            )
        if phylogenetic_artifacts is None:
            try:
                with timing_recorder.measure(scope="inference", stage="phylogenetic_imputation"):
                    phylogenetic_artifacts = interpret_unknown_predictions(
                        resolved, predictions=final_refit_artifacts.pred_inference, run_dir=run_dir,
                        external_test_predictions=final_refit_artifacts.pred_external_test,
                        fold_predictions=inference_predictions_by_fold,
                    )
            except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                raise typer.BadParameter(str(exc)) from exc
        warnings.extend(phylogenetic_artifacts.warnings)
        assert candidate_evidence_artifacts is not None
        candidate_evidence_artifacts = replace(
            candidate_evidence_artifacts, candidates=add_phylogenetic_evidence(
                candidate_evidence_artifacts.candidates, phylogenetic_artifacts,
            ),
        )
        for evidence_artifacts, tables_dir in [
            (candidate_evidence_artifacts, inference_tables_dir),
            (external_species_evidence, external_test_tables_dir),
        ]:
            if evidence_artifacts is None:
                continue
            warnings.extend(evidence_artifacts.warnings)
            if evidence_artifacts is external_species_evidence:
                evidence_tables = [
                    (evidence_artifacts.candidates, "species_evidence.tsv"),
                    (evidence_artifacts.features, "species_feature_evidence.tsv"),
                    (evidence_artifacts.reference_expression, "species_reference_expression.tsv"),
                    (evidence_artifacts.cross_fold_predictions, "species_model_probabilities.tsv"),
                ]
            else:
                evidence_tables = [
                    (evidence_artifacts.candidates, "candidate_evidence_candidates.tsv"),
                    (evidence_artifacts.features, "candidate_feature_evidence.tsv"),
                    (
                        evidence_artifacts.reference_expression,
                        "candidate_reference_expression.tsv",
                    ),
                ]
            for evidence_table, name in evidence_tables:
                if not evidence_table.is_empty():
                    evidence_table.write_csv(
                        tables_dir / name, separator="\t", float_precision=8, null_value="NA",
                    )
        final_refit_artifacts.loss_by_split_final_refit.write_csv(
            external_test_tables_dir / "loss_by_split_final_refit.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )
        final_refit_table_specs = (
            ("feature_importance", "final_refit_feature_importance.tsv"),
            ("feature_importance_by_model", "final_refit_feature_importance_by_model.tsv"),
            ("coefficients", "final_refit_coefficients.tsv"),
            ("coefficients_by_model", "final_refit_coefficients_by_model.tsv"),
            ("model_selection_trials", "final_refit_model_selection_trials.tsv"),
            (
                "model_selection_trials_summary",
                "final_refit_model_selection_trials_summary.tsv",
            ),
        )
        for attribute_name, table_name in final_refit_table_specs:
            table = getattr(final_refit_artifacts, attribute_name, None)
            if isinstance(table, pl.DataFrame):
                table.write_csv(
                    model_tables_dir / table_name,
                    separator="\t",
                    float_precision=8,
                    null_value="NA",
                )
        if final_refit_artifacts.model_selection_selected is not None:
            selected_tables.append(final_refit_artifacts.model_selection_selected)
        _log("Export model bundle.")
        try:
            annotation_started = timing_recorder.start()
            bundle_annotations = load_orthogroup_annotations(
                annotation_path,
                feature_names=candidate_evidence_artifacts.reference_expression["feature"],
            )
            timing_recorder.record_since(
                annotation_started, scope="artifacts", stage="annotation_load"
            )
            bundle_started = timing_recorder.start()
            bundle_export_result = export_model_bundle(
                run_dir=run_dir,
                resolved_config_path=run_dir / "resolved_config.yml",
                config=resolved,
                final_refit_artifacts=final_refit_artifacts,
                thresholds=cv_artifacts.thresholds,
                reference_expression=candidate_evidence_artifacts.reference_expression,
                orthogroup_annotations=bundle_annotations,
            )
            timing_recorder.record_since(
                bundle_started, scope="artifacts", stage="model_bundle_export"
            )
        except (BundleError, OrthogroupAnnotationError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        _log(f"Model bundle exported: {bundle_export_result.bundle_dir}.")
    model_selection_selected_table: pl.DataFrame | None = None
    if selected_tables:
        model_selection_selected_table = pl.concat(selected_tables, how="vertical_relaxed").sort(
            ["selection_scope", "fold_id", "sample_set_id", "rank", "candidate_index"]
        )
        model_selection_selected_table.write_csv(
            model_tables_dir / "model_selection_selected.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    training_group_subset_tables: list[pl.DataFrame] = []
    cv_training_group_subsets = getattr(cv_artifacts, "training_group_subsets", None)
    if isinstance(cv_training_group_subsets, pl.DataFrame):
        training_group_subset_tables.append(cv_training_group_subsets)
    final_training_group_subsets = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "training_group_subsets", None)
    )
    if isinstance(final_training_group_subsets, pl.DataFrame):
        training_group_subset_tables.append(final_training_group_subsets)
    if training_group_subset_tables:
        pl.concat(training_group_subset_tables, how="vertical").sort(
            ["scope", "fold_id", "group_rank", "group_id"]
        ).write_csv(
            model_tables_dir / "training_group_subsets.tsv",
            separator="\t",
            null_value="NA",
        )

    feature_filter_counts_tables: list[pl.DataFrame] = []
    cv_feature_filter_counts = getattr(cv_artifacts, "feature_filter_counts", None)
    if isinstance(cv_feature_filter_counts, pl.DataFrame):
        feature_filter_counts_tables.append(cv_feature_filter_counts)
    final_feature_filter_counts = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "feature_filter_counts", None)
    )
    if isinstance(final_feature_filter_counts, pl.DataFrame):
        feature_filter_counts_tables.append(final_feature_filter_counts)
    feature_filter_counts_table: pl.DataFrame | None = None
    if feature_filter_counts_tables:
        feature_filter_counts_table = pl.concat(
            feature_filter_counts_tables, how="vertical_relaxed"
        ).sort(["scope", "fold_id", "sample_set_id"])
        feature_filter_counts_table.write_csv(
            model_tables_dir / "feature_filter_counts.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    feature_filter_summary_tables: list[pl.DataFrame] = []
    cv_feature_filter_summary = getattr(cv_artifacts, "feature_filter_counts_summary", None)
    if isinstance(cv_feature_filter_summary, pl.DataFrame):
        feature_filter_summary_tables.append(cv_feature_filter_summary)
    final_feature_filter_summary = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "feature_filter_counts_summary", None)
    )
    if isinstance(final_feature_filter_summary, pl.DataFrame):
        feature_filter_summary_tables.append(final_feature_filter_summary)
    feature_filter_counts_summary_table: pl.DataFrame | None = None
    if feature_filter_summary_tables:
        feature_filter_counts_summary_table = pl.concat(
            feature_filter_summary_tables, how="vertical_relaxed"
        ).sort(["scope", "stage"])
        feature_filter_counts_summary_table.write_csv(
            model_tables_dir / "feature_filter_counts_summary.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    ranked_feature_score_tables: list[pl.DataFrame] = []
    cv_ranked_feature_scores = getattr(cv_artifacts, "ranked_feature_scores", None)
    if isinstance(cv_ranked_feature_scores, pl.DataFrame):
        ranked_feature_score_tables.append(cv_ranked_feature_scores)
    final_ranked_feature_scores = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "ranked_feature_scores", None)
    )
    if isinstance(final_ranked_feature_scores, pl.DataFrame):
        ranked_feature_score_tables.append(final_ranked_feature_scores)
    if ranked_feature_score_tables:
        pl.concat(ranked_feature_score_tables, how="vertical_relaxed").sort(
            ["scope", "fold_id", "sample_set_id", "rank", "feature"],
            nulls_last=True,
        ).write_csv(
            model_tables_dir / "ranked_feature_scores.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    retained_features_tables: list[pl.DataFrame] = []
    cv_retained_features = getattr(cv_artifacts, "retained_features", None)
    if isinstance(cv_retained_features, pl.DataFrame):
        retained_features_tables.append(cv_retained_features)
    final_retained_features = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "retained_features", None)
    )
    if isinstance(final_retained_features, pl.DataFrame):
        retained_features_tables.append(final_retained_features)
    retained_features_table: pl.DataFrame | None = None
    if retained_features_tables:
        retained_features_table = pl.concat(retained_features_tables, how="vertical_relaxed").sort(
            ["scope", "fold_id", "sample_set_id", "feature"]
        )
        retained_features_table.write_csv(
            model_tables_dir / "retained_features.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    retained_feature_summary_tables: list[pl.DataFrame] = []
    cv_retained_features_summary = getattr(cv_artifacts, "retained_features_summary", None)
    if isinstance(cv_retained_features_summary, pl.DataFrame):
        retained_feature_summary_tables.append(cv_retained_features_summary)
    final_retained_features_summary = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "retained_features_summary", None)
    )
    if isinstance(final_retained_features_summary, pl.DataFrame):
        retained_feature_summary_tables.append(final_retained_features_summary)
    retained_features_summary_table: pl.DataFrame | None = None
    if retained_feature_summary_tables:
        retained_features_summary_table = pl.concat(
            retained_feature_summary_tables, how="vertical_relaxed"
        ).sort(
            ["scope", "fold_id", "retained_rate", "retained_count", "feature"],
            descending=[False, False, True, True, False],
        )
        retained_features_summary_table.write_csv(
            model_tables_dir / "retained_features_summary.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    model_sparsity_tables: list[pl.DataFrame] = []
    cv_model_sparsity = getattr(cv_artifacts, "model_sparsity", None)
    if isinstance(cv_model_sparsity, pl.DataFrame):
        model_sparsity_tables.append(cv_model_sparsity)
    final_model_sparsity = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "model_sparsity", None)
    )
    if isinstance(final_model_sparsity, pl.DataFrame):
        model_sparsity_tables.append(final_model_sparsity)
    model_sparsity_table: pl.DataFrame | None = None
    if model_sparsity_tables:
        model_sparsity_table = pl.concat(model_sparsity_tables, how="vertical_relaxed").sort(
            ["scope", "fold_id", "sample_set_id", "model_index"]
        )
        model_sparsity_table.write_csv(
            model_tables_dir / "model_sparsity.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    model_sparsity_summary_tables: list[pl.DataFrame] = []
    cv_model_sparsity_summary = getattr(cv_artifacts, "model_sparsity_summary", None)
    if isinstance(cv_model_sparsity_summary, pl.DataFrame):
        model_sparsity_summary_tables.append(cv_model_sparsity_summary)
    final_model_sparsity_summary = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "model_sparsity_summary", None)
    )
    if isinstance(final_model_sparsity_summary, pl.DataFrame):
        model_sparsity_summary_tables.append(final_model_sparsity_summary)
    model_sparsity_summary_table: pl.DataFrame | None = None
    if model_sparsity_summary_tables:
        model_sparsity_summary_table = pl.concat(
            model_sparsity_summary_tables, how="vertical_relaxed"
        ).sort(["scope", "model_name"])
        model_sparsity_summary_table.write_csv(
            model_tables_dir / "model_sparsity_summary.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    convergence_tables: list[pl.DataFrame] = []
    cv_convergence_diagnostics = getattr(cv_artifacts, "convergence_diagnostics", None)
    if isinstance(cv_convergence_diagnostics, pl.DataFrame):
        convergence_tables.append(cv_convergence_diagnostics)
    final_convergence_diagnostics = (
        None
        if final_refit_artifacts is None
        else getattr(final_refit_artifacts, "convergence_diagnostics", None)
    )
    if isinstance(final_convergence_diagnostics, pl.DataFrame):
        convergence_tables.append(final_convergence_diagnostics)
    if convergence_tables:
        convergence_diagnostics = pl.concat(convergence_tables, how="vertical").sort(
            [
                "training_scope",
                "fold_id",
                "fit_scope",
                "sample_set_id",
                "candidate_index",
                "inner_fold_id",
                "model_index",
            ],
            nulls_last=True,
        )
        convergence_diagnostics.write_csv(
            model_tables_dir / "convergence_diagnostics.tsv",
            separator="\t",
            float_precision=8,
            null_value="NA",
        )

    classification_summary = _classification_summary(
        oof_predictions=cv_artifacts.oof_predictions,
        thresholds=cv_artifacts.thresholds,
        pred_external_test=(
            None if final_refit_artifacts is None else final_refit_artifacts.pred_external_test
        ),
    )
    classification_summary.write_csv(
        summary_tables_dir / "classification_summary.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )

    group_summary_warnings: list[str] = []
    group_summary_warnings.extend(
        _write_group_summary_artifacts(
            run_dir=run_dir,
            stage="cv",
            predictions=cv_artifacts.oof_predictions,
            source_table_name="prediction_cv.tsv",
            config=resolved,
            timing_recorder=timing_recorder,
        )
    )
    if final_refit_artifacts is not None:
        if final_refit_artifacts.pred_external_test.height > 0:
            group_summary_warnings.extend(
                _write_group_summary_artifacts(
                    run_dir=run_dir,
                    stage="external_test",
                    predictions=final_refit_artifacts.pred_external_test,
                    source_table_name="prediction_external_test.tsv",
                    config=resolved,
                    timing_recorder=timing_recorder,
                )
            )
        if final_refit_artifacts.pred_inference.height > 0:
            group_summary_warnings.extend(
                _write_group_summary_artifacts(
                    run_dir=run_dir,
                    stage="inference",
                    predictions=final_refit_artifacts.pred_inference,
                    source_table_name="prediction_inference.tsv",
                    config=resolved,
                    timing_recorder=timing_recorder,
                )
            )
    warnings.extend(group_summary_warnings)
    timing_recorder.record_since(
        artifact_writing_started,
        scope="run",
        stage="artifact_writing",
    )

    figure_generation_started = timing_recorder.start()
    with (
        use_figure_settings(
            resolved.report.figures, group_col=resolved.dataset.metadata.split_group_col,
        ),
        FigureWorkers(_artifact_parallel_workers(resolved)) as figure_workers,
    ):
        figure_warnings: list[str] = []
        with timing_recorder.measure(scope="figures", stage="annotation_load"):
            try:
                annotation_features = figure_annotation_features(
                    feature_importance=cv_artifacts.feature_importance,
                    coefficients=cv_artifacts.coefficients,
                    top_features=resolved.report.figures.top_features,
                )
                final_refit_feature_importance = (
                    None
                    if final_refit_artifacts is None
                    else getattr(final_refit_artifacts, "feature_importance", None)
                )
                final_refit_coefficients = (
                    None
                    if final_refit_artifacts is None
                    else getattr(final_refit_artifacts, "coefficients", None)
                )
                if isinstance(final_refit_feature_importance, pl.DataFrame) and isinstance(
                    final_refit_coefficients, pl.DataFrame
                ):
                    annotation_features = sorted(
                        {
                            *annotation_features,
                            *figure_annotation_features(
                                feature_importance=final_refit_feature_importance,
                                coefficients=final_refit_coefficients,
                                top_features=resolved.report.figures.top_features,
                            ),
                        }
                    )
                for evidence_artifacts in (
                    candidate_evidence_artifacts, external_species_evidence,
                ):
                    if evidence_artifacts is not None and evidence_artifacts.features.height > 0:
                        annotation_features = sorted({
                            *annotation_features, *evidence_artifacts.features["feature"].unique(),
                        })
                if (
                    isinstance(cv_species_feature_evidence, pl.DataFrame)
                    and cv_species_feature_evidence.height > 0
                ):
                    annotation_features = sorted(
                        {
                            *annotation_features,
                            *[
                                str(value)
                                for value in cv_species_feature_evidence.get_column(
                                    "feature"
                                ).unique()
                            ],
                        }
                    )
                orthogroup_annotations = load_orthogroup_annotations(
                    annotation_path,
                    feature_names=annotation_features,
                )
            except OrthogroupAnnotationError as exc:
                raise typer.BadParameter(str(exc)) from exc
        _log("Generate run figures.")
        with timing_recorder.measure(scope="figures", stage="run_figures"):
            try:
                figure_warnings = write_run_figures(
                    run_dir=run_dir,
                    metrics_cv=cv_artifacts.metrics_cv,
                    oof_predictions=cv_artifacts.oof_predictions,
                    cv_group_labels=fold_group_labels(split_artifacts.fold_validation_groups) or {},
                    feature_importance=cv_artifacts.feature_importance,
                    coefficients=cv_artifacts.coefficients,
                    feature_importance_by_fold=cv_artifacts.feature_importance_by_fold,
                    coefficients_by_fold=cv_artifacts.coefficients_by_fold,
                    feature_stability_by_fold_pair=cv_artifacts.feature_stability_by_fold_pair,
                    ensemble_model_probs=cv_artifacts.ensemble_model_probs,
                    model_selection_trials=cv_artifacts.model_selection_trials,
                    model_selection_trials_summary=cv_artifacts.model_selection_trials_summary,
                    model_selection_selected=model_selection_selected_table,
                    loss_by_split_cv=cv_artifacts.loss_by_split_cv,
                    loss_by_split_final_refit=(
                        None
                        if final_refit_artifacts is None
                        else final_refit_artifacts.loss_by_split_final_refit
                    ),
                    pred_external_test=(
                        None
                        if final_refit_artifacts is None
                        else final_refit_artifacts.pred_external_test
                    ),
                    pred_inference=(
                        None
                        if final_refit_artifacts is None
                        else final_refit_artifacts.pred_inference
                    ),
                    classification_summary=classification_summary,
                    trait_name=resolved.dataset.metadata.trait_state_col,
                    feature_filter_counts_summary=feature_filter_counts_summary_table,
                    feature_filter_funnel_stage_order=_feature_filter_funnel_stage_order(resolved),
                    model_sparsity=model_sparsity_table,
                    model_sparsity_summary=model_sparsity_summary_table,
                    top_feature_expression=cv_artifacts.top_feature_expression,
                    final_refit_feature_importance=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "feature_importance", None)
                    ),
                    final_refit_coefficients=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "coefficients", None)
                    ),
                    final_refit_feature_importance_by_model=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "feature_importance_by_model", None)
                    ),
                    final_refit_coefficients_by_model=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "coefficients_by_model", None)
                    ),
                    final_refit_model_selection_trials_summary=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "model_selection_trials_summary", None)
                    ),
                    final_refit_top_feature_expression_external=(
                        None
                        if final_refit_artifacts is None
                        else getattr(final_refit_artifacts, "top_feature_expression_external", None)
                    ),
                    top_features=resolved.report.figures.top_features,
                    orthogroup_annotations=orthogroup_annotations,
                    parallel_workers=_artifact_parallel_workers(resolved),
                    timing_recorder=timing_recorder,
                    workers=figure_workers,
                    group_bootstrap_metrics=(
                        None
                        if group_bootstrap_artifacts is None
                        else group_bootstrap_artifacts.summary
                    ),
                )
            except FigureError as exc:
                raise typer.BadParameter(str(exc)) from exc
        with timing_recorder.measure(scope="figures", stage="og_expression"):
            from phenoradar.og_expression_figures import (
                expression_orthogroups,
                write_group_trait_expression,
            )

            figure_warnings.extend(write_group_trait_expression(
                run_dir, resolved, cv_artifacts.oof_predictions,
                expression_orthogroups(
                    cv_artifacts.feature_importance, resolved.report.figures.top_features),
                annotations=orthogroup_annotations,
            ))
        if atlas_enabled:
            from phenoradar.cell_type_enrichment import expression_candidates
            from phenoradar.cell_type_expression import write_cell_type_expression_figures

            with timing_recorder.measure(scope="figures", stage="cell_type_expression"):
                try:
                    figure_warnings.extend(write_cell_type_expression_figures(
                        run_dir, resolved, expression_importance=(
                            cv_artifacts.feature_importance
                            if final_refit_artifacts is None
                            else final_refit_feature_importance
                        ),
                        enrichment_candidates=(
                            expression_candidates(final_refit_artifacts.coefficients)
                            if final_refit_artifacts is not None else None
                        ),
                    ))
                except FigureError as exc:
                    raise typer.BadParameter(str(exc)) from exc
        with timing_recorder.measure(scope="figures", stage="cv_species_evidence"):
            if (
                isinstance(cv_species_evidence, pl.DataFrame)
                and isinstance(cv_species_feature_evidence, pl.DataFrame)
                and isinstance(cv_species_reference_expression, pl.DataFrame)
                and cv_species_feature_evidence.height > 0
            ):
                try:
                    _cv_species_manifest, cv_species_figure_warnings = (
                        write_cv_species_evidence_figures(
                            run_dir=run_dir,
                            species_evidence=cv_species_evidence,
                            features=cv_species_feature_evidence,
                            reference_expression=cv_species_reference_expression,
                            ensemble_model_probs=cv_artifacts.ensemble_model_probs,
                            trait_name=resolved.dataset.metadata.trait_state_col,
                            orthogroup_annotations=orthogroup_annotations,
                            model_input_standardized=(
                                resolved.preprocess.expression.feature_scaling.method == "standard"
                            ),
                            parallel_workers=_artifact_parallel_workers(resolved),
                            timing_recorder=timing_recorder,
                            workers=figure_workers,
                        )
                    )
                except FigureError as exc:
                    raise typer.BadParameter(str(exc)) from exc
                figure_warnings.extend(cv_species_figure_warnings)
        with timing_recorder.measure(scope="figures", stage="candidate_evidence"):
            for evidence_artifacts, evidence_context in [
                (candidate_evidence_artifacts, "candidate"),
                (external_species_evidence, "external_test"),
            ]:
                if evidence_artifacts is None or evidence_artifacts.candidates.is_empty():
                    continue
                try:
                    _, candidate_figure_warnings = write_candidate_evidence_figures(
                        run_dir=run_dir,
                        candidates=evidence_artifacts.candidates,
                        features=evidence_artifacts.features,
                        reference_expression=evidence_artifacts.reference_expression,
                        cross_fold_predictions=evidence_artifacts.cross_fold_predictions,
                        trait_name=resolved.dataset.metadata.trait_state_col,
                        orthogroup_annotations=orthogroup_annotations,
                        parallel_workers=resolved.runtime.n_jobs,
                        timing_recorder=timing_recorder,
                        workers=figure_workers,
                        evidence_context=evidence_context,
                        model_input_standardized=(
                            resolved.preprocess.expression.feature_scaling.method == "standard"
                        ),
                    )
                except FigureError as exc:
                    raise typer.BadParameter(str(exc)) from exc
                figure_warnings.extend(candidate_figure_warnings)
        with timing_recorder.measure(scope="figures", stage="tree_figures"):
            if tree_path is not None:
                try:
                    tree_warnings = write_run_tree_prediction_artifacts(
                        preserve_missing=resolved.preprocess.expression.missing_expression.method
                        == "neutral",
                        zero_as_missing=resolved.preprocess.expression.missing_expression.zero_as_missing,
                        run_dir=run_dir,
                        tree_path=Path(tree_path),
                        metadata_path=Path(resolved.dataset.metadata.path),
                        tpm_path=Path(resolved.dataset.orthogroup_tpm.path),
                        sample_id_col=resolved.dataset.metadata.sample_id_col,
                        tpm_sample_id_col=resolved.dataset.orthogroup_tpm.sample_id_col,
                        feature_col=resolved.dataset.orthogroup_tpm.orthogroup_col,
                        value_col=resolved.dataset.orthogroup_tpm.value_col,
                        trait_state_col=resolved.dataset.metadata.trait_state_col,
                        group_col=resolved.dataset.metadata.split_group_col,
                        oof_predictions=cv_artifacts.oof_predictions,
                        thresholds=cv_artifacts.thresholds,
                        feature_importance=cv_artifacts.feature_importance,
                        coefficients=cv_artifacts.coefficients,
                        final_feature_importance=(final_refit_artifacts.feature_importance
                                                  if final_refit_artifacts is not None else None),
                        final_coefficients=(final_refit_artifacts.coefficients
                                            if final_refit_artifacts is not None else None),
                        pred_inference=(final_refit_artifacts.pred_inference
                                        if final_refit_artifacts is not None else None),
                        pred_external_test=(
                            None
                            if final_refit_artifacts is None
                            else final_refit_artifacts.pred_external_test
                        ),
                        top_feature_expression=getattr(
                            cv_artifacts, "top_feature_expression", None
                        ),
                        feature_limit=resolved.report.figures.top_features,
                        orthogroup_annotations=orthogroup_annotations,
                        parallel_workers=_artifact_parallel_workers(resolved),
                        timing_recorder=timing_recorder,
                        workers=figure_workers,
                    )
                except TreePredictionError as exc:
                    raise typer.BadParameter(str(exc)) from exc
                figure_warnings.extend(tree_warnings)
        warnings.extend(figure_warnings)
    timing_recorder.record_since(
        figure_generation_started,
        scope="run",
        stage="figure_generation",
    )
    _log(f"Run figures generated (figure_warnings={len(figure_warnings)}).")

    if resolved.report.go_enrichment.enabled:
        from phenoradar.go_enrichment import write_go_enrichment

        enrichment_started = timing_recorder.start()
        try:
            enrichment_dir = write_go_enrichment(run_dir, resolved, progress=_log)
            _log(f"GO enrichment written: {enrichment_dir}.")
        except (OSError, ValueError, EOFError) as exc:
            warning = f"GO enrichment failed: {exc}"
            warnings.append(warning)
            _warning_log("run", warning, start_time=start_time)
        timing_recorder.record_since(enrichment_started, scope="run", stage="go_enrichment")

    if resolved.report.kegg_enrichment.enabled:
        from phenoradar.kegg_enrichment import write_kegg_enrichment

        enrichment_started = timing_recorder.start()
        try:
            enrichment_dir = write_kegg_enrichment(run_dir, resolved, progress=_log)
            _log(f"KEGG enrichment written: {enrichment_dir}.")
        except (OSError, ValueError, EOFError) as exc:
            warning = f"KEGG enrichment failed: {exc}"
            warnings.append(warning)
            _warning_log("run", warning, start_time=start_time)
        timing_recorder.record_since(enrichment_started, scope="run", stage="kegg_enrichment")

    if resolved.report.mapman_enrichment.enabled:
        from phenoradar.mapman_enrichment import write_mapman_enrichment

        enrichment_started = timing_recorder.start()
        try:
            enrichment_dir = write_mapman_enrichment(run_dir, resolved, progress=_log)
            _log(f"MapMan enrichment written: {enrichment_dir}.")
        except (OSError, ValueError, EOFError) as exc:
            warning = f"MapMan enrichment failed: {exc}"
            warnings.append(warning)
            _warning_log("run", warning, start_time=start_time)
        timing_recorder.record_since(enrichment_started, scope="run", stage="mapman_enrichment")

    _log("Collect runtime provenance metadata.")
    runtime_provenance_started = timing_recorder.start()
    build_meta = phenoradar_build_snapshot()
    environment = runtime_environment_snapshot()
    timing_recorder.record_since(
        runtime_provenance_started,
        scope="run",
        stage="runtime_provenance",
    )
    timing_recorder.record_since(
        run_total_started,
        scope="run",
        stage="total",
    )
    timing_table = timing_recorder.to_frame()
    timing_table.write_csv(
        runtime_tables_dir / "timing.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    end_time = datetime.now(UTC)
    metadata_payload: dict[str, Any] = {
        "command": "run",
        "execution_stage": resolved.runtime.execution_stage,
        "status": status,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_sec": (end_time - start_time).total_seconds(),
        "seed_policy": {
            "runtime_seed": RANDOM_SEED,
            "ensemble_seed_formula": (
                f"int(sha256('{RANDOM_SEED}|{{training_scope_id}}|{{model_index}}')"
                "[:16],16)%(2**31-1)"
            ),
        },
        "fold_count": split_artifacts.fold_count,
        "pool_counts": split_artifacts.pool_counts,
        "expression_rows_excluded_from_metadata": split_artifacts.expression_rows_excluded,
        "input_files": input_files,
        "environment": environment,
        "warnings": warnings,
        "timing": {
            "artifact_path": "runtime/tables/timing.tsv",
            "clock": "time.perf_counter",
            "parallel_intervals_may_overlap": True,
            "stage_duration_sec": run_timing_summary(timing_table),
        },
        **fingerprint_metadata,
        **build_meta,
    }
    if study_context is not None:
        metadata_payload["study"] = study_context
    if final_refit_artifacts is not None:
        metadata_payload["final_refit_ensemble_size"] = final_refit_artifacts.ensemble_size
    fitted_pseudocounts = getattr(cv_artifacts, "fitted_pseudocounts", {})
    if fitted_pseudocounts:
        metadata_payload["expression_pseudocount"] = {
            "mode": "auto",
            "outer_folds": fitted_pseudocounts,
            "final_refit": getattr(final_refit_artifacts, "fitted_pseudocount", None),
        }
    if bundle_export_result is not None:
        metadata_payload["model_bundle_dir"] = str(bundle_export_result.bundle_dir)
        metadata_payload["model_bundle_manifest_sha256"] = bundle_export_result.manifest_sha256
    if group_bootstrap_artifacts is not None:
        metadata_payload["group_bootstrap"] = {
            "group_col": resolved.dataset.metadata.split_group_col,
            "n_groups": group_bootstrap_artifacts.n_groups,
            "n_resamples": int(group_bootstrap_config.n_resamples),
            "confidence_level": float(group_bootstrap_config.confidence_level),
            "bootstrap_method": "percentile_group",
            "seed": group_bootstrap_artifacts.seed,
        }

    metadata_path = run_dir / "run_metadata.json"
    _write_metadata(run_dir, payload=metadata_payload)
    _log(f"Metadata written: {metadata_path}.")
    _emit_warning_summary(
        "run",
        warnings,
        metadata_path=metadata_path,
        start_time=start_time,
    )
    full_run_suffix = ""
    if final_refit_artifacts is not None:
        full_run_suffix = (
            "; full_run outputs: "
            "external_test/tables/, "
            "external_test/figures/, "
            "inference/tables/, "
            "inference/figures/, "
            "model_bundle/"
        )
    typer.echo(
        f"Wrote run artifacts at {run_dir} "
        "(resolved_config.yml, split/tables/, cv/tables/, cv/figures/, "
        "model/tables/, summary/tables/, runtime/tables/, "
        "run_metadata.json"
        f"{full_run_suffix}; warnings={len(warnings)}).",
    )
    _log("Completed.")
    return run_dir


def _write_study_metadata(study_dir: Path, payload: dict[str, Any]) -> Path:
    metadata_path = study_dir / "study_metadata.json"
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata_path


def _write_study_split_artifacts(study_dir: Path, split_artifacts: SplitArtifacts) -> None:
    tables_dir = study_dir / "split" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    split_artifacts.split_manifest.write_csv(
        tables_dir / "split_manifest.tsv",
        separator="\t",
    )
    split_artifacts.fold_validation_groups.write_csv(
        tables_dir / "fold_validation_groups.tsv",
        separator="\t",
    )
    split_artifacts.fold_diagnostics.write_csv(
        tables_dir / "fold_diagnostics.tsv",
        separator="\t",
    )


def _study_split_artifacts(
    *,
    study_dir: Path,
    condition_set: ConfigConditionSet,
    resume: bool,
) -> tuple[SplitArtifacts, str]:
    try:
        split_artifacts = build_split_artifacts(condition_set.conditions[0].config)
        split_sha256 = split_fingerprint(split_artifacts.split_manifest)
    except (ProvenanceError, SplitError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    shared_manifest_path = study_dir / "split" / "tables" / "split_manifest.tsv"
    if resume:
        if not shared_manifest_path.exists():
            raise typer.BadParameter(f"Study split manifest was not found: {shared_manifest_path}")
    else:
        _write_study_split_artifacts(study_dir, split_artifacts)
    return split_artifacts, split_sha256


def _run_condition_study(
    *,
    config_paths: list[Path],
    condition_set: ConfigConditionSet,
    execution_stage: ExecutionStage | None,
    verbose: bool,
    quiet: bool,
    resume_dir: Path | None,
) -> Path:
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)
    session_start = datetime.now(UTC)
    is_resume = resume_dir is not None
    study_dir = resume_dir if resume_dir is not None else _build_run_dir("study")
    assert study_dir is not None
    study_dir = study_dir.resolve()

    if is_resume:
        try:
            manifest_rows = load_condition_manifest(study_dir)
            validate_resume_manifest(manifest_rows, condition_set)
        except StudyError as exc:
            raise typer.BadParameter(str(exc)) from exc
        metadata_path = study_dir / "study_metadata.json"
        try:
            study_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise typer.BadParameter(f"Failed to read study metadata: {metadata_path}") from exc
        study_metadata["status"] = "running"
        study_metadata["resume_time"] = session_start.isoformat()
    else:
        (study_dir / "conditions").mkdir(parents=True, exist_ok=True)
        source_config_path = study_dir / "source_config.yml"
        source_config_path.write_text(
            config_paths[0].read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        manifest_rows = new_condition_manifest(condition_set, study_dir=study_dir)
        write_condition_manifest(study_dir, manifest_rows)
        study_metadata = {
            "command": "run",
            "mode": "multi_condition",
            "status": "running",
            "start_time": session_start.isoformat(),
            "source_config": str(config_paths[0].resolve()),
            "archived_source_config": str(source_config_path),
            "condition_count": len(condition_set.conditions),
            "condition_dimensions": [
                dimension.dotted_path for dimension in condition_set.dimensions
            ],
        }
    write_config_differences(study_dir, condition_set)

    split_artifacts, split_sha256 = _study_split_artifacts(
        study_dir=study_dir,
        condition_set=condition_set,
        resume=is_resume,
    )
    stored_split_sha256 = study_metadata.get("split_fingerprint")
    if stored_split_sha256 is not None and stored_split_sha256 != split_sha256:
        raise typer.BadParameter(
            "The current config/data split fingerprint differs from the resumed study"
        )
    study_metadata["split_fingerprint"] = split_sha256
    _write_study_metadata(study_dir, study_metadata)

    condition_by_id = {condition.condition_id: condition for condition in condition_set.conditions}
    _progress_log(
        "run",
        f"Run multi-condition study ({len(manifest_rows)} conditions, study_dir={study_dir}).",
        start_time=session_start,
        log_verbosity=log_verbosity,
    )
    with RunExpressionCache(
        cache_directory=Path("runs/.phenoradar_cache/expression"),
        reuse_across_conditions=True,
    ) as expression_cache:
        for row in manifest_rows:
            condition_id = str(row["condition_id"])
            condition = condition_by_id[condition_id]
            if condition_run_is_complete(row):
                row["status"] = "completed"
                write_condition_manifest(study_dir, manifest_rows)
                _progress_log(
                    "run",
                    f"Skip completed condition {condition.index}/{len(manifest_rows)} "
                    f"({condition_id}).",
                    start_time=session_start,
                    log_verbosity=log_verbosity,
                )
                continue

            run_dir = prepare_condition_attempt(row, study_dir=study_dir)
            row["status"] = "running"
            row["started_at"] = datetime.now(UTC).isoformat()
            row["ended_at"] = None
            row["error"] = None
            write_condition_manifest(study_dir, manifest_rows)
            _progress_log(
                "run",
                f"Start condition {condition.index}/{len(manifest_rows)}: {condition.label}.",
                start_time=session_start,
                log_verbosity=log_verbosity,
            )
            try:
                completed_dir = _run_single(
                    config_paths,
                    execution_stage=execution_stage,
                    verbose=verbose,
                    quiet=quiet,
                    resolved_override=condition.config,
                    split_artifacts_override=split_artifacts,
                    run_dir_override=run_dir,
                    study_expression_cache=expression_cache,
                    study_context={
                        "study_dir": str(study_dir),
                        "condition_index": condition.index,
                        "condition_id": condition.condition_id,
                        "condition_label": condition.label,
                    },
                )
                metadata = json.loads(
                    (completed_dir / "run_metadata.json").read_text(encoding="utf-8")
                )
                if metadata.get("split_fingerprint") != split_sha256:
                    raise StudyError(f"Condition {condition_id} did not use the shared study split")
            except Exception as exc:
                row["status"] = "failed"
                row["ended_at"] = datetime.now(UTC).isoformat()
                row["error"] = str(exc)
                write_condition_manifest(study_dir, manifest_rows)
                study_metadata["status"] = "failed"
                study_metadata["end_time"] = datetime.now(UTC).isoformat()
                study_metadata["failed_condition_id"] = condition_id
                _write_study_metadata(study_dir, study_metadata)
                raise
            row["status"] = "completed"
            row["ended_at"] = datetime.now(UTC).isoformat()
            write_condition_manifest(study_dir, manifest_rows)

    try:
        with use_figure_settings(
            condition_set.conditions[0].config.report.figures,
            group_col=condition_set.conditions[0].config.dataset.metadata.split_group_col,
        ):
            report_artifacts = generate_study_report(study_dir, manifest_rows)
    except Exception as exc:
        study_metadata["status"] = "report_failed"
        study_metadata["end_time"] = datetime.now(UTC).isoformat()
        study_metadata["report_error"] = str(exc)
        _write_study_metadata(study_dir, study_metadata)
        if isinstance(exc, StudyError):
            raise typer.BadParameter(str(exc)) from exc
        raise

    end_time = datetime.now(UTC)
    study_metadata["status"] = "completed"
    study_metadata.pop("failed_condition_id", None)
    study_metadata.pop("report_error", None)
    study_metadata["end_time"] = end_time.isoformat()
    study_metadata["last_session_duration_sec"] = (end_time - session_start).total_seconds()
    study_metadata["condition_metrics_path"] = "tables/condition_metrics.tsv"
    study_metadata["pairwise_comparisons_path"] = "tables/pairwise_comparisons.tsv"
    if report_artifacts.training_group_sensitivity is not None:
        study_metadata["training_group_sensitivity_path"] = "tables/training_group_sensitivity.tsv"
    else:
        study_metadata.pop("training_group_sensitivity_path", None)
    study_metadata["config_differences_path"] = "config_differences.tsv"
    study_metadata["figure_paths"] = [
        str(path.relative_to(study_dir)) for path in report_artifacts.figure_paths
    ]
    _write_study_metadata(study_dir, study_metadata)
    typer.echo(
        f"Wrote multi-condition study at {study_dir} "
        "(condition_manifest.tsv, config_differences.tsv, split/tables/, "
        "conditions/, tables/, figures/)."
    )
    return study_dir


@app.command()
def run(
    config: ConfigPathsArg,
    execution_stage: ExecutionStageArg = None,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
    resume: ResumeStudyArg = None,
) -> None:
    """Run training/evaluation pipeline."""
    config_paths = _normalize_config_paths(config)
    try:
        contains_conditions = has_condition_dimensions(
            config_paths,
            execution_stage_override=execution_stage,
        )
        if contains_conditions:
            condition_set = load_config_conditions(
                config_paths,
                execution_stage_override=execution_stage,
                require_split_group_col=True,
            )
        else:
            resolved = load_and_resolve_config(
                config_paths,
                execution_stage_override=execution_stage,
                allow_empty=False,
                require_split_group_col=True,
            )
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not contains_conditions:
        if resume is not None:
            raise typer.BadParameter("--resume requires a config with multiple conditions")
        _run_single(
            config_paths,
            execution_stage=execution_stage,
            verbose=verbose,
            quiet=quiet,
            resolved_override=resolved,
        )
        return

    if len(condition_set.conditions) == 1:
        if resume is not None:
            raise typer.BadParameter("--resume requires at least two generated conditions")
        _run_single(
            config_paths,
            execution_stage=execution_stage,
            verbose=verbose,
            quiet=quiet,
            resolved_override=condition_set.conditions[0].config,
        )
        return

    _run_condition_study(
        config_paths=config_paths,
        condition_set=condition_set,
        execution_stage=execution_stage,
        verbose=verbose,
        quiet=quiet,
        resume_dir=resume,
    )


@app.command("go-enrichment")
def go_enrichment_command(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
) -> None:
    """Run signed GO enrichment on an existing expression run without retraining."""
    from phenoradar.go_enrichment import write_go_enrichment

    try:
        resolved = load_and_resolve_config([run_dir / "resolved_config.yml"])
        output = write_go_enrichment(run_dir, resolved, progress=typer.echo)
    except (OSError, ValueError, EOFError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote GO enrichment report at {output}.")


@app.command("kegg-enrichment")
def kegg_enrichment_command(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    annotation_dir: Annotated[
        Path | None,
        typer.Option(
            "--annotation-dir", file_okay=False, exists=True, resolve_path=True,
            help="phenoradar_prep KEGG annotation directory.",
        ),
    ] = None,
) -> None:
    """Run signed KEGG module and pathway enrichment on an existing expression run."""
    from phenoradar.kegg_enrichment import write_kegg_enrichment

    try:
        resolved = load_and_resolve_config([run_dir / "resolved_config.yml"])
        output = write_kegg_enrichment(
            run_dir, resolved, annotation_dir=annotation_dir, progress=typer.echo,
        )
    except (OSError, ValueError, EOFError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote KEGG enrichment report at {output}.")


@app.command("mapman-enrichment")
def mapman_enrichment_command(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    annotation_dir: Annotated[
        Path | None,
        typer.Option(
            "--annotation-dir", file_okay=False, exists=True, resolve_path=True,
            help="phenoradar_prep MapMan annotation directory.",
        ),
    ] = None,
    bin_depth: Annotated[int | None, typer.Option(min=1, help="MapMan hierarchy depth.")] = None,
) -> None:
    """Test MapMan bins for signed OG coefficients in a completed expression run."""
    from phenoradar.mapman_enrichment import write_mapman_enrichment

    try:
        resolved = load_and_resolve_config([run_dir / "resolved_config.yml"])
        if bin_depth is not None:
            resolved.report.mapman_enrichment.bin_depth = bin_depth
        output = write_mapman_enrichment(
            run_dir, resolved, annotation_dir=annotation_dir, progress=typer.echo,
        )
    except (OSError, ValueError, EOFError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote MapMan enrichment report at {output}.")


@app.command("config")
def config_command(
    out: Annotated[
        Path,
        typer.Option("--out", file_okay=True, dir_okay=False),
    ] = Path("config.yml"),
    config: OptionalConfigPathsArg = None,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
) -> None:
    """Resolve YAML config (or defaults) into a validated config."""
    start_time = datetime.now(UTC)
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)
    _progress_log(
        "config",
        "Load and resolve configuration.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )
    config_paths = _normalize_config_paths(config)
    try:
        resolved = load_and_resolve_config(
            config_paths, allow_empty=True, require_split_group_col=bool(config_paths)
        )
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc

    _progress_log(
        "config",
        "Write resolved config YAML.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )
    write_resolved_config(resolved, out, include_internal=False)
    typer.echo(f"Wrote resolved config: {out}")
    _progress_log(
        "config",
        "Completed.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )


@app.command("dataset")
def dataset(
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            file_okay=False,
            dir_okay=True,
            help="Output directory for compact C4 test data.",
        ),
    ] = Path("testdata/c4_tiny"),
    base_url: Annotated[
        str | None,
        typer.Option(
            "--base-url",
            help=(
                "Optional base URL containing c4_tiny dataset files. "
                "By default the dataset bundled with PhenoRadar is copied; "
                "an external source can also be set via PHENORADAR_TESTDATA_BASE_URL."
            ),
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Overwrite existing files when checksum differs from expected values.",
        ),
    ] = False,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
) -> None:
    """Install compact bundled test data, optionally from a custom base URL."""
    start_time = datetime.now(UTC)
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)
    _progress_log(
        "dataset",
        "Install compact test data files.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )
    try:
        resolved_base_url = resolve_c4_tiny_base_url(base_url)
        written_paths = fetch_c4_tiny_test_data(
            out,
            base_url=resolved_base_url,
            overwrite=force,
        )
    except TestDataError as exc:
        raise typer.BadParameter(str(exc)) from exc

    file_names = ", ".join(path.name for path in written_paths)
    resolved_source = resolved_base_url or BUNDLED_C4_TINY_SOURCE
    typer.echo(f"Installed test data into {out} from {resolved_source} ({file_names}).")
    _progress_log(
        "dataset",
        "Completed.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )


@app.command()
def predict(
    model_bundle: ModelBundleArg,
    config: OptionalConfigPathsArg = None,
    tpm_path: Annotated[
        Path | None,
        typer.Option(
            "--tpm-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="TPM TSV[.gz]. Defaults to dataset.orthogroup_tpm.path in the optional config.",
        ),
    ] = None,
    metadata_path: Annotated[
        Path | None,
        typer.Option(
            "--metadata-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional species subset and annotations; otherwise predict all TPM species.",
        ),
    ] = None,
    n_jobs: Annotated[
        int | None,
        typer.Option(
            "--n-jobs",
            min=1,
            help="Prediction workers and native thread limit (default: config or 1).",
        ),
    ] = None,
    alignment_dir: Annotated[
        Path | None,
        typer.Option(
            "--alignment-dir",
            exists=True,
            file_okay=False,
            help="Frozen alignment directory for an amino-acid model bundle.",
        ),
    ] = None,
    sequence_tpm_path: Annotated[
        Path | None,
        typer.Option(
            "--sequence-tpm-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Sequence TPM TSV[.gz] for a weighted AA bundle; defaults to bundled weights.",
        ),
    ] = None,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
) -> None:
    """Predict from a model bundle and TPM; config and metadata are optional."""
    timing_recorder = TimingRecorder()
    predict_started = timing_recorder.start()
    start_time = datetime.now(UTC)
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)

    def _log(message: str, *, detail: bool = False) -> None:
        _progress_log(
            "predict",
            message,
            start_time=start_time,
            log_verbosity=log_verbosity,
            detail=detail,
        )

    config_paths = _normalize_config_paths(config)
    try:
        manifest_value = json.loads((model_bundle / "bundle_manifest.json").read_text())
        bundle_manifest = manifest_value if isinstance(manifest_value, dict) else {}
    except (OSError, ValueError):
        bundle_manifest = {}
    if bundle_manifest.get("feature_mode") in {"amino_acid", "combined"}:
        from phenoradar.amino_acid import AlignmentError
        from phenoradar.amino_acid_run import predict_amino_acid

        combined = bundle_manifest.get("feature_mode") == "combined"
        if tpm_path is not None and not combined:
            raise typer.BadParameter("--tpm-path is not used by an amino-acid model bundle")
        try:
            sequence_overrides: dict[str, Any] = {"dataset": {"amino_acid": {}}}
            amino_acid_overrides = sequence_overrides["dataset"]["amino_acid"]
            if metadata_path is not None:
                sequence_overrides["dataset"]["metadata"] = {"path": str(metadata_path)}
            if alignment_dir is not None:
                amino_acid_overrides["alignment_dir"] = str(alignment_dir)
            if sequence_tpm_path is not None:
                amino_acid_overrides["sequence_tpm_path"] = str(sequence_tpm_path)
            if tpm_path is not None:
                sequence_overrides["dataset"]["orthogroup_tpm"] = {"path": str(tpm_path)}
            if n_jobs is not None:
                sequence_overrides["runtime"] = {"n_jobs": n_jobs}
            sequence_inputs = load_predict_config(
                config_paths, overrides=sequence_overrides, require_tpm=combined
            )
            amino_acid_inputs = sequence_inputs.dataset.amino_acid
            sequence_warnings: list[str] = []
            destination = predict_amino_acid(
                model_bundle,
                _build_run_dir("predict"),
                metadata_path=(
                    Path(sequence_inputs.dataset.metadata.path)
                    if sequence_inputs.dataset.metadata.path
                    else None
                ),
                alignment_dir=(
                    Path(amino_acid_inputs.alignment_dir)
                    if amino_acid_inputs.alignment_dir
                    else None
                ),
                sequence_tpm_path=(
                    Path(amino_acid_inputs.sequence_tpm_path)
                    if amino_acid_inputs.sequence_tpm_path and (
                        bundle_manifest.get("bundle_format_version") == "aa-2"
                        or bundle_manifest.get("sequence_tpm_source") is not None
                    )
                    else sequence_tpm_path
                ),
                n_jobs=sequence_inputs.runtime.n_jobs,
                warning_messages=sequence_warnings,
                tree_path=(Path(sequence_inputs.dataset.tree_path)
                           if sequence_inputs.dataset.tree_path else None),
                tpm_path=(Path(sequence_inputs.dataset.orthogroup_tpm.path)
                          if combined and sequence_inputs.dataset.orthogroup_tpm.path else None),
                figure_formats=sequence_inputs.report.figures.formats,
                trait_state_labels=sequence_inputs.report.figures.trait_state_labels,
                group_display_name=sequence_inputs.report.figures.group_display_name,
                group_short_display_name=sequence_inputs.report.figures.group_short_display_name,
                prediction_dataset=sequence_inputs.dataset,
            )
        except (AlignmentError, CVError, OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        for warning in sequence_warnings:
            _warning_log("predict", warning, start_time=start_time)
        typer.echo(f"Wrote amino-acid predictions at {destination}")
        return
    if alignment_dir is not None:
        raise typer.BadParameter("--alignment-dir requires an amino-acid model bundle")
    if sequence_tpm_path is not None:
        raise typer.BadParameter("--sequence-tpm-path requires an amino-acid model bundle")
    overrides: dict[str, Any] = {"dataset": {}}
    if tpm_path is not None:
        overrides["dataset"]["orthogroup_tpm"] = {"path": str(tpm_path)}
    if metadata_path is not None:
        overrides["dataset"]["metadata"] = {"path": str(metadata_path)}
    if n_jobs is not None:
        overrides["runtime"] = {"n_jobs": n_jobs}

    _log("Start prediction pipeline.")
    _log("Load and resolve configuration.")
    try:
        resolved = load_predict_config(config_paths, overrides=overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc

    prediction_context = BundlePredictionContext()
    _log("Load model bundle and run predictions.")
    with timing_recorder.measure(scope="predict", stage="prediction"):
        try:
            bundle = load_model_bundle(model_bundle)
            if "figures" not in resolved.report.model_fields_set:
                resolved.report.figures.top_features = bundle.abstention_top_features
            pred_predict, predict_warnings = predict_with_bundle(
                resolved, bundle, context=prediction_context
            )
        except BundleError as exc:
            raise typer.BadParameter(str(exc)) from exc
    if "true_label" not in pred_predict.columns:
        pred_predict = pred_predict.with_columns(pl.lit(None, dtype=pl.Int64).alias("true_label"))
    pred_predict = pred_predict.select(
        [
            name
            for name in [
                "species",
                "true_label",
                "prob",
                "pred_label_fixed_threshold",
                "uncertainty_std",
                *ABSTENTION_COLUMNS,
            ]
            if name in pred_predict.columns
        ]
    )
    _emit_predict_summary(pred_predict, start_time=start_time, log_verbosity=log_verbosity)

    _log("Build candidate interpretation tables.")
    with timing_recorder.measure(scope="predict", stage="evidence_preparation"):
        try:
            evidence = build_predict_evidence_artifacts(
                config=resolved, bundle=bundle, predictions=pred_predict,
                context=prediction_context,
            )
        except (BundleError, CVError, ValueError, OSError, pl.exceptions.PolarsError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        finally:
            prediction_context.clear()
    predict_warnings.extend(evidence.warnings)

    _log("Write prediction artifacts.")
    run_dir = _build_run_dir("predict")
    inference_tables_dir = _stage_tables_dir(run_dir, "inference")
    write_resolved_config(resolved, run_dir / "resolved_config.yml")
    pred_predict.write_csv(
        inference_tables_dir / "prediction_inference.tsv",
        separator="\t",
        float_precision=8,
        null_value="NA",
    )
    write_abstention_artifacts(pred_predict, inference_tables_dir)
    try:
        with timing_recorder.measure(scope="predict", stage="phylogenetic_imputation"):
            phylogenetic_artifacts = interpret_unknown_predictions(
                resolved, predictions=pred_predict, run_dir=run_dir,
                bundled_traits=bundle.observed_traits,
                trait_name=str(bundle.manifest.get(
                    "trait_name", resolved.dataset.metadata.trait_state_col,
                )),
            )
    except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    predict_warnings.extend(phylogenetic_artifacts.warnings)
    evidence.candidates = add_phylogenetic_evidence(evidence.candidates, phylogenetic_artifacts)
    if evidence.features.height > 0:
        for table, name in [
            (evidence.candidates, "candidate_evidence_candidates.tsv"),
            (evidence.features, "candidate_feature_evidence.tsv"),
            (evidence.reference_expression, "candidate_reference_expression.tsv"),
            (evidence.model_predictions, "candidate_model_probabilities.tsv"),
        ]:
            table.write_csv(inference_tables_dir / name, separator="\t",
                            float_precision=8, null_value="NA")
    if pred_predict.height > 0:
        predict_warnings.extend(
            _write_group_summary_artifacts(
                run_dir=run_dir,
                stage="inference",
                predictions=pred_predict,
                source_table_name="prediction_inference.tsv",
                config=resolved,
            )
        )
    _log("Generate prediction figures.")
    tree_path = resolved.dataset.tree_path
    figures_started = timing_recorder.start()
    try:
        with use_figure_settings(resolved.report.figures):
            write_predict_figures(
                run_dir=run_dir,
                pred_predict=pred_predict,
                require_uncertainty=len(bundle.models) > 1,
            )
    except FigureError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if evidence.features.height > 0:
        try:
            with use_figure_settings(resolved.report.figures):
                _, evidence_warnings = write_candidate_evidence_figures(
                    run_dir=run_dir, candidates=evidence.candidates, features=evidence.features,
                    reference_expression=evidence.reference_expression,
                    cross_fold_predictions=evidence.model_predictions,
                    trait_name=evidence.trait_name, orthogroup_annotations=evidence.annotations,
                    parallel_workers=resolved.runtime.n_jobs,
                    timing_recorder=timing_recorder, evidence_context="predict",
                    probability_threshold=bundle.threshold_fixed,
                    model_input_standardized=bundle.feature_scaling == "standard",
                )
        except FigureError as exc:
            raise typer.BadParameter(str(exc)) from exc
        predict_warnings.extend(evidence_warnings)
    contrast_group_col = resolved.dataset.metadata.contrast_group_col
    if tree_path is not None:
        try:
            from phenoradar.bundle import bundle_preprocess_entries
            from phenoradar.interpret import ModelFeatureEntry, build_interpretation_tables

            interpretation = build_interpretation_tables([
                ModelFeatureEntry(entry.feature_names, model, "final_refit")
                for entry, model in zip(bundle_preprocess_entries(bundle), bundle.models,
                                        strict=True)
            ])
            with use_figure_settings(resolved.report.figures, group_col=contrast_group_col):
                tree_warnings = write_predict_tree_prediction_artifacts(
                    run_dir=run_dir,
                    tree_path=Path(tree_path),
                    metadata_path=(
                        Path(resolved.dataset.metadata.path)
                        if resolved.dataset.metadata.path is not None
                        else None
                    ),
                    sample_id_col=resolved.dataset.metadata.sample_id_col,
                    tpm_sample_id_col=resolved.dataset.orthogroup_tpm.sample_id_col,
                    trait_state_col=resolved.dataset.metadata.trait_state_col,
                    group_col=contrast_group_col or "group_id",
                    pred_predict=pred_predict,
                    tpm_path=Path(resolved.dataset.orthogroup_tpm.path),
                    feature_col=resolved.dataset.orthogroup_tpm.orthogroup_col,
                    value_col=resolved.dataset.orthogroup_tpm.value_col,
                    feature_importance=interpretation.feature_importance,
                    coefficients=interpretation.coefficients,
                    feature_limit=resolved.report.figures.top_features,
                    orthogroup_annotations=bundle.orthogroup_annotations,
                    preserve_missing=bundle.missing_expression_method == "neutral",
                    zero_as_missing=bundle.zero_as_missing,
                )
        except TreePredictionError as exc:
            raise typer.BadParameter(str(exc)) from exc
        predict_warnings.extend(tree_warnings)
    timing_recorder.record_since(figures_started, scope="predict", stage="figure_generation")
    _log("Collect provenance metadata.")
    try:
        input_files = collect_input_files(
            [
                *config_paths,
                *evidence.input_paths,
                *(
                    []
                    if resolved.dataset.metadata.path is None
                    else [Path(resolved.dataset.metadata.path)]
                ),
                Path(resolved.dataset.orthogroup_tpm.path),
                *([] if tree_path is None else [Path(tree_path)]),
                model_bundle / "bundle_manifest.json",
            ]
        )
        payload_sha = bundle_payload_sha256(model_bundle)
    except ProvenanceError as exc:
        raise typer.BadParameter(str(exc)) from exc
    build_meta = phenoradar_build_snapshot()
    environment = runtime_environment_snapshot()
    timing_recorder.record_since(predict_started, scope="predict", stage="total")
    runtime_tables_dir = _stage_tables_dir(run_dir, "runtime")
    timing_recorder.to_frame().write_csv(
        runtime_tables_dir / "timing.tsv", separator="\t", float_precision=8, null_value="NA"
    )
    end_time = datetime.now(UTC)
    metadata_path = run_dir / "run_metadata.json"
    _write_metadata(
        run_dir,
        payload={
            "command": "predict",
            "execution_stage": "predict",
            "status": "predict_completed",
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_sec": (end_time - start_time).total_seconds(),
            "seed_policy": {"prediction": "deterministic_from_bundle"},
            "runtime_n_jobs": resolved.runtime.n_jobs,
            "timing": {
                "artifact_path": "runtime/tables/timing.tsv",
                "clock": "time.perf_counter",
                "parallel_intervals_may_overlap": True,
            },
            "model_bundle_path": str(model_bundle),
            "model_bundle_manifest_sha256": bundle.manifest_sha256,
            "model_bundle_payload_sha256": payload_sha,
            "bundle_source_run_id": bundle.source_run_id,
            "bundle_source_run_dir": str(bundle.manifest.get("source_run_dir", "unknown")),
            "bundle_source_provenance_schema_version": bundle.manifest.get(
                "source_provenance_schema_version"
            ),
            "bundle_source_phenoradar_version": bundle.manifest.get("source_phenoradar_version"),
            "bundle_source_git_commit": bundle.manifest.get("source_git_commit"),
            "input_files": input_files,
            "environment": environment,
            "warnings": predict_warnings,
            **build_meta,
        },
    )
    _log(f"Metadata written: {metadata_path}.")
    _emit_warning_summary(
        "predict",
        predict_warnings,
        metadata_path=metadata_path,
        start_time=start_time,
    )
    typer.echo(
        f"Wrote predict artifacts at {run_dir} "
        "(resolved_config.yml, inference/tables/prediction_inference.tsv, "
        "inference/figures/, "
        f"run_metadata.json; warnings={len(predict_warnings)}).",
    )
    _log("Completed.")


@app.command()
def report(
    run_dir: ReportRunDirArg = None,
    runs_root: ReportRunsRootArg = None,
    glob_pattern: Annotated[
        str,
        typer.Option(
            "--glob",
            help="Glob pattern when scanning --runs-root.",
        ),
    ] = "*",
    latest: Annotated[
        int | None,
        typer.Option(
            "--latest",
            min=1,
            help="Include only latest N run directories after glob expansion.",
        ),
    ] = None,
    primary_metric: Annotated[
        PrimaryMetric,
        typer.Option(
            "--primary-metric",
            help="Metric used for ranking.",
        ),
    ] = "mcc",
    aggregate_scope: Annotated[
        AggregateScope,
        typer.Option(
            "--aggregate-scope",
            help="Aggregate scope in metrics_cv.tsv used for ranking.",
        ),
    ] = "macro",
    include_stage: Annotated[
        IncludeStage,
        typer.Option(
            "--include-stage",
            help="Stage filter for selected runs.",
        ),
    ] = "all",
    output_format: Annotated[
        OutputFormat,
        typer.Option(
            "--output-format",
            help="Report output format.",
        ),
    ] = "tsv",
    figure_format: Annotated[
        Literal["pdf", "svg", "both"],
        typer.Option("--figure-format", help="Figure format."),
    ] = DEFAULT_FIGURE_FORMATS[0],
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Fail on missing/invalid run artifacts instead of warn-and-skip.",
        ),
    ] = False,
    allow_mixed_experiments: Annotated[
        bool,
        typer.Option(
            "--allow-mixed-experiments",
            help="Allow ranking runs with different or unknown experiment fingerprints.",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            file_okay=False,
            dir_okay=True,
            help="Output directory for report artifacts.",
        ),
    ] = None,
    verbose: VerboseArg = False,
    quiet: QuietArg = False,
) -> None:
    """Generate cross-run comparison reports."""
    start_time = datetime.now(UTC)
    log_verbosity = _resolve_log_verbosity(verbose=verbose, quiet=quiet)
    _progress_log(
        "report",
        "Start report generation.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )
    try:
        run_dir_values = [] if run_dir is None else run_dir
        output_dir = out if out is not None else _build_report_dir()
        _progress_log(
            "report",
            f"Generate report artifacts into {output_dir}.",
            start_time=start_time,
            log_verbosity=log_verbosity,
        )
        formats: tuple[FigureFormat, ...] = (
            ("pdf", "svg") if figure_format == "both" else (figure_format,)
        )
        with use_figure_formats(formats):
            generate_report(
                run_dirs=run_dir_values,
                runs_root=runs_root,
                run_glob=glob_pattern,
                latest=latest,
                options=ReportOptions(
                    primary_metric=primary_metric,
                    aggregate_scope=aggregate_scope,
                    include_stage=include_stage,
                    output_format=output_format,
                    strict=strict,
                    run_glob=glob_pattern,
                    latest=latest,
                    allow_mixed_experiments=allow_mixed_experiments,
                ),
                output_dir=output_dir,
            )
    except ReportError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit_report_summary(output_dir=output_dir, start_time=start_time, log_verbosity=log_verbosity)
    _emit_report_warning_summary(output_dir=output_dir, start_time=start_time)
    typer.echo(
        f"Wrote report artifacts at {output_dir} "
        "(report_manifest.json, report_runs.tsv, report_ranking.tsv, report_warnings.tsv)."
    )
    _progress_log(
        "report",
        "Completed.",
        start_time=start_time,
        log_verbosity=log_verbosity,
    )


@app.command("prepare-site-references")
def prepare_site_references_command(
    run_dir: Annotated[Path, typer.Option("--run-dir", exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option("--out", help="New frozen candidate JSON catalog.")],
    orthodb_release: Annotated[
        str | None,
        typer.Option("--orthodb-release", help="Exact release for OrthoDB references, e.g. v12.2."),
    ] = None,
    scope: Annotated[str, typer.Option("--scope", help="final or cv.")] = "final",
    orthogroup: Annotated[list[str] | None, typer.Option("--orthogroup")] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(
        "runs/.phenoradar_cache/site_resources"
    ),
    og2genes: Annotated[Path | None, typer.Option("--og2genes", exists=True)] = None,
    gene_xrefs: Annotated[Path | None, typer.Option("--gene-xrefs", exists=True)] = None,
    pdb_query_fasta: Annotated[
        Path | None,
        typer.Option("--pdb-query-fasta", exists=True, dir_okay=False,
                     help="Search RCSB with one ungapped protein FASTA record per OG."),
    ] = None,
    offline: Annotated[bool, typer.Option("--offline")] = False,
) -> None:
    """Freeze reference candidates from PDB sequence search or OrthoDB."""
    from phenoradar.site_reference import _run_inputs, _run_orthodb_release, selected_sites
    from phenoradar.site_reference_resources import (
        ResourceCache,
        SiteAnnotationError,
        prepare_reference_catalog,
    )

    try:
        config, _, _ = _run_inputs(run_dir)
        sites = selected_sites(run_dir, scope)
        names = sorted(set(sites["orthogroup"]))
        if pdb_query_fasta is not None and orthogroup is None:
            from phenoradar.site_reference_resources import read_fasta

            orthogroup = list(read_fasta(pdb_query_fasta.read_text()))
        if orthogroup:
            if set(orthogroup) - set(names):
                raise SiteAnnotationError("Requested OG has no selected sites in this scope.")
            names = sorted(set(orthogroup))
        cache = ResourceCache(cache_dir, offline=offline)
        if pdb_query_fasta is None:
            if orthodb_release is None:
                raise SiteAnnotationError("Set --orthodb-release for an OrthoDB catalog.")
            prepare_reference_catalog(
                orthogroups=names, release=orthodb_release, out=out, cache=cache,
                members=og2genes, xrefs=gene_xrefs,
            )
        else:
            from phenoradar.site_pdb_search import prepare_pdb_catalog

            if og2genes is not None or gene_xrefs is not None:
                raise SiteAnnotationError("Membership and cross-reference dumps require OrthoDB.")
            release = _run_orthodb_release(config, orthodb_release, required=False)
            prepare_pdb_catalog(
                orthogroups=names, release=release, queries=pdb_query_fasta,
                out=out, cache=cache,
            )
    except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote frozen reference candidates: {out}")


@app.command("annotate-sites")
def annotate_sites_command(
    run_dir: Annotated[Path, typer.Option("--run-dir", exists=True, file_okay=False)],
    catalog: Annotated[Path, typer.Option("--catalog", exists=True, dir_okay=False)],
    out: Annotated[
        Path, typer.Option("--out", help="New annotation directory; never overwritten.")
    ],
    scope: Annotated[str, typer.Option("--scope", help="final or cv.")] = "final",
    orthogroup: Annotated[list[str] | None, typer.Option("--orthogroup")] = None,
    orthodb_release: Annotated[str | None, typer.Option("--orthodb-release")] = None,
    policy: Annotated[Path | None, typer.Option("--policy", exists=True, dir_okay=False)] = None,
    sites: Annotated[
        Path | None,
        typer.Option("--sites", exists=True, dir_okay=False,
                     help="TSV with orthogroup, alignment_pos_1based, and optional required."),
    ] = None,
    reference_overrides: Annotated[
        Path | None, typer.Option("--reference-overrides", exists=True)
    ] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(
        "runs/.phenoradar_cache/site_resources"
    ),
    mafft_exe: Annotated[str, typer.Option("--mafft-exe")] = "mafft",
    pymol_exe: Annotated[str, typer.Option("--pymol-exe")] = "pymol",
    render: Annotated[bool, typer.Option("--render/--no-render")] = True,
    offline: Annotated[bool, typer.Option("--offline")] = False,
) -> None:
    """Map completed AA/combined results to references and PyMOL/six-view PDF structures."""
    from phenoradar.site_reference import ReferencePolicy, annotate_sites
    from phenoradar.site_reference_resources import ResourceCache

    try:
        values = {} if policy is None else json.loads(policy.read_text())
        annotate_sites(
            run=run_dir,
            catalog=catalog,
            out=out,
            scope=scope,
            orthogroups=orthogroup,
            policy=ReferencePolicy(**values),
            cache=ResourceCache(cache_dir, offline=offline),
            mafft=mafft_exe,
            pymol=pymol_exe,
            render=render,
            overrides=reference_overrides,
            orthodb_release=orthodb_release,
            sites_path=sites,
        )
    except (ValueError, TypeError, OSError, pl.exceptions.PolarsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote site annotations: {out}")


if __name__ == "__main__":
    app()
