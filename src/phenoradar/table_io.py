"""Machine-readable report tables shared by the feature modes."""

import csv
from pathlib import Path

import polars as pl
import polars.selectors as cs

from phenoradar.metrics import FIXED_PROBABILITY_THRESHOLD_VALUE, binary_probability_metrics


def write_tsv(frame: pl.DataFrame, path: Path) -> None:
    """Keep floating-point precision and use NA for missing values."""
    frame.with_columns(cs.float().fill_nan(None)).write_csv(
        path, separator="\t", null_value="NA",
    )


def write_predictions(frame: pl.DataFrame, path: Path) -> None:
    """Export the same prediction columns from each mode and stage."""
    frame = frame.rename({"species": "sample_id"})
    if "label" in frame.columns:
        frame = frame.rename({"label": "true_label"})
    if "true_label" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.Int64).alias("true_label"))
    if "pred_label_fixed_threshold" not in frame.columns:
        frame = frame.with_columns(
            (pl.col("prob").fill_nan(None) >= FIXED_PROBABILITY_THRESHOLD_VALUE).cast(pl.Int64)
            .alias("pred_label_fixed_threshold")
        )
    core = ["sample_id", "true_label", "prob", "pred_label_fixed_threshold"]
    write_tsv(frame.select(*core, pl.exclude(core)), path)


def write_cv_predictions(
    frame: pl.DataFrame, directory: Path, *, holdout_manifest: pl.DataFrame | None = None,
) -> None:
    """Report each validation group separately without turning it into another fit."""
    if holdout_manifest is not None:
        groups = holdout_manifest.filter(pl.col("pool") == "validation").select(
            "species", "group_id"
        )
        frame = frame.drop("group_id", strict=False).join(
            groups, on="species", how="left", validate="1:1"
        )
        if frame.height != groups.height or frame["group_id"].null_count():
            raise ValueError("Fixed holdout predictions do not match validation samples")
        rows = []
        for subset in frame.partition_by("group_id"):
            labels = subset["label"].to_numpy()
            scores = binary_probability_metrics(
                labels, subset["prob"].to_numpy(), threshold=FIXED_PROBABILITY_THRESHOLD_VALUE
            )
            positives = int(labels.sum())
            for metric, value in scores.items():
                rows.append({
                    "group_id": subset["group_id"][0], "metric": metric, "metric_value": value,
                    "n_pos": positives, "n_neg": len(labels) - positives,
                })
        write_tsv(pl.DataFrame(rows).sort(["group_id", "metric"]),
                  directory / "metrics_by_validation_group.tsv")
    write_predictions(frame, directory / "prediction_cv.tsv")


def read_predictions(path: Path) -> pl.DataFrame:
    """Load a prediction table for analysis code that uses species as the join key."""
    with path.open(encoding="utf-8", newline="") as handle:
        columns = next(csv.reader(handle, delimiter="\t"))
    types = {
        "sample_id": pl.String, "true_label": pl.Int64, "prob": pl.Float64,
        "pred_label_fixed_threshold": pl.Int64, "pred_label_selective": pl.Int64,
        "uncertainty_std": pl.Float64, "information_coverage": pl.Float64,
        "abstention_threshold": pl.Float64, "fold_id": pl.String, "group_id": pl.String,
    }
    return pl.read_csv(
        path, separator="\t",
        schema_overrides={name: types[name] for name in columns if name in types},
        null_values={
            name: "NA" for name in columns
            if name not in {"sample_id", "fold_id", "group_id"}
        },
    ).rename({"sample_id": "species"})
