"""Expression blocks for joint expression/amino-acid LASSO models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from phenoradar.config import AppConfig
from phenoradar.cv import (
    CVError,
    ExpressionMatrixBuilder,
    FeatureScaler,
    _apply_expression_transform_for_config,
    _config_with_fitted_pseudocount,
    _fit_expression_pseudocount,
    _preprocess_fold_with_counts,
    apply_feature_scaling,
)


class ExpressionInput:
    """Reuse the existing validated disk cache and bounded selected target matrices.

    Only the training pool determines the candidate feature axis. Target rows
    are materialized later, with the union of fitted expression features.
    """

    def __init__(self, config: AppConfig, all_species: list[str], training: list[str]) -> None:
        self.builder: ExpressionMatrixBuilder | None = ExpressionMatrixBuilder(config)
        self._shared_training: TemporaryDirectory[str] | None = None
        self.caches: list[tuple[dict[str, int], dict[str, int], np.ndarray]] = []
        self.features: list[str] = []
        self.og_counts: dict[str, int] = {}
        try:
            self.builder.cache_species(all_species)
            self.present = set(
                self.builder._collect_expression(
                    self.builder._long_scan_for_species(all_species).select("__species").unique()
                )["__species"].to_list()
            )
            missing = sorted(set(training) - self.present)
            if missing:
                raise CVError(
                    "Combined training requires expression for every training species; missing: "
                    + ", ".join(missing[:10])
                )
            if training:
                matrix, self.features = self.builder.build_matrix(training)
                self._cache(training, self.features, matrix)
                if config.preprocess.expression.expression_transform.pseudocount == "auto":
                    self.og_counts = self.builder.orthogroup_counts(training)
        except BaseException:
            self.close()
            raise

    def _cache(self, species: list[str], features: list[str], matrix: np.ndarray) -> None:
        self.caches.append((
            {s: i for i, s in enumerate(species)},
            {f: j for j, f in enumerate(features)},
            matrix,
        ))

    def matrix(self, species: list[str], features: list[str] | None = None) -> np.ndarray:
        names = self.features if features is None else features
        for rows, columns, matrix in self.caches:
            if all(s in rows for s in species) and all(f in columns for f in names):
                return np.asarray(
                    matrix[np.ix_([rows[s] for s in species], [columns[f] for f in names])]
                )
        result = np.full((len(species), len(names)), np.nan)
        available = [s for s in species if s in self.present]
        if available:
            if self.builder is None:
                raise CVError("Combined CV worker requested expression outside its training cache")
            values, _ = self.builder.build_matrix(available, names)
            rows = {s: i for i, s in enumerate(species)}
            result[[rows[s] for s in available]] = values
        self._cache(species, names, result)
        return result

    def worker_snapshot(self) -> dict[str, Any]:
        """Share the training matrix through a read-only file instead of IPC copies."""
        if self._shared_training is None:
            rows, columns, matrix = self.caches[0]
            directory = TemporaryDirectory(prefix="phenoradar-combined-")
            path = Path(directory.name) / "training.npy"
            try:
                np.save(path, matrix, allow_pickle=False)
                mapped = np.load(path, mmap_mode="r", allow_pickle=False)
            except BaseException:
                directory.cleanup()
                raise
            self.caches[0] = rows, columns, mapped
            self._shared_training = directory
        rows, columns, _ = self.caches[0]
        return {"features": self.features, "present": self.present, "og_counts": self.og_counts,
                "training": (rows, columns, Path(self._shared_training.name) / "training.npy")}

    @classmethod
    def from_worker_snapshot(cls, snapshot: dict[str, Any]) -> ExpressionInput:
        source = object.__new__(cls)
        source.builder = None
        source._shared_training = None
        source.features = snapshot["features"]
        source.present = snapshot["present"]
        source.og_counts = snapshot["og_counts"]
        rows, columns, path = snapshot["training"]
        source.caches = [(rows, columns, np.load(path, mmap_mode="r", allow_pickle=False))]
        return source

    def close(self) -> None:
        self.caches.clear()
        if self._shared_training is not None:
            self._shared_training.cleanup()
            self._shared_training = None
        if self.builder is not None:
            self.builder.close()

    def __enter__(self) -> ExpressionInput:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


@dataclass
class ExpressionTransform:
    config: AppConfig
    orthogroups: list[str]
    scaler: FeatureScaler

    @property
    def features(self) -> list[str]:
        return [json.dumps(["expression", og], separators=(",", ":")) for og in self.orthogroups]

    def transform(
        self, source: ExpressionInput, species: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = source.matrix(species, self.orthogroups)
        values = _apply_expression_transform_for_config(self.config, raw)
        observed = np.isfinite(values)
        return (
            apply_feature_scaling(
                values, self.scaler, self.config.preprocess.expression.feature_scaling.method
            ),
            observed,
        )

    def schema(self) -> list[dict[str, Any]]:
        return [
            {"feature": f, "modality": "expression", "orthogroup": og,
             "alignment_pos_1based": None, "residue": None}
            for f, og in zip(self.features, self.orthogroups, strict=True)
        ]


def fit_expression(
    config: AppConfig,
    source: ExpressionInput,
    species: list[str],
    y: np.ndarray,
    pairs: np.ndarray,
    warnings: list[str],
    *,
    audit: bool = True,
    split_groups_train: np.ndarray | None = None,
) -> tuple[ExpressionTransform, np.ndarray, dict[str, int], list[dict[str, Any]]]:
    if config.preprocess.expression.expression_transform.pseudocount == "auto":
        og_counts = np.asarray([source.og_counts.get(name, 0) for name in species])
        config = _config_with_fitted_pseudocount(config, _fit_expression_pseudocount(og_counts))
    raw = source.matrix(species)
    scores: list[dict[str, Any]] = []
    train, _, names, counts, scaler = _preprocess_fold_with_counts(
        config, raw, np.empty((0, len(source.features))), source.features,
        y_train=y, groups_train=pairs, warnings=warnings,
        ranked_feature_score_rows=scores if audit else None,
        split_groups_train=split_groups_train,
    )
    return (
        ExpressionTransform(config.model_copy(deep=True), names, scaler), train,
        dict(vars(counts)), scores,
    )
