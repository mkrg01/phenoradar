"""Score external errors and discovery species with the frozen outer-fold models."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy.special import expit

from phenoradar.amino_acid import (
    ALPHABET,
    PREDICTION_BATCH_SIZE,
    AASite,
    AATransform,
    AlignmentStore,
)
from phenoradar.amino_acid_evidence import EvidenceError, _effects, _read, _targets
from phenoradar.amino_acid_prediction import prediction_members
from phenoradar.config import AppConfig
from phenoradar.cv import _fold_ids, _mean_probability
from phenoradar.table_io import read_predictions

if TYPE_CHECKING:
    from phenoradar.amino_acid_run import AAMember

FOLD_TABLES = {
    "inference": "prediction_inference_by_fold.tsv",
    "external_test": "species_model_probabilities.tsv",
}


@dataclass(frozen=True)
class _Predictor:
    transform: AATransform
    beta: np.ndarray
    intercept: float
    sample_set_id: int
    candidate_index: int

    def predict(self, store: AlignmentStore, species: list[str]) -> np.ndarray:
        prob = np.empty(len(species))
        for start in range(0, len(species), PREDICTION_BATCH_SIZE):
            batch = species[start:start + PREDICTION_BATCH_SIZE]
            matrix = self.transform.matrix(store, batch)
            prob[start:start + len(batch)] = expit(matrix @ self.beta + self.intercept)
        if not np.isfinite(prob).all():
            raise EvidenceError("Non-finite fold probability")
        return prob


def outer_predictors(members: list[AAMember]) -> dict[str, list[_Predictor]]:
    """Retain the fitted centering and pre-ranking representative masks."""
    folds: dict[str, list[_Predictor]] = defaultdict(list)
    for m in prediction_members(members):
        folds[m.scope.removeprefix("outer_fold_")].append(_Predictor(
            m.transform, m.model.coef_, float(m.model.intercept_),
            m.sample_set_id, m.candidate.candidate_index,
        ))
    return dict(folds)


def _load_predictors(config: AppConfig, directory: Path) -> dict[str, list[_Predictor]]:
    """Recover nonzero sites with every training state, including zero coefficients."""
    if config.preprocess.amino_acid.aggregation == "best_covered":
        raise EvidenceError("Legacy best_covered runs lack the frozen fold scoring masks")
    models = pl.read_parquet(directory / "report_models.parquet").sort("model_id")
    groups = _effects(directory).partition_by(
        ["scope", "sample_set_id", "candidate_index"], as_dict=True)
    predictors: dict[str, list[_Predictor]] = defaultdict(list)
    for m in models.iter_rows(named=True):
        if (m["aggregation"] != config.preprocess.amino_acid.aggregation
                or m["n_expression_features"]):
            raise EvidenceError("Saved model does not match the amino-acid configuration")
        key = m["scope"], m["sample_set_id"], m["candidate_index"]
        effects = groups.pop(key, None)
        sites: list[AASite] = []
        weights = []
        if effects is not None:
            by_site = effects.partition_by(["orthogroup", "alignment_pos_1based"], as_dict=True)
            for (og, pos), rows in by_site.items():
                site = AASite(og, int(pos) - 1, 0., 0, 0, 0.)
                beta = np.zeros(len(ALPHABET))
                for aa, coefficient, mean in rows.select(
                    "residue", "coefficient", "training_mean"
                ).iter_rows():
                    index = ALPHABET.index(aa)
                    if site.known[index]:
                        raise EvidenceError("Duplicate saved amino-acid state")
                    site.known[index] = True
                    site.mean[index] = mean
                    beta[index] = coefficient
                site.active = beta != 0
                if not np.isclose(site.mean.sum(), 1., atol=1e-6, rtol=0):
                    raise EvidenceError("Incomplete training frequencies in saved fold")
                sites.append(site)
                weights.extend(beta[site.active])
        if not np.isclose(np.abs(weights).sum(), m["amino_acid_l1"], atol=1e-12, rtol=1e-12):
            raise EvidenceError("Saved fold coefficients are incomplete")
        transform = AATransform(config.preprocess.amino_acid, sites, [])
        predictors[str(m["fold_id"])].append(_Predictor(
            transform, np.array(weights, dtype=float), float(m["intercept"]),
            m["sample_set_id"], m["candidate_index"],
        ))
    if groups:
        raise EvidenceError("Unmatched saved fold coefficients")
    return dict(predictors)


def _check_prediction(store: AlignmentStore, members: list[_Predictor],
                      saved: pl.DataFrame) -> float:
    samples = saved["species"].to_list()
    actual = _mean_probability([m.predict(store, samples) for m in members])
    delta = float(np.max(np.abs(actual - saved["prob"].to_numpy())))
    if not np.isfinite(delta) or delta > 1e-8:
        raise EvidenceError(f"Recovered model does not reproduce saved probabilities ({delta})")
    return delta


def _score_folds(store: AlignmentStore, folds: dict[str, list[_Predictor]],
                 inference: list[str], external: list[str]) -> dict[str, pl.DataFrame]:
    """Average discovery probabilities within a fold. Retain external members separately."""
    means, individual = [], []
    for fold, members in folds.items():
        if inference:
            probabilities = _mean_probability([m.predict(store, inference) for m in members])
            means.append(pl.DataFrame({
                "fold_id": fold, "species": inference, "prob": probabilities,
            }))
        if external:
            for index, member in enumerate(members):
                individual.append(pl.DataFrame({
                    "species": external, "prob": member.predict(store, external),
                    "fold_id": fold, "model_index": index,
                    "sample_set_id": member.sample_set_id,
                    "candidate_index": member.candidate_index,
                }))
    result = {}
    if means:
        result["inference"] = pl.concat(means).sort("fold_id", "species")
    if individual:
        result["external_test"] = pl.concat(individual).sort("species", "fold_id", "model_index")
    return result


def fold_predictions(run_dir: Path, store: AlignmentStore,
                     folds: dict[str, list[_Predictor]]) -> dict[str, pl.DataFrame]:
    manifest = _read(run_dir / "split/tables/split_manifest.tsv")
    if set(folds) != set(_fold_ids(manifest)):
        raise EvidenceError("Outer models and split folds disagree")
    inference = manifest.filter(pl.col("pool") == "discovery_inference")["species"].unique()
    external: list[str] = []
    path = run_dir / "external_test/tables/prediction_external_test.tsv"
    if path.is_file():
        external = _targets(read_predictions(path), "external_test")["species"].to_list()
    return _score_folds(store, folds, sorted(inference.to_list()), external)


def recover_fold_predictions(run_dir: Path, config: AppConfig, *,
                             cache_dir: Path | None = None) -> dict[str, pl.DataFrame]:
    """Recover legacy frequency-mode folds only after verifying inputs and original scores."""
    from phenoradar.amino_acid_run import _verify_axes

    if config.feature_mode != "amino_acid":
        raise EvidenceError("Recovering fold predictions requires amino_acid mode")
    cv, model = run_dir / "cv/tables", run_dir / "model/tables"
    folds = _load_predictors(config, cv)
    final = _load_predictors(config, model)["final_refit"]
    members = [*final, *(m for group in folds.values() for m in group)]
    needed = {s.orthogroup for m in members for s in m.transform.sites}
    axes = _read(model / "alignment_inputs.tsv")
    if not needed:
        needed.add(axes["orthogroup"][0])
    sequence = config.dataset.amino_acid
    metadata = config.dataset.metadata
    species = (pl.read_csv(metadata.path, separator="\t")[metadata.sample_id_col]
               .cast(pl.String).str.strip_chars().to_list())
    weighted = config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
    with AlignmentStore(
        Path(sequence.alignment_dir or ""), species, only_orthogroups=needed,
        sequence_tpm_path=sequence.sequence_tpm_path if weighted else None,
        sequence_tpm_cache_dir=cache_dir, cache_frequencies=True,
    ) as store:
        _verify_axes(store, dict(axes.select("orthogroup", "sha256").iter_rows()))
        if weighted:
            hashes = set(_read(model / "sequence_tpm_input.tsv")["sha256"])
            if store.tpm_identity is None or hashes != {store.tpm_identity["sha256"]}:
                raise EvidenceError("Sequence TPM differs from the completed run")
        validation = read_predictions(cv / "prediction_cv.tsv")
        max_error = max(_check_prediction(
            store, group, validation.filter(pl.col("fold_id") == fold),
        ) for fold, group in folds.items())
        print(f"Verified {len(validation)} held-out predictions, maximum error {max_error:.3g}")
        for stage in FOLD_TABLES:
            path = run_dir / stage / "tables" / f"prediction_{stage}.tsv"
            if path.is_file():
                saved = read_predictions(path)
                delta = _check_prediction(store, final, saved)
                print(f"Verified {len(saved)} {stage} refit predictions, maximum error {delta:.3g}")
        return fold_predictions(run_dir, store, folds)
