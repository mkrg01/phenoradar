"""Local evidence from completed amino-acid runs, without refitting or loading a bundle."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from phenoradar.abstention import abstention_summary
from phenoradar.config import AppConfig, load_and_resolve_config
from phenoradar.cv import _fold_ids
from phenoradar.figure_runtime import use_figure_settings
from phenoradar.orthodb import orthodb_annotations_path
from phenoradar.orthogroup_annotation import load_orthogroup_annotations
from phenoradar.phylogenetic_imputation import (
    PhylogeneticImputationArtifacts,
    add_phylogenetic_evidence,
)
from phenoradar.table_io import read_predictions, write_tsv

_SITE = ["orthogroup", "alignment_pos_1based"]
_SAMPLE = ["scope", "sample_set_id"]
_MODEL = [*_SAMPLE, "candidate_index"]
_TARGET = ["scope", "species"]
_COORD = [*_SAMPLE, "species", *_SITE]
_FEATURE = [*_TARGET, *_SITE]


class EvidenceError(ValueError):
    """The saved tables cannot explain the recorded prediction."""


def _read(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator="\t", infer_schema_length=10000,
                       schema_overrides={k: pl.String for k in
                                         ["species", "fold_id", "group_id", "orthogroup"]})


def _targets(frame: pl.DataFrame, stage: str) -> pl.DataFrame:
    if stage == "cv":
        frame = frame.with_columns(("outer_fold_" + pl.col("fold_id")).alias("scope"))
    else:
        frame = frame.with_columns(pl.lit("final_refit").alias("scope"))
    frame = frame.with_columns(pl.col("pred_label_fixed_threshold").alias("pred_label"))
    if stage == "inference":
        return frame.filter((pl.col("decision_status") == "accepted")
                            & (pl.col("pred_label_selective") == 1)).sort(
            ["prob", "species"], descending=[True, False])
    positive = pl.col("true_label") == 1
    return (frame.filter(pl.col("true_label").is_in([0, 1])
                         & (pl.col("true_label") != pl.col("pred_label")))
            .with_columns(
                pl.when(positive).then(pl.lit("FN")).otherwise(pl.lit("FP"))
                .alias("confusion_group"),
                (-pl.when(positive).then(pl.col("prob")).otherwise(1 - pl.col("prob"))
                 .clip(1e-15, 1.).log()).alias("log_loss"),
            ).sort(["confusion_group", "log_loss", "species"], descending=[False, True, False]))


def _training(directory: Path, manifest: pl.DataFrame, scopes: list[str]) -> pl.DataFrame:
    """Use the actual training members without re-sampling or re-reading metadata."""
    path = directory / "training_group_subsets.tsv"
    if not path.is_file():
        raise EvidenceError("Missing training group audit")
    audit = _read(path).filter(pl.col("scope").is_in(scopes))
    if "sampled_species_json" not in audit.columns:
        raise EvidenceError("Training group audit does not identify sampled species")
    sampled = (
        audit.filter(pl.col("selected"))
        .select("scope", "group_id",
                pl.col("sampled_species_json").str.json_decode(pl.List(pl.String)).alias("species"))
        .explode("species")
    )
    if set(sampled["scope"]) != set(scopes) or sampled.select(_TARGET).is_duplicated().any():
        raise EvidenceError("Missing or duplicate sampled training members")
    if scopes == ["final_refit"]:
        pool = (manifest.filter(pl.col("pool").is_in(["train", "validation"]))
                .with_columns(pl.lit("final_refit").alias("scope")))
    else:
        pool = (manifest.filter(pl.col("pool") == "train")
                .with_columns(("outer_fold_" + pl.col("fold_id")).alias("scope")))
    keys = [*_TARGET, "group_id"]
    observed = sampled.join(pool.select(*keys, "label").unique(), on=keys)
    if observed.height != sampled.height:
        raise EvidenceError("Sampled training members disagree with the split manifest")
    # Each study repeat fits one sampled set per scope.
    return observed.select(*_TARGET, "label", pl.lit(0, dtype=pl.Int64).alias("sample_set_id"))


def _frequencies(path: Path, keys: pl.DataFrame, weighted: bool) -> pl.DataFrame:
    """Count canonical residues only. A non-callable site has no frequency rows."""
    if not path.exists():
        return pl.DataFrame(schema={
            "scope": pl.String, "sample_set_id": pl.Int64, "species": pl.String,
            "orthogroup": pl.String, "alignment_pos_1based": pl.Int64,
            "residue": pl.String, "frequency": pl.Float64,
        })
    weight = pl.col("site_tpm_fraction") if weighted else pl.lit(1.)
    matches = (pl.scan_csv(path, separator="\t", schema_overrides={
        "species": pl.String, "orthogroup": pl.String, "residue": pl.String,
        "scope": pl.String, "sample_set_id": pl.Int64, "alignment_pos_1based": pl.Int64,
    }).filter(pl.col("is_canonical") & (weight > 0))
        .join(keys.lazy(), on=keys.columns, how="semi")
        .select(*_COORD, "residue", weight.alias("weight"))
        .group_by(*_COORD, "residue").agg(pl.col("weight").sum()).collect(engine="streaming"))
    # The predictor stores normalized compositions in float32 before centering.
    return matches.with_columns(
        (pl.col("weight") / pl.col("weight").sum().over(_COORD))
        .cast(pl.Float32).cast(pl.Float64).alias("frequency")
    ).drop("weight")


def _effects(directory: Path) -> pl.DataFrame:
    path = directory / "amino_acid_site_effects.tsv"
    if path.exists():
        return _read(path).select(*_MODEL, *_SITE, "residue", "coefficient", "training_mean")
    return pl.DataFrame(schema={
        "scope": pl.String, "sample_set_id": pl.Int64, "candidate_index": pl.Int64,
        "orthogroup": pl.String, "alignment_pos_1based": pl.Int64, "residue": pl.String,
        "coefficient": pl.Float64, "training_mean": pl.Float64,
    })


def _score(targets: pl.DataFrame, models: pl.DataFrame, effects: pl.DataFrame,
           raw: pl.DataFrame, limit: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Reconstruct centered member logits, then average probabilities as in predict_members."""
    joined = (targets.select(_TARGET).join(models, on="scope")
              .select(*_MODEL, "model_id", "species", "intercept"))
    key = [*_TARGET, "model_id"]
    rows = (joined.join(effects, on=_MODEL)
            .join(raw, on=[*_COORD, "residue"], how="left")
            .with_columns(pl.col("frequency").fill_null(0.)))
    mass = pl.col("frequency").sum().over(*key, *_SITE)
    rows = rows.with_columns(
        pl.when((mass - 1.).abs() <= 1e-7).then(1.).otherwise(mass).alias("known_mass"))
    # Novel-residue and missing mass have neutral model input.
    rows = rows.with_columns(
        ((pl.col("frequency") - pl.col("known_mass") * pl.col("training_mean"))
         * pl.col("coefficient")).alias("effect"))
    sites = rows.group_by(*key, *_SITE).agg(pl.col("effect").sum().alias("contribution"))
    members = (joined.join(sites.group_by(key).agg(
        pl.col("contribution").sum().alias("feature_sum")), on=key, how="left")
        .with_columns(pl.col("feature_sum").fill_null(0.))
        .sort([*_TARGET, "model_id"]))
    scores = members["intercept"].to_numpy() + members["feature_sum"].to_numpy()
    members = members.with_columns(pl.Series("prob", expit(scores)))
    summary = targets.join(members.group_by(_TARGET).agg(
        pl.len().alias("n_models"), pl.col("prob").mean().alias("reconstructed_prob"),
        pl.col("prob").min().alias("model_prob_min"), pl.col("prob").max().alias("model_prob_max"),
        pl.col("intercept").mean().alias("linear_score_intercept"),
        pl.col("feature_sum").mean().alias("linear_score_feature_sum"),
    ), on=_TARGET, how="left", maintain_order="left").with_columns(
        pl.lit("log_odds").alias("linear_score_kind"))
    if (summary["reconstructed_prob"].null_count()
            or not np.allclose(summary["prob"], summary["reconstructed_prob"], rtol=0, atol=1e-8)):
        raise EvidenceError("Saved amino-acid effects do not reproduce prediction probabilities")
    # Rank by mean absolute site contribution over ALL members, including omitted zeros.
    c = pl.col("contribution")
    features = (sites.group_by(_FEATURE).agg(
        c.sum().alias("total"), c.abs().sum().alias("absolute"), pl.len().alias("n_selected"))
        .join(summary.select(*_TARGET, "n_models"), on=_TARGET)
        .with_columns((pl.col("total") / pl.col("n_models")).alias("contribution_mean"),
                      (pl.col("absolute") / pl.col("n_models")).alias("contribution_mean_abs"))
        .drop("total", "absolute")
        .sort([*_TARGET, "contribution_mean_abs", *_SITE],
              descending=[False, False, True, False, False])
        .with_columns(pl.col("species").cum_count().over(_TARGET).alias("local_rank"))
        .filter(pl.col("local_rank") <= limit))
    # The displayed state is representative. The bar always includes every state at the site.
    lead = (rows.group_by(*_FEATURE, "residue").agg(pl.col("effect").abs().sum().alias("impact"))
            .sort(["impact", "residue"], descending=[True, False])
            .unique(_FEATURE, keep="first").drop("impact"))
    features = features.join(lead, on=_FEATURE)
    return summary, features, members


def _observations(raw: pl.DataFrame, wanted: pl.DataFrame) -> pl.DataFrame:
    """Keep a zero for an absent state at a callable site, and null for a missing site."""
    return (wanted.join(raw.select(_COORD).unique(), on=_COORD)
            .join(raw, on=[*_COORD, "residue"], how="left")
            .with_columns(pl.col("frequency").fill_null(0.))
            .group_by(*_FEATURE, "residue").agg(pl.col("frequency").mean()))


def _references(config: AppConfig, manifest: pl.DataFrame, directory: Path,
                features: pl.DataFrame, effects: pl.DataFrame,
                raw: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    state = [*_FEATURE, "residue"]
    sets = effects.select(*_SAMPLE, *_SITE).unique()
    wanted = features.select(state).join(sets, on=["scope", *_SITE])
    target = _observations(raw, wanted).rename({"frequency": "target_frequency"})
    # A missing state at an otherwise callable site contributes a zero to the
    # frequency mean. A missing site contributes no observation at all.
    observed = raw.join(wanted.select(_COORD), on=_COORD, how="semi")
    count = observed.group_by(_FEATURE).agg(pl.col("sample_set_id").n_unique().alias("n_sets"))
    dominant = (observed.group_by(state).agg(pl.col("frequency").sum())
                .sort(["frequency", "residue"], descending=[True, False])
                .unique(_FEATURE, keep="first").join(count, on=_FEATURE)
                .select(*_FEATURE, pl.col("residue").alias("target_major_residue"),
                        (pl.col("frequency") / pl.col("n_sets")).alias("target_major_frequency")))
    features = (features.join(target, on=state, how="left")
                .join(dominant, on=_FEATURE, how="left").sort([*_TARGET, "local_rank"]))
    scopes = features["scope"].unique().to_list()
    if not scopes:
        return features, pl.DataFrame()
    training = _training(directory, manifest, scopes)
    query = wanted.drop("species").unique()
    source = _frequencies(directory / "selected_site_sequence_map.tsv",
                          query.drop("residue").unique(),
                          config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency")
    references = query.join(training, on=_SAMPLE)
    observed = _observations(source, references.drop("label"))
    reference = (references.select(*state, "label").unique()
                 .join(observed, on=state, how="left")
                 .sort(["scope", *_SITE, "residue", "label", "species"]))
    return features, reference


def _check_folds(frame: pl.DataFrame, expected: pl.DataFrame, folds: list[str],
                 *, external: bool) -> None:
    required = {"fold_id", "prob", "species"}
    if external:
        required.update(["model_index", "sample_set_id", "candidate_index"])
    if not required.issubset(frame.columns):
        raise EvidenceError("Missing outer-fold prediction columns")
    keys = ["species", "fold_id"]
    if external:
        keys.append("model_index")
    if (frame["prob"].null_count() or not frame["prob"].is_between(0., 1.).all()
            or frame.select(keys).is_duplicated().any()
            or set(frame["species"]) != set(expected["species"])
            or set(frame["fold_id"]) != set(folds)
            or frame.n_unique(["species", "fold_id"]) != expected.height * len(folds)):
        raise EvidenceError("Invalid or incomplete outer-fold predictions")
    if external:
        members = frame.select("fold_id", "model_index", "sample_set_id", "candidate_index")
        if members.unique().height * expected.height != frame.height:
            raise EvidenceError("Inconsistent outer-fold members across external errors")


def write_amino_acid_evidence(
    run_dir: Path, output: Path, config: AppConfig, *,
    fold_tables: dict[str, pl.DataFrame] | None = None,
    phylogeny: PhylogeneticImputationArtifacts | None = None,
) -> None:
    """Use saved predictions or fresh outer-fold scores. Never fit a model."""
    from phenoradar.amino_acid_evidence_figures import write_figures
    from phenoradar.amino_acid_fold_predictions import FOLD_TABLES

    if config.feature_mode != "amino_acid":
        raise EvidenceError("Local sequence evidence requires feature_mode=amino_acid")
    manifest = _read(run_dir / "split/tables/split_manifest.tsv")
    weighted = config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
    # Resolve names once, from the release already cached by the original run.
    # Offline replay also works without the cache, using just the OG and site.
    annotations = None
    release = config.dataset.orthodb_release
    if release and orthodb_annotations_path(release).is_file():
        groups: set[str] = set()
        for source in ("cv", "model"):
            path = run_dir / source / "tables/amino_acid_site_effects.tsv"
            if path.is_file():
                scan = pl.scan_csv(path, separator="\t", schema_overrides={"orthogroup": pl.String})
                groups.update(scan.select("orthogroup").unique().collect()["orthogroup"])
        if groups:
            annotations = load_orthogroup_annotations(
                orthodb_annotations_path(release), feature_names=groups)
    for stage in ("cv", "external_test", "inference"):
        tables = run_dir / stage / "tables"
        path = tables / f"prediction_{stage}.tsv"
        if not path.is_file():
            continue
        predictions = read_predictions(path)
        destination = output / stage / "tables"
        destination.mkdir(parents=True, exist_ok=True)
        abstention_summary(predictions).write_csv(destination / "abstention_summary.tsv",
                                                  separator="\t", null_value="NA")
        targets = _targets(predictions, stage)
        if stage == "inference" and not targets.is_empty():
            # A standalone redraw can reuse the comparison without the original tree or nwkit.
            comparison_file = tables / "phylogenetic_comparison.tsv"
            if phylogeny is None and output != run_dir and comparison_file.is_file():
                phylogeny = PhylogeneticImputationArtifacts(comparison=pl.read_csv(
                    comparison_file, separator="\t",
                    columns=["species", "phylo_prob", "prob_difference", "phylo_status"],
                    null_values={"phylo_prob": "NA", "prob_difference": "NA"},
                    schema_overrides={"species": pl.String, "phylo_prob": pl.Float64,
                                      "prob_difference": pl.Float64},
                ))
            if phylogeny is not None:
                targets = add_phylogenetic_evidence(targets, phylogeny)
        cross_fold = None
        if stage in FOLD_TABLES:
            filename = FOLD_TABLES[stage]
            external = stage == "external_test"
            expected = targets if external else predictions
            cross_fold = (fold_tables or {}).get(stage)
            if fold_tables is None and (tables / filename).is_file():
                if external:
                    cross_fold = _read(tables / filename)
                else:
                    cross_fold = pl.read_csv(
                        tables / filename, separator="\t",
                        schema_overrides={"sample_id": pl.String, "fold_id": pl.String},
                    ).rename({"sample_id": "species"})
            if cross_fold is not None:
                _check_folds(cross_fold, expected, _fold_ids(manifest), external=external)
                exported = cross_fold if external else cross_fold.rename({"species": "sample_id"})
                write_tsv(exported, destination / filename)
            elif expected.height:
                if fold_tables is not None:
                    raise EvidenceError(f"Missing outer predictions for {stage}")
                warnings.warn(f"{stage} lacks outer predictions. Use --recover-fold-predictions "
                              "with the original frequency-mode inputs.", stacklevel=2)
        if targets.is_empty():
            continue
        directory = tables if stage == "cv" else run_dir / "model/tables"
        models = pl.read_parquet(directory / "report_models.parquet")
        effects = _effects(directory)
        raw = _frequencies(tables / "selected_site_sequence_map.tsv",
                           targets.select(_TARGET), weighted)
        # Bound the temporary target-by-state join for large discovery pools.
        largest = max(effects.group_by("scope").len()["len"].to_list(), default=1)
        batch = max(1, min(128, 500_000 // largest))
        parts = [_score(subset, models, effects, raw, config.report.figures.top_features)
                 for subset in targets.iter_slices(batch)]
        summary, features, members = (pl.concat(list(group)) for group in zip(*parts, strict=True))
        features, reference = _references(config, manifest, directory, features, effects, raw)
        candidate = stage == "inference"
        prefix = {"cv": "cv_species", "external_test": "species", "inference": "candidate"}[stage]
        stem = "candidate_evidence_candidates" if candidate else f"{prefix}_evidence"
        member_stem = "species_refit" if stage == "external_test" else prefix
        for frame, filename in [
            (summary, stem), (features, f"{prefix}_feature_evidence"),
            (members, f"{member_stem}_model_probabilities"),
            (reference, f"{prefix}_reference_residue_frequency"),
        ]:
            if frame.width:
                frame.write_csv(destination / f"{filename}.tsv", separator="\t")
        with use_figure_settings(config.report.figures):
            plotted = members if stage == "cv" else cross_fold
            if plotted is None:
                plotted = pl.DataFrame(schema={"species": pl.String})
            write_figures(output, stage, summary, features, reference, plotted, config, annotations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path, help="New directory for reports only")
    parser.add_argument("--trait-state-labels", nargs=2, metavar=("ZERO", "ONE"),
                        help="Override the two display names for these figures only")
    parser.add_argument("--recover-fold-predictions", action="store_true",
                        help="Recover legacy fold scores from verified alignments and weights")
    args = parser.parse_args()
    config = load_and_resolve_config([args.run_dir / "resolved_config.yml"])
    if args.trait_state_labels:
        settings = config.report.figures
        labels = dict(enumerate(args.trait_state_labels))
        settings.trait_state_labels = settings.validate_trait_state_labels(labels)
    args.output.mkdir(parents=True, exist_ok=False)
    folds = None
    if args.recover_fold_predictions:
        from phenoradar.amino_acid_fold_predictions import recover_fold_predictions
        from phenoradar.amino_acid_run import _SEQUENCE_TPM_CACHE_DIR

        folds = recover_fold_predictions(args.run_dir, config, cache_dir=_SEQUENCE_TPM_CACHE_DIR)
    write_amino_acid_evidence(args.run_dir, args.output, config, fold_tables=folds)


if __name__ == "__main__":
    main()
