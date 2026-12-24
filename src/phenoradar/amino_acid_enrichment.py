"""Recover fold-specific OG membership from compact amino-acid reports."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import polars as pl

from phenoradar.config.schema import AppConfig
from phenoradar.orthogroup_enrichment import EnrichmentScope, EnrichmentScopes


def _read_stage(directory: Path, *, final: bool) -> dict[str, EnrichmentScope]:
    models = pl.read_parquet(directory / "report_models.parquet").sort("retention_index")
    if (not models.height or models["model_id"].n_unique() != models.height
            or models["retention_index"].to_list() != list(range(models.height))):
        raise ValueError(f"Invalid model IDs or retention indices in {directory}.")
    names = pl.read_csv(
        directory / "report_orthogroups.tsv", separator="\t",
        schema_overrides={"orthogroup_id": pl.UInt32, "orthogroup": pl.String},
    )
    ogs = dict(names.select("orthogroup_id", "orthogroup").iter_rows())
    if (len(ogs) != names.height or len(set(ogs.values())) != names.height
            or not all(ogs.values()) or None in ogs):
        raise ValueError(f"Invalid orthogroup dictionary in {directory}.")

    # OR the model-retention bits over residues and positions before decoding.
    # This includes retained features whose coefficients are all exactly zero.
    words = [f"retained_word_{i}" for i in range((models.height + 63) // 64)]
    membership = (
        pl.scan_parquet(directory / "feature_dictionary.parquet")
        .filter(pl.col("modality") == "amino_acid")
        .group_by("orthogroup_id").agg(pl.col(words).bitwise_or())
        .collect(engine="streaming")
    )
    masks = {og: bits for og, *bits in membership.iter_rows()}
    if masks.keys() != ogs.keys() or any(None in bits for bits in masks.values()):
        raise ValueError(f"Inconsistent amino-acid OG membership in {directory}.")

    scopes: dict[str, EnrichmentScope] = {}
    by_model: dict[int, tuple[EnrichmentScope, int, int]] = {}
    for index, model, fold, scope in models.select(
        "retention_index", "model_id", "fold_id", "scope",
    ).iter_rows():
        if final:
            if scope != "final_refit":
                raise ValueError(f"Invalid final refit scope: {scope!r}")
        elif (not re.fullmatch(r"[A-Za-z0-9_-]+", fold or "")
              or scope != f"outer_fold_{fold}"):
            raise ValueError(f"Invalid enrichment fold ID or scope: {fold!r}, {scope!r}")
        group = scopes.setdefault(scope if final else fold, EnrichmentScope(set(), set(), set()))
        word, bit = index // 64, 1 << (index % 64)
        by_model[model] = group, word, bit
        group.background.update(ogs[og] for og, bits in masks.items() if bits[word] & bit)

    # Signs refer to residue coefficients. One OG may appear in both groups.
    beta = pl.col("coefficient")
    selected = (
        pl.scan_parquet(directory / "model_nonzero_coefficients.parquet")
        .filter(pl.col("modality") == "amino_acid")
        .group_by("model_id", "orthogroup_id")
        .agg(beta.is_finite().fill_null(False).all().alias("valid"),
             (beta > 0).any().alias("positive"), (beta < 0).any().alias("negative"))
        .collect(engine="streaming")
    )
    for model, og, valid, positive, negative in selected.iter_rows():
        if not valid or model not in by_model or og not in masks:
            raise ValueError(f"Invalid amino-acid coefficient in {directory}.")
        group, word, bit = by_model[model]
        if not masks[og][word] & bit:
            raise ValueError(f"Model {model} did not retain OG {ogs[og]}.")
        if positive:
            group.positive.add(ogs[og])
        if negative:
            group.negative.add(ogs[og])
    return scopes


def amino_acid_scopes(run_dir: Path, *, full_run: bool) -> EnrichmentScopes:
    try:
        cv = _read_stage(run_dir / "cv/tables", final=False)
        final = _read_stage(run_dir / "model/tables", final=True) if full_run else {}
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"Invalid amino-acid enrichment inputs: {exc}") from exc
    return EnrichmentScopes(cv, final.get("final_refit"))


def write_amino_acid_enrichments(
    run_dir: Path, config: AppConfig, progress: Callable[[str], None] | None,
) -> list[str]:
    """Share one scan across optional reports and isolate annotation failures."""
    from phenoradar.go_enrichment import write_go_enrichment
    from phenoradar.kegg_enrichment import write_kegg_enrichment
    from phenoradar.mapman_enrichment import write_mapman_enrichment

    report = config.report
    jobs: list[tuple[str, bool, Callable[..., Path]]] = [
        ("GO", report.go_enrichment.enabled, write_go_enrichment),
        ("KEGG", report.kegg_enrichment.enabled, write_kegg_enrichment),
        ("MapMan", report.mapman_enrichment.enabled, write_mapman_enrichment),
    ]
    warnings = []
    scopes = None
    for name, enabled, writer in jobs:
        if not enabled:
            continue
        try:
            if scopes is None:
                scopes = amino_acid_scopes(
                    run_dir, full_run=config.runtime.execution_stage == "full_run",
                )
            output = writer(run_dir, config, scopes=scopes, progress=progress)
            if progress:
                progress(f"{name} enrichment written: {output}.")
        except (OSError, ValueError, EOFError) as exc:
            message = f"{name} enrichment failed: {exc}"
            warnings.append(message)
            if progress:
                progress(message)
    return warnings
