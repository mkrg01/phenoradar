"""GO over-representation of selected model-input orthogroups."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from phenoradar.config.schema import AppConfig
from phenoradar.figure_runtime import use_figure_settings
from phenoradar.go_ontology import (
    fetch_go_ontology,
    ontology_url,
    read_og_go_annotations,
    read_ontology,
)
from phenoradar.orthodb import fetch_orthodb_og_xrefs
from phenoradar.orthogroup_enrichment import (
    EnrichmentScopes,
    read_enrichment_scopes,
    selection_metadata,
    write_enrichment_report,
)
from phenoradar.provenance import sha256_file

_ASPECT_NAMESPACES = {
    "BP": "biological_process",
    "MF": "molecular_function",
    "CC": "cellular_component",
}


def write_go_enrichment(
    run_dir: Path,
    config: AppConfig,
    *,
    scopes: EnrichmentScopes | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Create a standalone report from the same saved tables used for model interpretation."""
    scopes = scopes or read_enrichment_scopes(run_dir, config)
    release = config.dataset.orthodb_release
    if release is None:
        raise ValueError("GO enrichment requires dataset.orthodb_release in the run config.")

    xrefs = fetch_orthodb_og_xrefs(release, progress=progress)
    settings = config.report.go_enrichment
    ontology_path = fetch_go_ontology(settings.ontology_release, progress=progress)
    ontology = read_ontology(ontology_path)
    namespaces = {_ASPECT_NAMESPACES[aspect] for aspect in settings.aspects}
    terms_to_test = {term for term, info in ontology.terms.items() if info.namespace in namespaces}
    if progress is not None:
        progress(f"Map model-input OGs to GO using OrthoDB {release}.")
    annotations, unresolved = read_og_go_annotations(xrefs, ontology, scopes.features())
    if not annotations:
        raise ValueError("No model-input OGs have resolvable OrthoDB GO annotations.")
    if progress is not None:
        final_label = " and the final refit" if scopes.final_refit is not None else ""
        aspects = ", ".join(settings.aspects)
        groups = ", ".join(settings.coefficient_groups)
        progress(
            f"Test {aspects} for {groups} coefficients in {len(scopes.cv)} CV folds{final_label}."
        )

    out = run_dir / "go_enrichment"
    out.mkdir(exist_ok=True)
    (out / "metadata.json").unlink(missing_ok=True)
    with use_figure_settings(config.report.figures):
        write_enrichment_report(
            run_dir,
            out,
            scopes,
            {og: terms & terms_to_test for og, terms in annotations.items()},
            {term: info.name for term, info in ontology.terms.items()},
            id_column="go_id",
            term_kind="GO terms",
            fdr=settings.fdr,
            formats=config.report.figures.formats,
            coefficient_groups=settings.coefficient_groups,
            namespaces={term: info.namespace for term, info in ontology.terms.items()},
        )

    metadata = {
        "orthodb_release": release,
        "orthodb_xrefs_filename": xrefs.name,
        "orthodb_xrefs_sha256": sha256_file(xrefs),
        "ontology_release": settings.ontology_release,
        "ontology_url": ontology_url(settings.ontology_release),
        "ontology_data_version": ontology.data_version,
        "ontology_sha256": sha256_file(ontology_path),
        "aspects": settings.aspects,
        "go_parent_relations": ["is_a", "part_of"],
        "unresolved_go_ids": sorted(unresolved),
        "background": "retained model-input OGs with at least one resolved non-root GO term",
        **selection_metadata(config),
        "coefficient_groups": settings.coefficient_groups,
        "term_eligibility": "in a selected aspect and present in some annotated background OGs "
        "but absent from others",
        "test": "one-sided hypergeometric over-representation",
        "adjustment": "Benjamini-Hochberg across eligible GO terms per scope and coefficient group",
        "fdr_cutoff": settings.fdr,
        "cv_fold_count": len(scopes.cv),
        "final_refit": scopes.final_refit is not None,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
