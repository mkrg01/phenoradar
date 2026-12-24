"""Enrichment of selected orthogroups by MapMan functional bins."""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from phenoradar.config.schema import AppConfig
from phenoradar.figure_runtime import use_figure_settings
from phenoradar.orthogroup_enrichment import (
    EnrichmentScopes,
    read_enrichment_scopes,
    selection_metadata,
    write_enrichment_report,
)
from phenoradar.provenance import file_identity

_BIN = re.compile(r"[1-9][0-9]*(?:\.[0-9]+)*\Z")


def _read_columns(path: Path, *columns: str) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not set(columns) <= set(reader.fieldnames):
            raise ValueError(f"Required MapMan columns missing from {path}: {', '.join(columns)}")
        for row in reader:
            if None in row or any(row[column] is None for column in columns):
                raise ValueError(f"Invalid MapMan row in {path}:{reader.line_num}")
            yield [row[column] for column in columns]


def write_mapman_enrichment(
    run_dir: Path,
    config: AppConfig,
    *,
    annotation_dir: Path | None = None,
    scopes: EnrichmentScopes | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Analyze one depth of the MapMan hierarchy at a time."""
    settings = config.report.mapman_enrichment
    if annotation_dir is None:
        if settings.annotation_dir is None:
            raise ValueError(
                "Set report.mapman_enrichment.annotation_dir or pass --annotation-dir."
            )
        annotation_dir = Path(settings.annotation_dir)
    annotation_dir = annotation_dir.resolve()
    scopes = scopes or read_enrichment_scopes(run_dir, config)
    assignments = annotation_dir / "og_mapman.tsv"
    bins = annotation_dir / "bins.tsv"
    provenance = annotation_dir / "provenance.json"
    source = json.loads(provenance.read_text(encoding="utf-8"))
    release = config.dataset.orthodb_release
    schema = source.get("schema_version")
    if schema not in {1, 2} or source.get("annotation_scope") != "orthogroup":
        raise ValueError("Expected a phenoradar_prep MapMan annotation bundle.")
    if schema == 2 and (source.get("method") != "Mercator" or not source.get("mercator_version")):
        raise ValueError("Expected Mercator method and version in MapMan provenance.")
    source_release = str(source.get("orthodb_release", "")).removeprefix("v")
    if release:
        run_release = release.removeprefix("v")
        compatible = {run_release, run_release.split(".", 1)[0]}
        if source_release not in compatible:
            raise ValueError("MapMan annotation and the run use different OrthoDB releases.")
    identities = [file_identity(path) for path in (assignments, bins, provenance)]
    recorded = {entry["path"]: entry["sha256"] for entry in source.get("results", [])}
    for path, identity in zip((assignments, bins), identities[:2], strict=True):
        if recorded.get(path.name) != identity["sha256"]:
            raise ValueError(f"MapMan file checksum differs from provenance: {path}")

    names = dict(_read_columns(bins, "bin_id", "name"))
    tested_ogs = scopes.features()
    annotations: dict[str, set[str]] = {}
    seen: dict[str, str] = {}
    rows = _read_columns(assignments, "orthogroup", "bin_id", "assignment_status")
    for og, bin_id, status in rows:
        if og not in tested_ogs:
            continue
        if og in seen and (schema == 1 or seen[og] != status or status != "assigned"):
            raise ValueError(f"Conflicting or duplicate MapMan assignment for {og}")
        seen[og] = status
        if schema == 2:
            if status not in {"assigned", "unassigned", "no_representative"}:
                raise ValueError(f"Invalid Mercator assignment status for {og}: {status}")
            if status != "assigned" and bin_id:
                raise ValueError(f"Unexpected Mercator BIN for unassigned OG {og}")
        if status in {"assigned", "ancestor"}:
            if _BIN.fullmatch(bin_id) is None or bin_id not in names:
                raise ValueError(f"Missing or invalid MapMan BIN for {og}: {bin_id!r}")
            parts = bin_id.split(".")
            if len(parts) >= settings.bin_depth:
                term = ".".join(parts[:settings.bin_depth])
                if term not in names:
                    raise ValueError(f"Missing parent MapMan BIN {term}")
                # Several original assignments can resolve to the same ancestor.
                annotations.setdefault(og, set()).add(term)
    missing_ogs = tested_ogs - seen.keys()
    if schema == 2 and missing_ogs:
        raise ValueError(
            f"Mercator annotation bundle is missing {len(missing_ogs):,} model-input OGs."
        )
    if not annotations:
        raise ValueError(
            f"No model-input OGs have MapMan assignments at depth {settings.bin_depth}."
        )
    if progress is not None:
        progress(
            f"MapMan depth {settings.bin_depth}: {len(annotations):,}/{len(tested_ogs):,} "
            "retained OGs have an assignment."
        )

    out = run_dir / "mapman_enrichment"
    out.mkdir(exist_ok=True)
    (out / "metadata.json").unlink(missing_ok=True)
    with use_figure_settings(config.report.figures):
        write_enrichment_report(
            run_dir, out, scopes, annotations, names,
            id_column="bin_id", term_kind="MapMan bins", fdr=settings.fdr,
            formats=config.report.figures.formats,
            coefficient_groups=settings.coefficient_groups,
        )
    metadata = {
        "annotation_sources": identities,
        "orthodb_release": source["orthodb_release"],
        "run_orthodb_release": release,
        "annotation_method": source.get("method", "PLAZA MapMan bin transfer with DIAMOND"),
        "bin_depth": settings.bin_depth,
        "background": "retained model-input OGs with a MapMan assignment at the selected depth",
        **selection_metadata(config),
        "coefficient_groups": settings.coefficient_groups,
        "test": "one-sided hypergeometric over-representation",
        "adjustment": "Benjamini-Hochberg across eligible bins per scope and coefficient group",
        "fdr_cutoff": settings.fdr,
        "cv_fold_count": len(scopes.cv),
        "final_refit": scopes.final_refit is not None,
    }
    if schema == 2:
        metadata["mercator_version"] = source["mercator_version"]
        metadata["excluded_top_level_bins"] = source.get("excluded_top_level_bins", [])
    else:
        metadata["plaza_release"] = source["plaza_release"]
        metadata["plaza_panel"] = source["panel"]
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
