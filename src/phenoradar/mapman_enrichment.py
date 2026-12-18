"""Enrichment of signed expression features by projected PLAZA MapMan bin."""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from phenoradar.config.schema import AppConfig
from phenoradar.orthogroup_enrichment import read_enrichment_scopes, write_enrichment_report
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
    scopes = read_enrichment_scopes(run_dir, config)
    assignments = annotation_dir / "og_mapman.tsv"
    bins = annotation_dir / "bins.tsv"
    provenance = annotation_dir / "provenance.json"
    source = json.loads(provenance.read_text(encoding="utf-8"))
    release = config.dataset.orthodb_release
    if source.get("schema_version") != 1 or source.get("annotation_scope") != "orthogroup":
        raise ValueError("Expected a phenoradar_prep MapMan annotation bundle.")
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
    seen = set()
    rows = _read_columns(assignments, "orthogroup", "bin_id", "assignment_status")
    for og, bin_id, status in rows:
        if og not in tested_ogs:
            continue
        if og in seen:
            raise ValueError(f"Duplicate MapMan assignment for {og}")
        seen.add(og)
        if status in {"assigned", "ancestor"}:
            if _BIN.fullmatch(bin_id) is None or bin_id not in names:
                raise ValueError(f"Missing or invalid MapMan BIN for {og}: {bin_id!r}")
            parts = bin_id.split(".")
            if len(parts) >= settings.bin_depth:
                term = ".".join(parts[:settings.bin_depth])
                if term not in names:
                    raise ValueError(f"Missing parent MapMan BIN {term}")
                annotations[og] = {term}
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
        "plaza_release": source["plaza_release"],
        "plaza_panel": source["panel"],
        "bin_depth": settings.bin_depth,
        "background": "retained model-input OGs with a MapMan assignment at the selected depth",
        "foreground": "nonzero saved mean coefficients, grouped by sign when requested",
        "coefficient_groups": settings.coefficient_groups,
        "test": "one-sided hypergeometric over-representation",
        "adjustment": "Benjamini-Hochberg across eligible bins per scope and coefficient group",
        "fdr_cutoff": settings.fdr,
        "cv_fold_count": len(scopes.cv),
        "final_refit": scopes.final_refit is not None,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
