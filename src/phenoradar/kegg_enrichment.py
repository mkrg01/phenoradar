"""Enrichment of selected orthogroups using prepared KEGG annotations."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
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

_COLLECTIONS = ("module", "pathway")


def _columns(path: Path, *names: str) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, [])
        if not set(names).issubset(header) or len(header) != len(set(header)):
            raise ValueError(f"Expected columns {', '.join(names)} in {path}.")
        positions = [header.index(name) for name in names]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Invalid TSV row at {path}:{reader.line_num}.")
            yield [row[position] for position in positions]


def _accepted_kos(path: Path, features: set[str]) -> dict[str, set[str]]:
    annotations: dict[str, set[str]] = defaultdict(set)
    for og, ko, accepted in _columns(path, "orthogroup", "ko", "accepted"):
        if og not in features:
            continue
        if accepted not in {"0", "1"} or re.fullmatch(r"K[0-9]{5}", ko) is None:
            raise ValueError(f"Invalid KO hit for {og} in {path}.")
        if accepted == "1":
            annotations[og].add(ko)
    if not annotations:
        raise ValueError("No model-input OGs have accepted KO assignments in og_kos.tsv.")
    return dict(annotations)


def _collection_names(path: Path, prefix: str) -> dict[str, str]:
    """Read an optional headerless KEGG REST name list."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            identifier.removeprefix(prefix): title
            for identifier, title in csv.reader(handle, delimiter="\t")
        }


def write_kegg_enrichment(
    run_dir: Path,
    config: AppConfig,
    *,
    annotation_dir: Path | None = None,
    scopes: EnrichmentScopes | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Analyze both KEGG collections from a phenoradar_prep annotation directory."""
    settings = config.report.kegg_enrichment
    if annotation_dir is None:
        if settings.annotation_dir is None:
            raise ValueError("Set report.kegg_enrichment.annotation_dir or pass --annotation-dir.")
        annotation_dir = Path(settings.annotation_dir)
    annotation_dir = annotation_dir.resolve()
    scopes = scopes or read_enrichment_scopes(run_dir, config)
    assignment_path = annotation_dir / "og_kos.tsv"
    if progress is not None:
        progress(f"Read accepted OG-to-KO assignments from {assignment_path}.")
    ko_by_og = _accepted_kos(assignment_path, scopes.features())
    source_files = [assignment_path]
    out = run_dir / "kegg_enrichment"
    out.mkdir(exist_ok=True)
    (out / "metadata.json").unlink(missing_ok=True)

    for collection in _COLLECTIONS:
        path = annotation_dir / f"ko_{collection}s.tsv"
        names_path = annotation_dir / f"{collection}_names.tsv"
        prefix = "md:" if collection == "module" else "path:"
        names = _collection_names(names_path, prefix)
        source_files.append(path)
        if names_path.is_file():
            source_files.append(names_path)
        terms_by_ko: dict[str, set[str]] = defaultdict(set)
        term_names: dict[str, str] = {}
        for ko, term_id in _columns(path, "ko", collection):
            if not ko or not term_id:
                raise ValueError(f"Missing KO or {collection} ID in {path}.")
            terms_by_ko[ko].add(term_id)
            term_names[term_id] = names.get(term_id, term_id)
        # Keep all accepted-KO OGs in the universe, including OGs outside this collection.
        annotations = {
            og: {term for ko in kos for term in terms_by_ko.get(ko, ())}
            for og, kos in ko_by_og.items()
        }
        if progress is not None:
            groups = ", ".join(settings.coefficient_groups)
            progress(f"Test KEGG {collection}s for {groups} coefficients.")
        with use_figure_settings(config.report.figures):
            write_enrichment_report(
                run_dir,
                out / collection,
                scopes,
                annotations,
                term_names,
                id_column=collection,
                term_kind=f"KEGG {collection}s",
                fdr=settings.fdr,
                formats=config.report.figures.formats,
                coefficient_groups=settings.coefficient_groups,
            )

    reference_path = annotation_dir / "reference_qc.json"
    reference = {}
    if reference_path.is_file():
        source_files.append(reference_path)
        contents = json.loads(reference_path.read_text(encoding="utf-8"))
        reference = {key: contents[key] for key in ("reference_id", "release") if key in contents}
    provenance = annotation_dir / "annotation_provenance.json"
    if provenance.is_file():
        source_files.append(provenance)
    metadata = {
        "collections": list(_COLLECTIONS),
        "source_files": [file_identity(path) for path in source_files],
        "reference": reference,
        "orthodb_release": config.dataset.orthodb_release,
        "background": "retained model-input OGs with at least one accepted KO assignment",
        **selection_metadata(config),
        "coefficient_groups": settings.coefficient_groups,
        "term_eligibility": "present in some but not all annotated background OGs",
        "test": "one-sided hypergeometric over-representation",
        "adjustment": "Benjamini-Hochberg across eligible terms per collection, scope and group",
        "fdr_cutoff": settings.fdr,
        "cv_fold_count": len(scopes.cv),
        "final_refit": scopes.final_refit is not None,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
