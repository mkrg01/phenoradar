"""GO over-representation of positive and negative expression-model coefficients."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from statistics import median

from scipy.stats import false_discovery_control, hypergeom

from phenoradar.config.schema import AppConfig
from phenoradar.go_ontology import (
    fetch_go_ontology,
    ontology_url,
    read_og_go_annotations,
    read_ontology,
)
from phenoradar.orthodb import fetch_orthodb_og_xrefs
from phenoradar.provenance import sha256_file

_SIGNS = ("positive", "negative")
_ASPECT_NAMESPACES = {
    "BP": "biological_process",
    "MF": "molecular_function",
    "CC": "cellular_component",
}
_RETAINED = Path("model/tables/retained_features.tsv")
_CV_COEFFICIENTS = Path("cv/tables/coefficients_by_fold.tsv")
_FINAL_COEFFICIENTS = Path("model/tables/final_refit_coefficients.tsv")


@dataclass(frozen=True, slots=True)
class GOTest:
    go_id: str
    n_background: int
    n_selected: int
    background_hits: int
    selected_hits: int
    fold_enrichment: float
    p_value: float
    adjusted_p_value: float
    selected_ogs: str


@dataclass(frozen=True, slots=True)
class EnrichmentScope:
    background: set[str]
    coefficients: dict[str, float]

    def selected(self, sign: str) -> set[str]:
        direction = 1 if sign == "positive" else -1
        return {og for og, value in self.coefficients.items() if value * direction > 0}


def _read_scopes(
    run_dir: Path,
    *,
    full_run: bool,
) -> tuple[dict[str, EnrichmentScope], EnrichmentScope | None]:
    backgrounds: dict[str | None, set[str]] = defaultdict(set)
    coefficients: dict[str | None, dict[str, float]] = defaultdict(dict)
    with (run_dir / _RETAINED).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["scope"] == "outer_fold":
                fold_id = row["fold_id"]
                if re.fullmatch(r"[A-Za-z0-9_-]+", fold_id) is None:
                    raise ValueError(f"Invalid GO analysis fold ID: {fold_id!r}")
                backgrounds[fold_id].add(row["feature"])
            elif row["scope"] == "final_refit" and full_run:
                backgrounds[None].add(row["feature"])

    paths = [_CV_COEFFICIENTS, _FINAL_COEFFICIENTS] if full_run else [_CV_COEFFICIENTS]
    for path in paths:
        with (run_dir / path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["method"] != "coef_signed":
                    continue
                fold_id = row["fold_id"] if path == _CV_COEFFICIENTS else None
                feature = row["feature"]
                # CV tables can include zero rows for OGs retained in a different fold.
                if feature in backgrounds.get(fold_id, ()):
                    value = float(row["coef_mean"])
                    if not math.isfinite(value) or feature in coefficients[fold_id]:
                        raise ValueError(f"Invalid or duplicate signed coefficient in {path}.")
                    coefficients[fold_id][feature] = value

    scopes = {}
    final = None
    for fold_id, background in backgrounds.items():
        values = coefficients[fold_id]
        if not values.keys() >= background:
            label = f"fold {fold_id}" if fold_id is not None else "final refit"
            raise ValueError(f"Missing signed coefficients for model-input OGs in {label}.")
        scope = EnrichmentScope(background, values)
        if fold_id is None:
            final = scope
        else:
            scopes[fold_id] = scope
    if not scopes or (full_run and final is None):
        raise ValueError("GO enrichment requires the retained-OG and signed-coefficient tables.")
    return scopes, final


def test_overrepresentation(
    background_counts: Counter[str],
    selected_hits: dict[str, list[str]],
    n_background: int,
    n_selected: int,
) -> list[GOTest]:
    """Test all eligible terms, including those with zero selected OGs."""
    term_ids = sorted(term for term, count in background_counts.items() if 0 < count < n_background)
    if n_selected == 0 or n_selected == n_background or not term_ids:
        return []
    counts = [background_counts[term] for term in term_ids]
    overlaps = [len(selected_hits.get(term, ())) for term in term_ids]
    p_values = hypergeom.sf([hits - 1 for hits in overlaps], n_background, counts, n_selected)
    adjusted = false_discovery_control(p_values, method="bh")
    return [
        GOTest(
            term,
            n_background,
            n_selected,
            count,
            hits,
            hits * n_background / (n_selected * count),
            float(p),
            float(q),
            ",".join(selected_hits.get(term, ())),
        )
        for term, count, hits, p, q in zip(
            term_ids, counts, overlaps, p_values, adjusted, strict=True
        )
    ]


def _write_tsv(path: Path, columns: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def write_go_enrichment(
    run_dir: Path,
    config: AppConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Create a standalone report from the same saved tables used for model interpretation."""
    if config.feature_mode != "expression" or config.model.name == "random_forest":
        raise ValueError("GO enrichment requires a signed linear expression model.")
    release = config.dataset.orthodb_release
    if release is None:
        raise ValueError("GO enrichment requires dataset.orthodb_release in the run config.")

    scopes, final = _read_scopes(run_dir, full_run=config.runtime.execution_stage == "full_run")
    ordered_scopes = sorted(
        scopes.items(),
        key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, item[0]),
    )
    backgrounds = [scope.background for scope in scopes.values()]
    if final is not None:
        backgrounds.append(final.background)
    xrefs = fetch_orthodb_og_xrefs(release, progress=progress)
    settings = config.report.go_enrichment
    ontology_path = fetch_go_ontology(settings.ontology_release, progress=progress)
    ontology = read_ontology(ontology_path)
    namespaces = {_ASPECT_NAMESPACES[aspect] for aspect in settings.aspects}
    terms_to_test = {term for term, info in ontology.terms.items() if info.namespace in namespaces}
    if progress is not None:
        progress(f"Map model-input OGs to GO using OrthoDB {release}.")
    annotations, unresolved = read_og_go_annotations(xrefs, ontology, set.union(*backgrounds))
    if not annotations:
        raise ValueError("No model-input OGs have resolvable OrthoDB GO annotations.")
    if progress is not None:
        final_label = " and the final refit" if final is not None else ""
        aspects = ", ".join(settings.aspects)
        progress(
            f"Test {aspects} for both coefficient signs in {len(scopes)} CV folds{final_label}."
        )

    from phenoradar.go_figures import plot_fold_summary, plot_scopes

    out = run_dir / "go_enrichment"
    out.mkdir(exist_ok=True)
    (out / "metadata.json").unlink(missing_ok=True)
    formats = config.report.figures.formats
    coverage: list[list[object]] = []
    scope_plots: list[tuple[Path, list[GOTest]]] = []
    cv_results: dict[str, dict[str, list[GOTest]]] = {sign: defaultdict(list) for sign in _SIGNS}
    jobs = [(fold_id, out / "cv" / f"fold_{fold_id}", scope) for fold_id, scope in ordered_scopes]
    if final is not None:
        jobs.append(("", out / "final_refit", final))

    test_fields = [field.name for field in fields(GOTest)]
    for fold_id, folder, scope in jobs:
        annotated_background = scope.background & annotations.keys()
        background_counts = Counter(
            term for og in annotated_background for term in annotations[og] & terms_to_test
        )
        for sign in _SIGNS:
            selected = scope.selected(sign)
            annotated_selected = selected & annotated_background
            hits: dict[str, list[str]] = defaultdict(list)
            for og in sorted(annotated_selected):
                for term in annotations[og] & terms_to_test:
                    hits[term].append(og)
            tests = test_overrepresentation(
                background_counts,
                hits,
                len(annotated_background),
                len(annotated_selected),
            )
            tests.sort(key=lambda test: (test.adjusted_p_value, test.p_value, test.go_id))
            n_significant = sum(test.adjusted_p_value < settings.fdr for test in tests)
            coverage.append(
                [
                    "outer_fold" if fold_id else "final_refit",
                    fold_id,
                    sign,
                    len(scope.background),
                    len(annotated_background),
                    len(selected),
                    len(annotated_selected),
                    len(tests),
                    n_significant,
                ]
            )
            _write_tsv(
                folder / f"{sign}.tsv",
                ["name", "namespace", *test_fields],
                [
                    [
                        ontology.terms[test.go_id].name,
                        ontology.terms[test.go_id].namespace,
                        *(getattr(test, field) for field in test_fields),
                    ]
                    for test in tests
                ],
            )
            scope_plots.append((folder / sign, tests))
            if fold_id:
                for test in tests:
                    cv_results[sign][test.go_id].append(test)

    plot_scopes(scope_plots, ontology.terms, settings.fdr, formats)

    _write_tsv(
        out / "coverage.tsv",
        [
            "scope",
            "fold_id",
            "sign",
            "n_background_total",
            "n_background_annotated",
            "n_selected_total",
            "n_selected_annotated",
            "n_terms_tested",
            "n_terms_significant",
        ],
        coverage,
    )
    for sign, results in cv_results.items():
        summary = []
        for term, tests in results.items():
            n_significant = sum(test.adjusted_p_value < settings.fdr for test in tests)
            summary.append(
                (term, n_significant, len(tests), median(test.fold_enrichment for test in tests))
            )
        summary.sort(key=lambda row: (-row[1], -row[2], row[0]))
        _write_tsv(
            out / "cv" / f"summary_{sign}.tsv",
            [
                "go_id",
                "name",
                "namespace",
                "n_folds_significant",
                "n_folds_tested",
                "median_fold_enrichment",
            ],
            [
                [
                    term,
                    ontology.terms[term].name,
                    ontology.terms[term].namespace,
                    significant,
                    tested,
                    enrichment,
                ]
                for term, significant, tested, enrichment in summary
            ],
        )
        plot_fold_summary(
            out / "cv" / f"summary_{sign}", sign, summary, ontology.terms, len(scopes), formats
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
        "foreground": "sign of the saved mean coefficient over fitted models in each scope",
        "term_eligibility": "in a selected aspect and present in some annotated background OGs "
        "but absent from others",
        "test": "one-sided hypergeometric over-representation",
        "adjustment": "Benjamini-Hochberg across eligible GO terms per scope and sign",
        "fdr_cutoff": settings.fdr,
        "cv_fold_count": len(scopes),
        "final_refit": final is not None,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
