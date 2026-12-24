"""Over-representation of model-selected orthogroups in an annotation collection."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from statistics import median

from scipy.stats import false_discovery_control, hypergeom

from phenoradar.config.schema import COEFFICIENT_GROUPS, AppConfig, CoefficientGroup, FigureFormat

_RETAINED = Path("model/tables/retained_features.tsv")
_CV_COEFFICIENTS = Path("cv/tables/coefficients_by_fold.tsv")
_FINAL_COEFFICIENTS = Path("model/tables/final_refit_coefficients.tsv")


@dataclass(frozen=True, slots=True)
class EnrichmentTest:
    term_id: str
    n_background: int
    n_selected: int
    background_hits: int
    selected_hits: int
    fold_enrichment: float
    p_value: float
    adjusted_p_value: float
    selected_ogs: str


@dataclass(frozen=True, slots=True)
class MapManSummaryRow:
    coefficient_group: CoefficientGroup
    bin_id: str
    name: str
    final_selected_ogs: int
    final_fold_enrichment: float | None
    final_p_value: float | None
    final_adjusted_p_value: float | None
    n_folds_significant: int
    n_folds_tested: int
    significant_cv_folds_pct: float | None


@dataclass(frozen=True, slots=True)
class EnrichmentScope:
    background: set[str]
    positive: set[str]
    negative: set[str]

    def selected(self, group: CoefficientGroup) -> set[str]:
        if group == "all":
            return self.positive | self.negative
        return self.positive if group == "positive" else self.negative


@dataclass(frozen=True, slots=True)
class EnrichmentScopes:
    cv: dict[str, EnrichmentScope]
    final_refit: EnrichmentScope | None

    def features(self) -> set[str]:
        features = set().union(*(scope.background for scope in self.cv.values()))
        if self.final_refit is not None:
            features.update(self.final_refit.background)
        return features


def read_enrichment_scopes(
    run_dir: Path,
    config: AppConfig,
) -> EnrichmentScopes:
    full_run = config.runtime.execution_stage == "full_run"
    if config.feature_mode == "amino_acid":
        from phenoradar.amino_acid_enrichment import amino_acid_scopes

        return amino_acid_scopes(run_dir, full_run=full_run)
    if config.feature_mode != "expression":
        raise ValueError("Enrichment requires an expression or amino-acid run.")
    backgrounds: dict[str | None, set[str]] = defaultdict(set)
    coefficients: dict[str | None, dict[str, float]] = defaultdict(dict)
    with (run_dir / _RETAINED).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["scope"] == "outer_fold":
                fold_id = row["fold_id"]
                if re.fullmatch(r"[A-Za-z0-9_-]+", fold_id) is None:
                    raise ValueError(f"Invalid enrichment fold ID: {fold_id!r}")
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
        scope = EnrichmentScope(
            background,
            {og for og, value in values.items() if value > 0},
            {og for og, value in values.items() if value < 0},
        )
        if fold_id is None:
            final = scope
        else:
            scopes[fold_id] = scope
    if not scopes or (full_run and final is None):
        raise ValueError("Enrichment requires the retained-OG and signed-coefficient tables.")
    return EnrichmentScopes(scopes, final)


def selection_metadata(config: AppConfig) -> dict[str, str]:
    if config.feature_mode == "amino_acid":
        return {
            "feature_mode": "amino_acid",
            "retention": "OGs with any retained residue feature in any member of this scope",
            "foreground": "OGs with any nonzero residue coefficient in this scope. "
            "Signs can overlap. The all group counts each OG once.",
        }
    return {
        "feature_mode": "expression",
        "foreground": "nonzero saved mean coefficients, grouped by sign when requested",
    }


def test_overrepresentation(
    background_counts: Counter[str],
    selected_hits: dict[str, list[str]],
    n_background: int,
    n_selected: int,
) -> list[EnrichmentTest]:
    """Test all eligible terms, including those with zero selected OGs."""
    term_ids = sorted(term for term, count in background_counts.items() if 0 < count < n_background)
    if n_selected == 0 or n_selected == n_background or not term_ids:
        return []
    counts = [background_counts[term] for term in term_ids]
    overlaps = [len(selected_hits.get(term, ())) for term in term_ids]
    p_values = hypergeom.sf([hits - 1 for hits in overlaps], n_background, counts, n_selected)
    adjusted = false_discovery_control(p_values, method="bh")
    return [
        EnrichmentTest(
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


def _mapman_summary_rows(
    cv_results: dict[CoefficientGroup, dict[str, list[EnrichmentTest]]],
    final_results: dict[CoefficientGroup, list[EnrichmentTest]],
    final_counts: dict[CoefficientGroup, dict[str, int]],
    term_names: dict[str, str],
    fdr: float,
) -> list[MapManSummaryRow]:
    """Select and order the bins shared by the MapMan summary figure and table."""
    rows = []
    for group, results in cv_results.items():
        final = {test.term_id: test for test in final_results[group]}
        significant = {term: sum(test.adjusted_p_value < fdr for test in tests)
                       for term, tests in results.items()}
        shown = {term for term, count in significant.items() if count} | {
            term for term, test in final.items() if test.adjusted_p_value < fdr
        }
        for term in sorted(shown, key=lambda term: (
            -significant.get(term, 0), final[term].adjusted_p_value if term in final else 1., term,
        )):
            test = final.get(term)
            tested = len(results.get(term, []))
            count = significant.get(term, 0)
            rows.append(MapManSummaryRow(
                coefficient_group=group,
                bin_id=term,
                name=term_names[term],
                final_selected_ogs=final_counts[group].get(term, 0),
                final_fold_enrichment=test.fold_enrichment if test else None,
                final_p_value=test.p_value if test else None,
                final_adjusted_p_value=test.adjusted_p_value if test else None,
                n_folds_significant=count,
                n_folds_tested=tested,
                significant_cv_folds_pct=count / tested * 100 if tested else None,
            ))
    return rows


def write_enrichment_report(
    run_dir: Path,
    out: Path,
    scopes: EnrichmentScopes,
    annotations: dict[str, set[str]],
    term_names: dict[str, str],
    *,
    id_column: str,
    term_kind: str,
    fdr: float,
    formats: list[FigureFormat],
    coefficient_groups: list[CoefficientGroup],
    namespaces: dict[str, str] | None = None,
) -> None:
    """Test each scope and coefficient group and count significant folds by term.

    An OG key defines background eligibility even if its term set is empty.
    """
    from phenoradar.enrichment_figures import (
        plot_enrichment_summary,
        plot_fold_summary,
        plot_scopes,
    )

    report_path = out.relative_to(run_dir)
    cv_figures = run_dir / "cv/figures" / report_path
    model_figures = run_dir / "model/figures" / report_path
    coverage: list[list[object]] = []
    scope_plots: list[tuple[Path, list[EnrichmentTest]]] = []
    cv_results: dict[CoefficientGroup, dict[str, list[EnrichmentTest]]] = {
        group: defaultdict(list) for group in coefficient_groups
    }
    final_results: dict[CoefficientGroup, list[EnrichmentTest]] = {}
    final_counts: dict[CoefficientGroup, dict[str, int]] = {}
    ordered_scopes = sorted(
        scopes.cv.items(),
        key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, item[0]),
    )
    jobs = [
        (fold_id, out / "cv" / f"fold_{fold_id}", cv_figures / f"fold_{fold_id}", scope)
        for fold_id, scope in ordered_scopes
    ]
    if scopes.final_refit is not None:
        jobs.append(("", out / "final_refit", model_figures, scopes.final_refit))

    test_fields = [field.name for field in fields(EnrichmentTest)]
    namespace_columns = ["namespace"] if namespaces is not None else []

    def term_labels(term: str) -> list[object]:
        labels: list[object] = [term_names[term]]
        if namespaces is not None:
            labels.append(namespaces[term])
        return labels

    for fold_id, tables, figures, scope in jobs:
        annotated_background = scope.background & annotations.keys()
        background_counts = Counter(term for og in annotated_background for term in annotations[og])
        for group in coefficient_groups:
            selected = scope.selected(group)
            annotated_selected = selected & annotated_background
            hits: dict[str, list[str]] = defaultdict(list)
            for og in sorted(annotated_selected):
                for term in annotations[og]:
                    hits[term].append(og)
            tests = test_overrepresentation(
                background_counts,
                hits,
                len(annotated_background),
                len(annotated_selected),
            )
            tests.sort(key=lambda test: (test.adjusted_p_value, test.p_value, test.term_id))
            n_significant = sum(test.adjusted_p_value < fdr for test in tests)
            coverage.append(
                [
                    "outer_fold" if fold_id else "final_refit",
                    fold_id,
                    group,
                    len(scope.background),
                    len(annotated_background),
                    len(selected),
                    len(annotated_selected),
                    len(tests),
                    n_significant,
                ]
            )
            _write_tsv(
                tables / f"{group}.tsv",
                ["name", *namespace_columns, id_column, *test_fields[1:]],
                [
                    [
                        *term_labels(test.term_id),
                        *(getattr(test, field) for field in test_fields),
                    ]
                    for test in tests
                ],
            )
            scope_plots.append((figures / group, tests))
            if fold_id:
                for test in tests:
                    cv_results[group][test.term_id].append(test)
            else:
                final_results[group] = tests
                final_counts[group] = {term: len(ogs) for term, ogs in hits.items()}

    plot_scopes(scope_plots, term_names, fdr, formats, term_kind=term_kind)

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
    for group, results in cv_results.items():
        summary = []
        for term, tests in results.items():
            n_significant = sum(test.adjusted_p_value < fdr for test in tests)
            summary.append(
                (term, n_significant, len(tests), median(test.fold_enrichment for test in tests))
            )
        summary.sort(key=lambda row: (-row[1], -row[2], row[0]))
        _write_tsv(
            out / "cv" / f"summary_{group}.tsv",
            [
                id_column,
                "name",
                *namespace_columns,
                "n_folds_significant",
                "n_folds_tested",
                "median_fold_enrichment",
            ],
            [
                [
                    term,
                    *term_labels(term),
                    significant,
                    tested,
                    enrichment,
                ]
                for term, significant, tested, enrichment in summary
            ],
        )
        plot_fold_summary(
            cv_figures / f"summary_{group}",
            group,
            summary,
            term_names,
            len(scopes.cv),
            formats,
            term_kind=term_kind,
        )

    if id_column == "bin_id":
        destination = model_figures / "enrichment_summary"
        summary_path = out / "enrichment_summary.tsv"
        for extension in ("pdf", "svg"):
            destination.with_suffix(f".{extension}").unlink(missing_ok=True)
        if scopes.final_refit is not None:
            summary_rows = _mapman_summary_rows(
                cv_results, final_results, final_counts, term_names, fdr,
            )
            _write_tsv(
                summary_path, [field.name for field in fields(MapManSummaryRow)],
                [[value if value is not None else "NA" for value in astuple(row)]
                 for row in summary_rows],
            )
            plot_enrichment_summary(destination, summary_rows, fdr, formats)
        else:
            summary_path.unlink(missing_ok=True)

    # Standalone reports can be rerun with a smaller set of coefficient groups.
    for group in COEFFICIENT_GROUPS:
        if group in coefficient_groups:
            continue
        for _, tables, figures, _ in jobs:
            (tables / f"{group}.tsv").unlink(missing_ok=True)
            for extension in ("pdf", "svg"):
                (figures / f"{group}.{extension}").unlink(missing_ok=True)
        (out / "cv" / f"summary_{group}.tsv").unlink(missing_ok=True)
        for extension in ("pdf", "svg"):
            (cv_figures / f"summary_{group}.{extension}").unlink(missing_ok=True)
