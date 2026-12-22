"""One bounded grid-CV queue, with short-lived refit/audit processes."""
from __future__ import annotations

import json
import multiprocessing
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import polars as pl

from phenoradar.amino_acid import AlignmentStore
from phenoradar.amino_acid_inner import Score, _score, _task, _task_shared
from phenoradar.amino_acid_parallel import _worker_threads, initialize, run_fold, snapshot
from phenoradar.amino_acid_resources import MAX_MATRIX_BUFFER, SparseUsage, worker_bytes
from phenoradar.amino_acid_worker_metadata import compact_alignment_metadata
from phenoradar.combined import ExpressionInput
from phenoradar.config import AppConfig
from phenoradar.cv import (
    SelectedCandidate,
    _inner_cv_splits,
    _runtime_n_jobs,
    _sample_training_sets,
    _score_std_error_from_trial_rows,
    _select_training_groups,
    _selection_is_active,
    _selection_source_sample_set_id,
)
from phenoradar.model_selection import Candidate, generate_candidates
from phenoradar.resource_budget import memory_budget

Selection = tuple[list[SelectedCandidate], list[dict[str, Any]], list[str]]


@dataclass
class _Source:
    candidates: list[Candidate]
    species: list[str]
    y: np.ndarray
    groups: np.ndarray
    pairs: np.ndarray
    splits: list[tuple[np.ndarray, np.ndarray, str]]
    warnings: list[str]
    results: dict[int, tuple[Score, list[str]]] = field(default_factory=dict)


@dataclass
class _Scope:
    name: str
    rows: pl.DataFrame
    sources: dict[int, _Source]
    directory: Path
    model_base: int


def _training_key(source: _Source, split: tuple[np.ndarray, np.ndarray, str]) -> tuple[Any, ...]:
    train, _, _ = split
    # Ordered rows, labels, group weights, contrast groups and the complete
    # candidate path all affect the fitted model. Validation data are independent.
    return (tuple(source.species[i] for i in train), tuple(source.y[train]),
            tuple(source.groups[train]), tuple(source.pairs[train]),
            tuple((c.candidate_index, json.dumps(c.params, sort_keys=True))
                  for c in source.candidates))


def _prepare_group_presence(config: AppConfig, store: AlignmentStore, plans: list[_Scope],
                            manifest: pl.DataFrame, progress: Callable[[str], None] | None) -> None:
    if (not isinstance(store, AlignmentStore) or config.sampling.strategy != "all_samples"
            or config.runtime.amino_acid_matrix != "packed"):
        return
    from phenoradar.amino_acid_group_presence import GroupPresenceCache

    pool = manifest.filter(pl.col("pool").is_in(["train", "validation"]))
    membership = pool.select("species", "group_id").unique()
    if membership["species"].n_unique() != len(membership):
        return
    groups = tuple(frozenset(membership.filter(pl.col("group_id") == group)["species"].to_list())
                   for group in sorted(membership["group_id"].unique().to_list()))
    training = [plan.rows["species"].to_list() for plan in plans]
    training.extend([source.species[i] for i in train]
                    for plan in plans for source in plan.sources.values()
                    for train, _, _ in source.splits)
    settings = config.preprocess.amino_acid
    started = time.monotonic()
    if progress:
        progress(f"AA group coverage: preparing integer counts for {len(groups)} groups.")
    cache = GroupPresenceCache.build(
        store, Path(store._temp.name) / "group_presence.bin", groups,
        settings.aggregation == "tpm_weighted_frequency", settings.site_filter.min_sample_fraction,
        training, min(4, _runtime_n_jobs(config)),
    )
    if cache is None:
        if progress:
            progress("AA group coverage: use the existing per-fold presence masks.")
        return
    store._group_presence = cache
    if progress:
        progress(f"AA group coverage: {len(cache.entries):,} OGs; "
                 f"{cache.path.stat().st_size / 1024**3:.2f} GiB; "
                 f"{time.monotonic() - started:.1f}s.")


def enabled(config: AppConfig) -> bool:
    return (_runtime_n_jobs(config) >= 3 and _selection_is_active(config)
            and config.model_selection.search_strategy == "grid")


def _plan(config: AppConfig, rows: pl.DataFrame, scope: str,
          directory: Path, model_base: int) -> _Scope:
    from phenoradar.amino_acid_run import _arrays

    _, y, groups, _ = _arrays(rows)
    subset = _select_training_groups(config, y, groups, scope=scope, fold_id=scope)
    sampled = _sample_training_sets(config, y, groups, scope, [], subset.group_ids)
    sources = {}
    for sample in range(len(sampled)):
        source_id = _selection_source_sample_set_id(config, sample)
        if source_id in sources:
            continue
        local = rows[sampled[source_id].tolist()]
        names, labels, group_ids, pairs = _arrays(local)
        warnings: list[str] = []
        candidates = generate_candidates(config=config, training_scope_id=scope,
                                         source_sample_set_id=source_id, warnings=warnings)
        sources[source_id] = _Source(candidates, names, labels, group_ids, pairs,
                                    list(_inner_cv_splits(config, labels, group_ids)), warnings)
    return _Scope(scope, rows, sources, directory, model_base)


def _selections(config: AppConfig, plan: _Scope) -> dict[int, Selection]:
    from phenoradar.amino_acid_run import _selected_from_scores

    selections = {}
    for source_id, source in plan.sources.items():
        collected: list[list[dict[str, Any]]] = [[] for _ in source.candidates]
        messages = source.warnings.copy()
        for i in range(len(source.splits)):
            scores, warnings = source.results[i]
            messages.extend(warnings)
            for rows, (_, trials) in zip(collected, scores, strict=True):
                rows.extend(trials)
        scored, trials = [], []
        for candidate, rows in zip(source.candidates, collected, strict=True):
            values = [r["metric_value"] for r in rows if not np.isnan(r["metric_value"])]
            mean = float(np.mean(values)) if values else float("nan")
            trials.extend(rows)
            scored.append(SelectedCandidate(candidate, mean, _score_std_error_from_trial_rows(rows),
                                            config.model_selection.selection_rule))
        selections[source_id] = _selected_from_scores(config, scored), trials, messages
    return selections


def queue_workers(config: AppConfig, usage: SparseUsage, n: int,
                  p: int, scopes: int, refit_n: int | None = None,
                  packed_refit: bool = False) -> tuple[int, int, int]:
    budget = int(memory_budget() * .8)
    # Inner paths retain compressed coefficients, not dense refit/report models.
    inner = worker_bytes(replace(usage, peak_rss_bytes=0), n, p, retained_matrices=0)
    refit = _refit_bytes(usage, n, p, refit_n or n)
    jobs = _runtime_n_jobs(config)
    refits = min(2, scopes, max(1, jobs // 4))
    while refits and budget - refits * refit < inner:
        refits -= 1
    workers = min(jobs - refits, (budget - refits * refit) // inner)
    if (packed_refit and 0 < workers < 3 and refits == 2 and jobs >= 5
            and config.sampling.sampled_set_count == 1
            and config.model_selection.selected_candidate_count == 1
            and usage.matrix_bytes > 0 and usage.peak_rss_bytes > 0):
        # Packed refits keep block references instead of concatenating a second
        # full matrix. Bound audits/models by twice the measured pilot HWM,
        # scaled to the largest refit, as well as the allocation estimate.
        overlap_refit = max(
            _refit_bytes(usage, n, p, refit_n or n, retained_matrices=0),
            int(2 * usage.peak_rss_bytes * max(1, (refit_n or n) / n)),
        )
        overlap_inner = max(inner, int(1.25 * usage.peak_rss_bytes))
        if 3 * overlap_inner + refits * overlap_refit <= budget:
            workers = 3
    return max(1, workers), refits, min(MAX_MATRIX_BUFFER, max(1, inner // 3))


def preprocessing_threads(config: AppConfig, scoring: int, refits: int) -> int:
    """Use remaining CPU slots inside each scoring worker's OG preparation."""
    return max(1, min(4, (_runtime_n_jobs(config) - refits) // scoring))


def refit_preprocessing_threads(config: AppConfig, scoring: int, scoring_threads: int,
                               refits: int, running: list[int]) -> int:
    """Reserve CPU slots for live tasks, including refits admitted before a phase change."""
    available = _runtime_n_jobs(config) - scoring * scoring_threads - sum(running)
    remaining = refits - len(running)
    if available < 1 or remaining < 1:
        return 0
    return max(1, min(4, available // remaining))


def _refit_bytes(usage: SparseUsage, n: int, p: int, refit_n: int,
                 retained_matrices: int = 1) -> int:
    return worker_bytes(replace(usage, matrix_bytes=int(
        usage.matrix_bytes * 1.25 * max(1, refit_n / n)),
                                metadata_bytes=int(usage.metadata_bytes * 1.25), peak_rss_bytes=0),
                        refit_n, int(p * 1.25), retained_matrices=retained_matrices)


def _packed_refit_path(matrix: Any, plans: list[_Scope]) -> bool:
    from phenoradar.amino_acid_packed import PackedAAMatrix
    from phenoradar.glmnet import _PACKED_WORKING_SET_CSC_BYTES

    return (isinstance(matrix, PackedAAMatrix)
            and matrix.nnz * 12 + (matrix.shape[1] + 1) * 4 >= _PACKED_WORKING_SET_CSC_BYTES
            and all(float(c.params.get("alpha", 1)) > 0 and float(c.params.get("lambda", 0)) > 0
                    for plan in plans for source in plan.sources.values()
                    for c in source.candidates))


def _refit(config: AppConfig, plan: _Scope, selections: dict[int, Selection],
           manifest: pl.DataFrame, payload: dict[str, Any], matrix_buffer_bytes: int,
           preprocessing_jobs: int = 1) -> Path:
    from phenoradar import amino_acid_parallel
    from phenoradar.amino_acid_run import fit_scope

    # Recycled pool workers may wait without receiving a task. Load the large
    # input snapshot only for a dispatched refit, never for an idle replacement.
    if preprocessing_jobs < 1:
        raise ValueError("AA preprocessing threads must be positive")
    initialize(payload, 1, matrix_buffer_bytes)
    assert amino_acid_parallel._WORKER is not None
    store, expression = amino_acid_parallel._WORKER
    if plan.name != "final_refit":
        return run_fold(config, store, expression, manifest,
                        plan.name.removeprefix("outer_fold_"), plan.directory,
                        plan.model_base, selections=selections,
                        preprocessing_jobs=preprocessing_jobs)
    plan.directory.mkdir(parents=True)
    tables = plan.directory / "tables"
    tables.mkdir()
    warnings: list[str] = []
    members = fit_scope(config, store, plan.rows, plan.name, tables, warnings, expression,
                        selections=selections, preprocessing_jobs=preprocessing_jobs)
    joblib.dump((members, warnings), plan.directory / "members.joblib")
    store.flush_frequency_caches()
    return plan.directory


def grid_scopes(config: AppConfig, store: AlignmentStore, expression: ExpressionInput | None,
                manifest: pl.DataFrame, folds: list[str], progress: Callable[[str], None] | None,
                ) -> Iterator[tuple[str, Path]]:
    """Preserve fold/candidate ordering while scheduling independent fits globally."""
    from phenoradar.amino_acid_parallel import outer_folds
    from phenoradar.amino_acid_run import _prepare_inner_fold

    with TemporaryDirectory(prefix="phenoradar_aa_queue_") as temporary:
        root = Path(temporary)
        plans = [_plan(config, manifest.filter(
            (pl.col("fold_id") == fold) & (pl.col("pool") == "train")
        ).sort("species"), f"outer_fold_{fold}", root / fold, i * 1_000_000)
                 for i, fold in enumerate(folds)]
        if config.runtime.execution_stage == "full_run":
            rows = manifest.filter(pl.col("pool").is_in(["train", "validation"]))
            plans.append(_plan(config, rows.unique(subset="species").sort("species"),
                               "final_refit", root / "final", len(folds) * 1_000_000))
        _prepare_group_presence(config, store, plans, manifest, progress)
        first = plans[0]
        source_id, source = next(iter(first.sources.items()))
        if progress:
            progress(f"{first.name}: score {len(source.candidates)} candidates; "
                     "prepare queue pilot inner fold.")
        messages: list[str] = []
        pilot = _prepare_inner_fold(config, store, expression, source.species, source.y,
                                    source.groups, source.pairs, source.splits[0], messages)
        refit_n = max(len(s.species) for p in plans for s in p.sources.values())
        workers, refits, buffer = queue_workers(config, store._sparse_usage,
                                                len(pilot.y_train), pilot.x_train.shape[1],
                                                len(plans), refit_n,
                                                _packed_refit_path(pilot.x_train, plans))
        refit_bytes = _refit_bytes(store._sparse_usage, len(pilot.y_train),
                                   pilot.x_train.shape[1], refit_n)
        if not refits:
            del pilot
            # Insufficient memory for concurrent scoring and refitting. Retain
            # the established serial/pilot path instead of exceeding the budget.
            yield from zip(folds, outer_folds(config, store, expression, manifest,
                                              folds, progress), strict=True)
            return
        source.results[0] = (
            _score(config, first.name, source_id, source.candidates, pilot), messages,
        )
        del pilot
        store.flush_frequency_caches()
        from phenoradar.amino_acid_group_states import prepare_frequency_caches

        weighted = config.preprocess.amino_acid.aggregation == "tpm_weighted_frequency"
        preparation_jobs = min(4, _runtime_n_jobs(config))
        if isinstance(store, AlignmentStore):
            prepare_frequency_caches(store, weighted, preparation_jobs)
        child = config.model_copy(deep=True)
        child.runtime.n_jobs = 1
        preprocessing_jobs = preprocessing_threads(config, workers, refits)
        if progress:
            progress(f"AA grid queue: {workers} scoring workers, "
                     f"{refits} short-lived refit workers; "
                     f"matrix buffer {buffer / 1024**3:.2f} GiB/scoring worker; "
                     f"{preprocessing_jobs} OG preprocessing threads/scoring worker.")
        payload = compact_alignment_metadata(snapshot(
            store, expression, shared_frequencies=True, n_jobs=preparation_jobs,
        ))
        with _worker_threads(1), ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize, initargs=(payload, 1, buffer),
        ) as scoring, ProcessPoolExecutor(
            max_workers=_runtime_n_jobs(config), mp_context=multiprocessing.get_context("spawn"),
            max_tasks_per_child=1,
        ) as fitting:
            pending: dict[Future[Any], tuple[int, int | None, int | None]] = {}
            refit_threads: dict[Future[Any], int] = {}
            future: Future[Any]
            # Start final selection early too; its labels never enter outer-CV
            # preprocessing or model selection, and outputs still merge last.
            order = ([0, len(plans) - 1, *range(1, len(plans) - 1)]
                     if plans[-1].name == "final_refit" else list(range(len(plans))))
            share = (expression is None and config.feature_mode == "amino_acid"
                     and config.runtime.amino_acid_matrix == "packed")
            task_groups: dict[tuple[Any, ...], list[tuple[int, int, int]]] = {}
            for index in order:
                plan = plans[index]
                for sid, src in plan.sources.items():
                    for fold_index, split in enumerate(src.splits):
                        if fold_index in src.results:
                            continue
                        task_location = index, sid, fold_index
                        key = _training_key(src, split) if share else task_location
                        task_groups.setdefault(key, []).append(task_location)
            shared_targets: dict[Future[Any], list[tuple[int, int, int]]] = {}
            if progress and share:
                progress(f"AA shared inner training: {sum(map(len, task_groups.values())) + 1} "
                         f"evaluations; {len(task_groups) + 1} training tasks including pilot.")
            for targets in task_groups.values():
                index, sid, fold_index = targets[0]
                plan = plans[index]
                src = plan.sources[sid]
                args = (child, plan.name, sid, src.candidates, src.species, src.y, src.groups,
                        src.pairs, src.splits[fold_index], preprocessing_jobs)
                if len(targets) == 1:
                    future = scoring.submit(_task, *args)
                else:
                    alternatives = []
                    for plan_index, source_id, other_fold in targets[1:]:
                        other = plans[plan_index].sources[source_id]
                        _, valid, label = other.splits[other_fold]
                        alternatives.append((label, [other.species[i] for i in valid],
                                             other.y[valid]))
                    future = scoring.submit(_task_shared, *args, alternatives)
                    shared_targets[future] = targets
                pending[future] = index, sid, fold_index
            submitted: set[int] = set()
            prepared: dict[int, dict[int, Selection]] = {}
            ready: dict[int, Path] = {}
            next_output = 0
            scoring_finished = False
            try:
                while pending or len(submitted) < len(plans):
                    for index, plan in enumerate(plans):
                        if index not in submitted and index not in prepared and all(
                            len(s.results) == len(s.splits) for s in plan.sources.values()
                        ):
                            prepared[index] = _selections(config, plan)
                    running = sum(sid is None for _, sid, _ in pending.values())
                    if not scoring_finished and not any(sid is not None
                                                        for _, sid, _ in pending.values()):
                        scoring.shutdown(wait=True)
                        scoring_finished = True
                        refits = min(_runtime_n_jobs(config), max(refits, running + int(
                            memory_budget() * .8) // refit_bytes))
                        if progress:
                            progress(f"AA grid queue: scoring complete; "
                                     f"up to {refits} refit workers "
                                     "after releasing scoring memory.")
                    for index in list(prepared)[:max(0, refits - running)]:
                        threads = refit_preprocessing_threads(
                            config, 0 if scoring_finished else workers, preprocessing_jobs,
                            refits, list(refit_threads.values()),
                        )
                        if not threads:
                            break
                        plan = plans[index]
                        # Pass selection records, never matrices or fitted inner-fold state.
                        task = replace(plan, sources={})
                        future = fitting.submit(_refit, child, task,
                                                prepared.pop(index), manifest, payload,
                                                min(MAX_MATRIX_BUFFER, buffer * 2), threads)
                        refit_threads[future] = threads
                        pending[future] = index, None, None
                        submitted.add(index)
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        index, source_key, split_index = pending.pop(future)
                        plan = plans[index]
                        if source_key is None:
                            del refit_threads[future]
                            ready[index] = future.result()
                            if progress:
                                progress(f"{plan.name}: queued refit completed.")
                        else:
                            assert split_index is not None
                            completed_targets = shared_targets.pop(future, None)
                            values = future.result()
                            if completed_targets is None:
                                completed_targets = [(index, source_key, split_index)]
                                values = [values]
                            for (target_index, target_source, target_fold), result in zip(
                                completed_targets, values, strict=True,
                            ):
                                target_plan = plans[target_index]
                                completed_source = target_plan.sources[target_source]
                                completed_source.results[target_fold] = result
                                if progress:
                                    label = completed_source.splits[target_fold][2]
                                    progress(f"{target_plan.name}: inner fold {label} scored.")
                    while next_output in ready:
                        plan = plans[next_output]
                        yield plan.name.removeprefix("outer_fold_"), ready.pop(next_output)
                        next_output += 1
            finally:
                for future in pending:
                    future.cancel()
