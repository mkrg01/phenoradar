//! Candidate evaluation retains validation scores and convergence diagnostics.
//! Only the independent outer or final refit is sent to the reporting code.
mod journal;
use super::{Condition, DatasetView, Grid, Outer, Reuse, Scope, Solution, Weighting, ridge_logits};
use crate::{
    amino::{
        design::{Layout, gram::CommonGram},
        views::View,
    },
    config::{LambdaSearch, Penalty, Regularization, Selection as Options, Strategy},
    output::{Reports, Table},
    selection::{
        TuningPaths,
        cache::{Budget, Saved},
        continuation::{self, Checkpoints},
        fallback,
        search::{Batch, Request, Search, blocks},
    },
    split::{self, Fold},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

type Groups = Vec<String>;
// First condition of the training subset and exact ordered training groups.
type Key = (usize, Groups);

pub(super) fn required(opt: &Options) -> usize {
    if opt.inner_cv_strategy == Strategy::Logo {
        2
    } else {
        opt.inner_cv_n_splits
    }
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Entry {
    sparse_null: bool,
    nonzero: Option<usize>,
    lambda: f64,
    quality: crate::solver::FitQuality,
    kkt: Option<f64>,
    bound: Option<f64>,
    score: Option<f64>,
}

type Scores = BTreeMap<Request, Vec<Entry>>;

// An inner training set can be requested by several outer folds. Its
// next extension must outlive a single call to Selection::select.
struct Targets<'a> {
    groups: BTreeSet<Groups>,
    starts: Checkpoints<'a>,
}

impl Targets<'_> {
    fn union(&self, f: &Fold) -> Fold {
        Fold {
            id: f.id.clone(),
            training: f.training.clone(),
            validation: self
                .groups
                .iter()
                .flatten()
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        }
    }
}

struct Pending<'a, 'b> {
    key: Key,
    fold: &'a Fold,
    targets: &'a Targets<'b>,
    missing: Batch,
    file: Option<std::path::PathBuf>,
    replay: Vec<Batch>,
}

impl Pending<'_, '_> {
    fn layout<'d>(&self, d: &'d DatasetView<'_>, arm: usize, view: View<'_>) -> Result<Layout<'d>> {
        let fold = self.targets.union(self.fold);
        let data = super::Training::new(d.samples, d.mapped, d.rows, &fold, arm, true)?;
        let selection = d.support.select(
            Scope::Inner(arm),
            arm,
            &fold.training,
            data.labels.len(),
            d.filter,
        )?;
        Layout::new(
            d.store,
            &data.groups,
            d.filter,
            &data.held_out,
            Some(view),
            selection,
        )
    }
}

#[derive(Clone, Copy)]
struct Schedule {
    width: usize,
    min_free: usize,
}

impl Schedule {
    fn missed(&mut self, spare: usize) {
        // Avoid repeating a partial build on later folds of this subset
        // while the cache has no more space than on the failed attempt.
        self.min_free = spare.saturating_add(1);
    }

    fn can_pair(self, free: usize) -> bool {
        self.width == 1 && self.min_free > 0 && self.min_free <= free
    }
}

/// Bound concurrent designs independently of the number of folds. Allow at
/// most one fold per two requested threads. Small fits saw little benefit
/// above two simultaneous folds. Large fits already use the pool well.
fn fold_width(threads: usize, rows: usize, sites: usize) -> usize {
    let limit = match rows {
        0 | 256.. => return 1,
        1..64 => 2,
        _ => 4,
    };
    // One byte per sample and retained site. Bound concurrent code arrays
    // separately from solver buffers and mixtures.
    let codes = rows.saturating_mul(sites).max(1);
    limit.min(threads / 2).min((2usize << 30) / codes).max(1)
}

pub(super) struct Selection<'a> {
    journal: journal::Journal,
    skipped: BTreeMap<Key, Vec<Batch>>,
    opt: &'a Options,
    budget: &'a Budget,
    common: BTreeMap<usize, Saved<'a, CommonGram>>,
    summary: Table,
    scores: Table,
    plans: BTreeMap<Key, Vec<Fold>>,
    requests: BTreeMap<Key, Targets<'a>>,
    remaining: BTreeMap<Key, usize>,
    results: BTreeMap<Key, BTreeMap<Groups, Scores>>,
    schedules: BTreeMap<usize, Schedule>,
    paired: usize,
}

impl<'a> Selection<'a> {
    pub(super) fn new(opt: &'a Options, out: Reports<'_>, budget: &'a Budget) -> Result<Self> {
        let mut summary = out.writer("selection.tsv")?;
        summary.write_record([
            "condition",
            "fold_id",
            "training_group_ids",
            "status",
            "metric",
            "alpha",
            "lambda_scale",
            "lambda_value",
            "mean",
            "se",
            "n_scored",
            "selected",
            "lambda_search_status",
            "lambda_extension",
            "regularization",
        ])?;
        let mut scores = out.writer("inner_scores.tsv")?;
        scores.write_record([
            "condition",
            "fold_id",
            "inner_fold_id",
            "training_group_ids",
            "validation_group_ids",
            "n_validation",
            "alpha",
            "lambda_value",
            "lambda",
            "metric",
            "score",
            "dual_gap",
            "kkt_max",
            "ridge_gradient_bound",
            "nonzero",
            "objective",
            "weight_sum",
            "relative_gap",
        ])?;
        Ok(Self {
            journal: journal::Journal::new(out.path)?,
            skipped: Default::default(),
            opt,
            budget,
            common: BTreeMap::new(),
            summary,
            scores,
            plans: Default::default(),
            requests: Default::default(),
            remaining: Default::default(),
            results: Default::default(),
            schedules: Default::default(),
            paired: 0,
        })
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        if self.paired > 0 {
            eprintln!(
                "Amino-acid inner CV: shared input decoding, fold pairs = {}",
                self.paired
            );
        }
        self.summary.flush()?;
        self.scores.flush()?;
        Ok(())
    }

    pub(super) fn training_sets(&self, subset: usize) -> impl Iterator<Item = &[String]> {
        self.requests
            .keys()
            .filter_map(move |(i, groups)| (*i == subset).then_some(groups.as_slice()))
    }

    pub(super) fn plan(
        &mut self,
        rows: &BTreeMap<String, Vec<usize>>,
        samples: &[crate::data::Sample],
        outer: &Fold,
        ids: &[usize],
        arms: &[Condition],
    ) -> Result<()> {
        let opt = self.opt;
        let required = required(opt);
        if outer.training.len() < required || !ids.iter().any(|&i| arms[i].tunes()) {
            return Ok(());
        }
        // All conditions in this batch have the same training membership.
        let mut counts = split::Counts::new();
        for g in &outer.training {
            let mut by_class = [0; 2];
            for &j in &rows[g] {
                let s = &samples[j];
                if s.eligible[ids[0]] {
                    by_class[s.positive as usize] += 1;
                }
            }
            ensure!(by_class != [0, 0], "no eligible training rows in group {g}");
            counts.insert(g.clone(), by_class);
        }
        let folds = split::grouped(counts, opt.inner_cv_strategy, required, opt.seed)?;

        for f in &folds {
            let key = (ids[0], f.training.clone());
            *self.remaining.entry(key.clone()).or_default() += 1;
            self.requests
                .entry(key)
                .or_insert_with(|| Targets {
                    groups: BTreeSet::new(),
                    starts: Checkpoints::new(self.budget),
                })
                .groups
                .insert(f.validation.clone());
        }
        self.plans.insert((ids[0], outer.training.clone()), folds);
        Ok(())
    }

    pub(super) fn prepare(
        &mut self,
        d: &DatasetView<'_>,
        ids: &[usize],
        arms: &[Condition],
    ) -> Result<()> {
        let Some(arm) = ids.iter().copied().find(|&i| arms[i].tunes()) else {
            return Ok(());
        };
        if let Some(view) = d.store.views.get(Scope::Inner(arm)) {
            let sites = d
                .support
                .site_bound(Scope::Inner(arm), arm, &d.store.profiles);
            let width = fold_width(rayon::current_num_threads(), view.rows(), sites);
            self.schedules.insert(
                ids[0],
                Schedule {
                    width,
                    min_free: Layout::estimate(view.rows(), sites),
                },
            );
            eprintln!(
                "Amino-acid inner CV for {}: up to {width} simultaneous folds ({} eligible samples, at most {sites} sites)",
                arms[arm].name,
                view.rows()
            );
        }
        if ids.iter().any(|&i| {
            arms[i].tunes() && arms[i].feature_weighting == Weighting::None && arms[i].has_ridge()
        }) && let Some(base) = d.common_gram(arm, self.training_sets(ids[0]), self.budget)?
        {
            self.common.insert(ids[0], base);
        }
        Ok(())
    }

    pub(super) fn select(
        &mut self,
        d: &DatasetView<'_>,
        outer: &[Outer<'_>],
        ids: &[usize],
        arms: &[Condition],
        refit: bool,
    ) -> Result<BTreeMap<usize, Penalty>> {
        let first = outer[0].0;
        let mut selected = BTreeMap::new();
        let tune: Vec<_> = ids.iter().copied().filter(|&i| arms[i].tunes()).collect();
        let opt = self.opt;
        let required = required(opt);
        let groups = first.training.join(" ");
        let units = |i: usize| arms[i].lambda_scale.name();
        for &i in ids {
            let a = &arms[i];
            let (status, p) = if !a.tunes() {
                ("fixed", a.penalty(a.alphas()[0], a.lambdas()[0]))
            } else if first.training.len() < required {
                ("insufficient_groups", fallback(a, opt)?)
            } else {
                continue;
            };
            for &(outer, _) in outer {
                self.summary.serialize((
                    &a.name,
                    &outer.id,
                    &groups,
                    status,
                    "",
                    p.alpha,
                    units(i),
                    p.lambda,
                    "",
                    "",
                    0,
                    true,
                    status,
                    0,
                    p.name(),
                ))?;
            }

            selected.insert(i, p);
        }
        if selected.len() == ids.len() {
            return Ok(selected);
        }
        let folds = self
            .plans
            .get(&(ids[0], first.training.clone()))
            .context("missing inner folds")?;
        let metric = opt.selection_metric;
        let mut searches: Vec<_> = tune
            .iter()
            .map(|&i| (i, Search::new(i, &arms[i], opt)))
            .collect();
        let budget = (opt.lambda_search == LambdaSearch::Auto && opt.cache_mib != Some(0))
            .then_some(self.budget);
        let schedule = self.schedules.entry(ids[0]).or_insert(Schedule {
            width: 1,
            min_free: 0,
        });
        let width = schedule.width;
        let common = self.common.get(&ids[0]).map(|s| &s.value);
        let mut cache: Vec<_> = folds
            .iter()
            .map(|_| Reuse::new(Scope::Inner(tune[0]), budget, common))
            .collect();
        let mut round = 0;
        loop {
            round += 1;
            let mut batch = Batch::new();
            for (_, search) in &searches {
                search.request(&mut batch);
            }
            if batch.is_empty() {
                break;
            }
            // Each inner training set has one owner in this round. Deduplicate
            // across outer folds before dispatch and only merge on the caller.
            let mut pending = Vec::new();
            let mut restored = 0;
            for (f, reuse) in folds.iter().zip(&mut cache) {
                let key = (ids[0], f.training.clone());
                let mut missing = batch.clone();
                if let Some(existing) = self.results.get(&key).and_then(|s| s.get(&f.validation)) {
                    missing.retain(|r, _| !existing.contains_key(r));
                }
                if !missing.is_empty() {
                    let destinations =
                        self.requests.get(&key).context("missing validation plan")?;
                    let file = self.journal.file(&key, &destinations.groups, &missing)?;
                    if let Some(path) = &file
                        && path.try_exists()?
                    {
                        let rows = journal::read(path)?;
                        let saved = self.results.entry(key.clone()).or_default();
                        for (groups, entries) in rows {
                            saved.entry(groups).or_default().extend(entries);
                        }
                        if missing
                            .keys()
                            .any(|&r| continuation::chain(r, arms, opt).is_some())
                        {
                            self.skipped.entry(key).or_default().push(missing);
                        }
                        restored += 1;
                        continue;
                    }
                    let replay = if missing
                        .keys()
                        .any(|&r| r.step < 0 && continuation::chain(r, arms, opt).is_some())
                    {
                        self.skipped.remove(&key).unwrap_or_default()
                    } else {
                        vec![]
                    };
                    pending.push((
                        Pending {
                            file,
                            replay,
                            key,
                            fold: f,
                            targets: destinations,
                            missing,
                        },
                        reuse,
                    ));
                }
            }
            // Explicit batches bound the number of live designs even if a
            // nested parallel solver yields a worker to another fold.
            let pair_view = d.store.views.get(Scope::Inner(tune[0])).filter(|_| {
                schedule.can_pair(self.budget.available())
                    && batch
                        .keys()
                        .all(|r| arms[r.arm].kind(r.ai) == Regularization::ElasticNet)
            });
            if restored > 0 {
                eprintln!(
                    "[phenoradar] reused {restored} inner CV batches for {}",
                    first.id
                );
            }
            let progress = crate::workflow::progress::Progress::new(
                &self.journal.stage,
                format!("inner CV for {}, round {round}, training sets", first.id),
                pending.len(),
            );
            let batch_width = if pair_view.is_some() { 2 } else { width };
            for group in pending.chunks_mut(batch_width) {
                // Never stack paired preparation on parallel folds or a
                // cached design. Both solves still use the entire pool in turn.
                if let Some(view) = pair_view
                    && let [(left, first), (right, second)] = group
                    && first.design.is_none()
                    && second.design.is_none()
                    && schedule.can_pair(self.budget.available())
                {
                    let spare = self.budget.available();
                    let (a, b) = left.layout(d, tune[0], view)?.pair(
                        right.layout(d, tune[0], view)?,
                        d.store,
                        view,
                        spare,
                    )?;
                    first.ready = Some(a);
                    if let Some(b) = b {
                        let bytes = b.retained_bytes();
                        second.design = self.budget.save((None, false, b), bytes);
                    }
                    if second.design.is_some() {
                        self.paired += 1;
                    } else {
                        schedule.missed(spare);
                    }
                }
                for chunk in group.chunks_mut(width) {
                    let computed: Vec<_> = chunk
                        .par_iter_mut()
                        .map(|(task, reuse)| {
                            let mut solve = |batch: &Batch| {
                                evaluate(d, task.fold, task.targets, arms, opt, batch, reuse)
                            };
                            for earlier in &task.replay {
                                solve(earlier)?;
                            }
                            let rows = solve(&task.missing)?;
                            if let Some(path) = &task.file {
                                journal::save(path, &rows)?;
                            }
                            progress.advance();
                            Ok(rows)
                        })
                        .collect::<Result<_>>()?;
                    for ((task, _), results) in chunk.iter().zip(computed) {
                        let saved = self.results.entry(task.key.clone()).or_default();
                        for (groups, entries) in results {
                            saved.entry(groups).or_default().extend(entries);
                        }
                    }
                }
            }
            let held: Vec<_> = folds
                .iter()
                .map(|f| &self.results[&(ids[0], f.training.clone())][&f.validation])
                .collect();
            for (i, search) in &mut searches {
                search.advance(
                    &arms[*i],
                    opt,
                    |req, li| held.iter().all(|scores| scores[&req][li].sparse_null),
                    |req, li| {
                        held.iter()
                            .filter_map(|scores| scores[&req][li].score)
                            .collect()
                    },
                )?;
            }
        }
        let mut ordered = vec![];
        for (i, search) in &searches {
            let a = &arms[*i];
            let label = if refit {
                "final fit".to_owned()
            } else {
                format!("CV fold {}", first.id)
            };
            let (points, best) = search.finish(opt, &a.name, &label)?;
            selected.insert(*i, points[best].0.penalty);
            for (j, (point, status)) in points.into_iter().enumerate() {
                let p = point.penalty;
                let c = point.score;
                for &(outer, _) in outer {
                    self.summary.serialize((
                        &a.name,
                        &outer.id,
                        &groups,
                        "cv",
                        metric.name(),
                        p.alpha,
                        units(*i),
                        c.lambda,
                        c.mean,
                        c.se,
                        c.n,
                        j == best,
                        status,
                        point.request.step,
                        p.name(),
                    ))?;
                }
                ordered.push(point);
            }
        }
        ordered.sort_by(|a, b| {
            (a.request.arm, a.request.ai)
                .cmp(&(b.request.arm, b.request.ai))
                .then(b.penalty.lambda.total_cmp(&a.penalty.lambda))
        });
        for f in folds {
            let train = f.training.join(" ");
            let valid = f.validation.join(" ");
            let key = (ids[0], f.training.clone());
            let n = f
                .validation
                .iter()
                .flat_map(|g| &d.rows[g])
                .filter(|&&j| d.samples[j].eligible[ids[0]])
                .count();
            let rows = &self.results[&key][&f.validation];
            for p in &ordered {
                let e = rows[&p.request][p.li];
                for &(outer, _) in outer {
                    self.scores.serialize((
                        &arms[p.request.arm].name,
                        &outer.id,
                        &f.id,
                        &train,
                        &valid,
                        n,
                        p.penalty.alpha,
                        p.penalty.lambda,
                        e.lambda,
                        metric.name(),
                        e.score,
                        e.quality.dual_gap,
                        e.kkt,
                        e.bound,
                        e.nonzero,
                        (
                            e.quality.objective,
                            e.quality.weight_sum,
                            e.quality.relative_gap(),
                        ),
                    ))?;
                }
            }
            let remaining = self
                .remaining
                .get_mut(&key)
                .context("unplanned inner fit")?;
            *remaining -= 1;
            if *remaining == 0 {
                self.results.remove(&key);
                self.requests.remove(&key);
                self.remaining.remove(&key);
            }
        }
        Ok(selected)
    }
}

/// Fit on one training set and project onto the union of requested validation
/// rows. Score each validation group set separately, including overlapping sets.
fn evaluate<'s>(
    d: &DatasetView<'s>,
    f: &Fold,
    targets: &Targets<'_>,
    arms: &[Condition],
    opt: &Options,
    batch: &Batch,
    reuse: &mut Reuse<'s, '_>,
) -> Result<BTreeMap<Groups, Scores>> {
    let destinations = &targets.groups;
    let metric = opt.selection_metric;
    let union = targets.union(f);
    let mut results: BTreeMap<Groups, Vec<Entry>> =
        destinations.iter().map(|k| (k.clone(), vec![])).collect();
    // Scope reuse to this training subset, training set and validation union.
    let mut paths = TuningPaths::default();
    let mut slots = Vec::new();
    let blocks = blocks(batch, arms);
    let mut active: Vec<_> = blocks.iter().map(|b| b.requests[0].arm).collect();
    active.dedup();
    d.visit(&union, &active, arms, reuse, |i, x, data, shared| {
        for block in blocks.iter().filter(|b| b.requests[0].arm == i) {
            let a = &block.arm;
            let mut grid = Grid::new(x, data, a, d.options, &mut shared.initial)?;
            let chain = continuation::chain(block.requests[0], arms, opt);
            // Duplicate auto grids need one owner even if an intervening
            // condition populated the optional intercept-only scan.
            let context = (a.feature_weighting, chain.is_none() && grid.seeded(), chain);
            grid.alpha_indices.clear();
            for &req in &block.requests {
                let (indices, new) = paths.register(context, a, a.alphas()[req.ai], &grid.order);
                slots.push((req, indices));
                if new {
                    grid.alpha_indices.push(req.ai);
                }
            }
            if grid.alpha_indices.is_empty() {
                continue;
            }
            let mut fits = Vec::new();
            let mut entries = Vec::new();
            let mut predictions = vec![];
            grid.visit(
                &mut shared.gram,
                Some(targets.starts.link(chain, opt.max_lambda_extensions)),
                |point, solution| {
                    // Dual ridge does not materialize inner slopes. Never
                    // recover millions of coefficients just for reporting.
                    let mut nonzero = None;
                    let mut sparse_null = false;
                    let (quality, kkt, bound) = match solution {
                        Solution::Ridge(fit, cross) => {
                            predictions.push(ridge_logits(&fit, x, cross, &data.held_out)?);
                            (fit.quality, None, Some(fit.gradient_bound))
                        }
                        Solution::Sparse(fit, _) => {
                            sparse_null = fit.coefficients.is_empty();
                            nonzero = Some(crate::solver::reported_nonzero(
                                fit.coefficients.iter().map(|&(_, v)| v),
                            ));
                            fits.push((fit.intercept, fit.coefficients));
                            (
                                fit.certificate.quality(),
                                Some(fit.certificate.kkt_max),
                                None,
                            )
                        }
                    };
                    entries.push(Entry {
                        sparse_null,
                        nonzero,
                        lambda: point.lambda,
                        quality,
                        kkt,
                        bound,
                        score: None,
                    });
                    Ok(())
                },
            )?;
            if !fits.is_empty() {
                predictions = x()?.logits_batch(&data.held_out, &fits)?;
            }
            ensure!(
                predictions.len() == entries.len(),
                "missing candidate predictions"
            );
            for (groups, bucket) in &mut results {
                let rows: Vec<_> = data
                    .validation
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| groups.contains(&s.group))
                    .map(|(j, s)| (j, s.positive))
                    .collect();
                for (&entry, z) in entries.iter().zip(&predictions) {
                    let score = metric.score_labels(rows.iter().map(|&(j, y)| (y, z[j])))?;
                    bucket.push(Entry { score, ..entry });
                }
            }
        }
        Ok(())
    })
    .with_context(|| format!("inner fold {}", f.id))?;

    let mut out = BTreeMap::new();
    for (groups, entries) in results {
        ensure!(
            entries.len() == paths.score_count,
            "incomplete tuning paths"
        );
        let rows = slots
            .iter()
            .map(|(req, indices)| (*req, indices.iter().map(|&j| entries[j]).collect()))
            .collect();
        out.insert(groups, rows);
    }
    Ok(out)
}

#[test]
fn fold_width_bounds_live_work_by_threads_and_design_size() {
    let sites = 4_563_326;
    assert_eq!(fold_width(8, 40, sites), 2);
    assert_eq!(fold_width(8, 116, sites), 4);
    assert_eq!(fold_width(8, 1044, sites), 1);
    for (threads, expected) in [(1, 1), (2, 1), (3, 1), (4, 2), (7, 3), (8, 4), (32, 4)] {
        assert_eq!(fold_width(threads, 64, sites), expected);
    }
    assert_eq!(fold_width(8, 63, sites), 2);
    assert_eq!(fold_width(8, 256, 10), 1);
    assert_eq!(fold_width(8, 128, 8 << 20), 2);
    assert_eq!(fold_width(8, 128, 16 << 20), 1);
    assert_eq!(fold_width(8, 128, usize::MAX), 1);
}

#[test]
fn paired_builds_need_a_spare_design_and_a_single_live_solve() {
    let schedule = Schedule {
        width: 1,
        min_free: 512,
    };
    assert!(schedule.can_pair(512));
    assert!(!schedule.can_pair(511));
    assert!(!schedule.can_pair(0));
    assert!(
        !Schedule {
            width: 2,
            ..schedule
        }
        .can_pair(usize::MAX)
    );
    assert!(
        !Schedule {
            min_free: 0,
            ..schedule
        }
        .can_pair(1024)
    );
}

#[test]
fn failed_preparation_requires_more_space_before_retrying() {
    let min_free = Layout::estimate(100, 10);
    assert!(min_free > 100 * 10);
    assert_eq!(Layout::estimate(100, usize::MAX), usize::MAX);
    let mut schedule = Schedule { width: 1, min_free };
    assert!(schedule.can_pair(2 * min_free));
    schedule.missed(2 * min_free);
    assert!(!schedule.can_pair(2 * min_free));
    assert!(schedule.can_pair(3 * min_free));
}
