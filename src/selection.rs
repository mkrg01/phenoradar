//! Model selection on training groups only. A job may serve several outer
//! fits, but contributes scores only for each fit's own inner holdouts.
pub(crate) mod cache;
pub(crate) mod continuation;
pub(crate) mod search;
use crate::features::{FitSet, Recipe};
use crate::output::{Reports, Table};
use crate::{
    config::{Condition, Metric, Penalty, Rule, Selection, Strategy},
    pipeline::{Pool, ValidationRows},
    solver::{self, Diagnostics, Problem},
    split::{self, Fold},
};
use anyhow::{Context, Result};
use continuation::Checkpoints;
use rayon::prelude::*;
use search::{Batch, Request, Search, blocks};
use std::collections::{BTreeMap, BTreeSet};

pub struct Tables {
    stage: std::path::PathBuf,
    summary: Table,
    inner: Table,
}

#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) lambda: f64,
    pub(crate) mean: f64,
    pub(crate) se: Option<f64>,
    pub(crate) n: usize,
}

pub(crate) fn choose(grid: &[Candidate], metric: Metric, rule: Rule) -> Result<usize> {
    let loss = |c: &Candidate| {
        if matches!(metric, Metric::LogLoss) {
            c.mean
        } else {
            -c.mean
        }
    };
    let best = (0..grid.len())
        .min_by(|&i, &j| loss(&grid[i]).total_cmp(&loss(&grid[j])))
        .unwrap();
    if rule == Rule::Best {
        return Ok(best);
    }
    let limit = loss(&grid[best])
        + grid[best]
            .se
            .context("one_se needs at least two scored folds")?;
    Ok((0..grid.len())
        .filter(|&i| loss(&grid[i]) <= limit)
        .max_by(|&i, &j| grid[i].lambda.total_cmp(&grid[j].lambda).then(j.cmp(&i)))
        .unwrap())
}

fn inner_plan(pool: &Pool, ids: &[String], opt: &Selection) -> Result<Vec<Fold>> {
    let k = if opt.inner_cv_strategy == Strategy::Logo {
        2
    } else {
        opt.inner_cv_n_splits
    };
    if ids.len() < k {
        return Ok(vec![]);
    }
    let mut sizes = split::Counts::new();
    for id in ids {
        let mut counts = [0; 2];
        for &i in &pool.eligible[id] {
            counts[usize::from(pool.inputs.samples[i].positive)] += 1;
        }
        sizes.insert(id.clone(), counts);
    }
    split::grouped(sizes, opt.inner_cv_strategy, k, opt.seed)
}

struct Validation {
    job: usize,
    n: usize,
    scores: BTreeMap<Request, Vec<Score>>,
}

type Score = (Option<f64>, Diagnostics, solver::Resolved);
type Results = BTreeMap<Vec<String>, Validation>;

type Matrices = (crate::features::Training, faer::Mat<f64>);
struct FoldCache<'b> {
    compact: bool,
    starts: Checkpoints<'b>,
    budget: &'b cache::Budget,
    recipes: &'b cache::Budget,
    recipe: std::sync::OnceLock<cache::Saved<'b, Recipe>>,
    matrices: std::sync::OnceLock<cache::Saved<'b, Matrices>>,
    solver: solver::Prepared<'b>,
}

fn matrix_bytes((train, x): &Matrices) -> usize {
    use cache::{allocation, matrix};
    matrix(&train.x)
        + matrix(x)
        + allocation(&train.rows)
        + allocation(&train.weights)
        + allocation(&train.labels)
        + allocation(&train.retained)
        + allocation(&train.transform.features)
}

// Estimate each distinct training set once, before parallel jobs compete
// for the cache. Decisions use sample counts only, never held-out values.
fn compact_grams(available: usize, rows: impl IntoIterator<Item = usize>) -> bool {
    available > 0
        && rows
            .into_iter()
            .map(|n| n.saturating_mul(n).saturating_mul(size_of::<f64>()))
            .fold(0usize, usize::saturating_add)
            > available
}

#[test]
fn gram_cache_switches_only_when_the_estimate_exceeds_the_budget() {
    let bytes = (3 * 3 + 4 * 4) * size_of::<f64>();
    assert!(!compact_grams(0, [3, 4]));
    assert!(!compact_grams(bytes, [3, 4]));
    assert!(compact_grams(bytes - 1, [3, 4]));
    assert!(compact_grams(bytes, [usize::MAX, 3]));
}

impl<'b> FoldCache<'b> {
    fn new(budget: &'b cache::Budget, recipes: &'b cache::Budget, compact: bool) -> Self {
        Self {
            compact,
            budget,
            starts: Checkpoints::new(budget),
            recipes,
            recipe: Default::default(),
            matrices: Default::default(),
            solver: Default::default(),
        }
    }

    fn evaluate(
        &self,
        pool: &Pool,
        key: usize,
        fresh: &mut Option<crate::features::Training>,
        valid: &BTreeSet<Vec<String>>,
        batch: &Batch,
        width: usize,
    ) -> Result<Results> {
        let budget = self.budget;
        let mut registry = TuningPaths::default();
        let mut slots = Vec::new();
        for block in blocks(batch, &pool.inputs.config.conditions) {
            let order = block.arm.lambda_order();
            for req in block.requests {
                let cfg = &pool.inputs.config;
                let chain = continuation::chain(req, &cfg.conditions, &cfg.model_selection);
                let (indices, _) =
                    registry.register(chain, &block.arm, block.arm.alphas()[req.ai], &order);
                slots.push((req, indices));
            }
        }
        let paths = registry.paths;
        let mut results = Results::new();
        let held = ValidationRows::new(valid.iter().flatten(), &pool.eligible);
        for ids in valid {
            results.insert(
                ids.clone(),
                Validation {
                    job: key,
                    n: ids.iter().map(|id| pool.eligible[id].len()).sum(),
                    scores: BTreeMap::new(),
                },
            );
        }
        let inputs = pool.inputs;
        let metric = inputs.config.model_selection.selection_metric;
        let held_x = fresh.as_ref().map(|train| {
            pool.cache
                .apply(&train.transform, &inputs.data, &held.indices)
        });
        let (fit, x) = fresh
            .as_ref()
            .zip(held_x.as_ref())
            .or_else(|| self.matrices.get().map(|m| (&m.value.0, &m.value.1)))
            .context("missing expression training design")?;
        let mut problem = Problem::resume(
            fit,
            inputs.config.solvers(),
            &self.solver,
            paths.iter().any(|(_, _, p)| p[0].alpha == 0.),
        );
        let score = |problem: &mut Problem<'_>,
                     (chain, _, path): &(Option<Request>, usize, Vec<Penalty>)|
         -> Result<_> {
            let mut scores = Vec::with_capacity(path.len() * valid.len());
            problem.visit_validation(
                path,
                x,
                self.starts
                    .link(*chain, inputs.config.model_selection.max_lambda_extensions),
                |logits, diagnostics, resolved| {
                    for ids in valid {
                        let pairs = held.pairs(ids, logits);
                        scores.push((
                            metric.score(&inputs.samples, &pairs)?,
                            diagnostics,
                            resolved,
                        ));
                    }
                    Ok(())
                },
            )?;
            Ok(scores)
        };
        // Parallelize independent sparse paths only when there are fewer
        // training jobs than workers. Keep one shared Ridge Gram matrix.
        let mut remaining = paths.as_slice();
        let mut all_scores = Vec::with_capacity(registry.score_count * valid.len());
        while !remaining.is_empty() {
            let n = remaining
                .iter()
                .take(width)
                // An Elastic Net continuation needs the endpoint of
                // the previous decade, even when both share this design.
                .take_while(|(chain, _, p)| {
                    p[0].alpha > 0. && chain.map(|r| r.step) == remaining[0].0.map(|r| r.step)
                })
                .count()
                .max(1);
            let (batch, tail) = remaining.split_at(n);
            remaining = tail;
            if n == 1 {
                all_scores.extend(score(&mut problem, &batch[0])?);
            } else {
                let scores = batch
                    .par_iter()
                    .map(|path| score(&mut problem.sparse_worker(), path))
                    .collect::<Result<Vec<_>>>()?;
                all_scores.extend(scores.into_iter().flatten());
            }
        }
        for (k, r) in results.values_mut().enumerate() {
            for (req, indices) in &slots {
                r.scores.insert(
                    *req,
                    indices
                        .iter()
                        .map(|&index| all_scores[index * valid.len() + k])
                        .collect(),
                );
            }
        }
        if budget.available() > 0 || self.recipes.available() > 0 {
            problem.retain(&self.solver, budget, self.compact);
            if let Some(pair) = fresh.take().zip(held_x) {
                let bytes = matrix_bytes(&pair);
                match if self.solver.has_compact_gram() {
                    Err(pair)
                } else {
                    budget.try_design(pair, bytes)
                } {
                    Ok(mut saved) => {
                        // truncate changes the logical width but keeps the original
                        // allocation. Only compact matrices we will actually retain.
                        let train = &mut saved.value.0;
                        if train.x.ncols() < train.retained.len() {
                            train.x = train.x.as_ref().to_owned();
                        }
                        let _ = self.matrices.set(saved);
                    }
                    Err((mut train, _))
                        if self.recipe.get().is_none() && self.recipes.available() > 0 =>
                    {
                        train.transform.features.shrink_to_fit();
                        train.retained.shrink_to_fit();
                        let bytes = cache::allocation(&train.transform.features)
                            + cache::allocation(&train.retained);
                        let recipe = Recipe {
                            transform: train.transform,
                            retained: train.retained,
                        };
                        if let Some(saved) = self.recipes.save(recipe, bytes) {
                            let _ = self.recipe.set(saved);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(results)
    }
}

/// Index entire descending paths. Adding or dropping a step could change
/// the warm start, especially for LASSO with tied solutions.
#[derive(Default)]
pub(crate) struct TuningPaths<C> {
    paths: Vec<(C, usize, Vec<Penalty>)>,
    pub(crate) score_count: usize,
}

impl<C: PartialEq> TuningPaths<C> {
    /// Return score indices in configuration order and whether the caller must solve this path.
    pub(crate) fn register<W>(
        &mut self,
        context: C,
        arm: &Condition<W>,
        alpha: f64,
        order: &[usize],
    ) -> (Vec<usize>, bool) {
        let path: Vec<_> = order
            .iter()
            .map(|&j| arm.penalty(alpha, arm.lambdas()[j]))
            .collect();
        let (start, new) = if let Some((_, start, _)) = self
            .paths
            .iter()
            .find(|(c, _, p)| *c == context && *p == path)
        {
            (*start, false)
        } else {
            let start = self.score_count;
            self.score_count += path.len();
            self.paths.push((context, start, path));
            (start, true)
        };
        let mut rank = vec![0; order.len()];
        for (j, &li) in order.iter().enumerate() {
            rank[li] = start + j;
        }
        (rank, new)
    }
}

pub(crate) fn fallback<W>(arm: &Condition<W>, opt: &Selection) -> Result<Penalty> {
    let a = if arm.alphas().len() > 1 {
        opt.insufficient_groups_alpha.context(
            "set insufficient_groups_alpha for an alpha grid with too few training groups",
        )?
    } else {
        arm.alphas()[0]
    };
    let l = if arm.lambdas().len() > 1 {
        opt.insufficient_groups_lambda.context(
            "set insufficient_groups_lambda for a lambda grid with too few training groups",
        )?
    } else {
        arm.lambdas()[0]
    };
    let penalty = arm.penalty(a, l);
    penalty.validate_kind()?;
    Ok(penalty)
}

impl Tables {
    pub fn new(out: Reports<'_>) -> Result<Self> {
        let mut summary = out.writer("selection.tsv")?;
        summary.write_record([
            "condition",
            "fit_id",
            "training_group_ids",
            "status",
            "metric",
            "lambda",
            "mean",
            "se",
            "n_scored",
            "selected",
            "regularization",
            "alpha",
            "coefficient_constraint",
            "feature_weighting",
            "lambda_scale",
            "lambda_value",
            "lambda_search_status",
            "lambda_extension",
        ])?;
        let mut inner = out.writer("inner_scores.tsv")?;
        inner.write_record(
            [
                "condition",
                "fit_id",
                "inner_fold_id",
                "inner_fit_id",
                "training_group_ids",
                "validation_group_ids",
                "n_validation",
                "lambda",
                "metric",
                "score",
            ]
            .into_iter()
            .chain(solver::DIAGNOSTIC_FIELDS),
        )?;
        Ok(Self {
            summary,
            inner,
            stage: out.path.to_owned(),
        })
    }

    /// Return one chosen penalty per distinct outer training set and arm.
    pub fn select(
        &mut self,
        pool: &Pool,
        arms: &[usize],
        training: &[&[String]],
        refit: bool,
    ) -> Result<Vec<Vec<Penalty>>> {
        let config = &pool.inputs.config;
        let opt = &config.model_selection;
        let metric = opt.selection_metric.name();
        let mut jobs = BTreeMap::<Vec<String>, BTreeSet<Vec<String>>>::new();
        let mut plans = vec![];
        let mut searches = Vec::new();
        let tune: Vec<_> = arms
            .iter()
            .copied()
            .filter(|&i| config.conditions[i].tunes())
            .collect();
        for ids in training {
            let plan = if tune.is_empty() {
                vec![]
            } else {
                inner_plan(pool, ids, opt)?
            };
            for f in &plan {
                jobs.entry(f.training.clone())
                    .or_default()
                    .insert(f.validation.clone());
            }
            let mut by_arm = BTreeMap::new();
            if !plan.is_empty() {
                for &i in &tune {
                    by_arm.insert(i, Search::new(i, &config.conditions[i], opt));
                }
            }
            searches.push(by_arm);
            plans.push(plan);
        }
        let jobs: Vec<_> = jobs.into_iter().collect();
        let index: BTreeMap<_, _> = jobs
            .iter()
            .enumerate()
            .map(|(i, (ids, _))| (ids.as_slice(), i))
            .collect();
        let mut results = vec![];
        results.resize_with(jobs.len(), Results::new);
        let bytes = if opt.lambda_search == crate::config::LambdaSearch::Auto {
            opt.cache_mib.unwrap_or(512) << 20
        } else {
            0
        };
        // Reserve a bounded share for compact recipes so that the first few
        // large Gram matrices do not crowd out all subsequent weighted folds.
        let reserve = if pool.weighting == crate::config::ExpressionWeighting::Cross {
            (bytes / 8).min(jobs.len().saturating_mul(512 << 10))
        } else {
            0
        };
        // When the train-by-train products alone would exceed the available
        // cache, give their triangles priority over the larger designs.
        let available = bytes - reserve;
        let compact = tune
            .iter()
            .any(|&i| config.conditions[i].alphas().contains(&0.))
            && compact_grams(
                available,
                jobs.iter()
                    .map(|(ids, _)| ids.iter().map(|id| pool.eligible[id].len()).sum()),
            );
        let budget = cache::Budget::new(available);
        let recipes = cache::Budget::new(reserve);
        // Job indices refer to the exact ordered training groups and a
        // fixed validation union within this eligibility/weighting pool.
        let mut saved: Vec<_> = (0..jobs.len())
            .map(|_| FoldCache::new(&budget, &recipes, compact))
            .collect();
        let mut round = 0;
        loop {
            round += 1;
            // The same inner training set may serve two or more outer fits.
            // Solve the union once, but consume only the requested scores.
            let mut batches = vec![Batch::new(); jobs.len()];
            for (plan, by_arm) in plans.iter().zip(&searches) {
                for f in plan {
                    let batch = &mut batches[index[f.training.as_slice()]];
                    for search in by_arm.values() {
                        search.request(batch);
                    }
                }
            }
            if batches.iter().all(Batch::is_empty) {
                break;
            }
            // Every job scores its full validation union. A round satisfied
            // by lookahead still advances Search and keeps its endpoints.
            let mut active = Vec::new();
            for (j, batch) in batches.iter_mut().enumerate() {
                if batch.is_empty() {
                    saved[j] = FoldCache::new(&budget, &recipes, compact);
                    continue;
                }
                if let Some(row) = results[j].values().next() {
                    batch.retain(|r, _| !row.scores.contains_key(r));
                }
                if !batch.is_empty() {
                    active.push(j);
                }
            }
            let progress = crate::workflow::progress::Progress::new(
                &self.stage,
                format!("inner CV round {round}, training sets"),
                active.len(),
            );
            let width = (rayon::current_num_threads() / active.len().max(1)).clamp(1, 3);
            let (hits, misses): (Vec<_>, Vec<_>) = active
                .into_iter()
                .partition(|&j| saved[j].matrices.get().is_some());
            let sets: Vec<_> = misses
                .iter()
                .map(|&j| FitSet {
                    ids: &jobs[j].0,
                    recipe: saved[j].recipe.get().map(|s| &s.value),
                })
                .collect();
            let score = |j: usize, mut fit| {
                let (train, valid) = &jobs[j];
                saved[j]
                    .starts
                    .evaluate(&batches[j], &config.conditions, opt, |batch| {
                        saved[j].evaluate(pool, j + 1, &mut fit, valid, batch, width)
                    })
                    .inspect(|_| progress.advance())
                    .map(|r| (j, r))
                    .with_context(|| format!("inner training groups {}", train.join(" ")))
            };
            // Misses still share raw/log TPM columns in the usual batches.
            let (fresh, reused) = rayon::join(
                || pool.map_fits(&sets, |i, fit, _| score(misses[i], Some(fit))),
                || {
                    hits.par_iter()
                        .map(|&j| score(j, None))
                        .collect::<Result<Vec<_>>>()
                },
            );
            for (j, rows) in fresh?.into_iter().chain(reused?) {
                for (valid, row) in rows {
                    use std::collections::btree_map::Entry;
                    match results[j].entry(valid) {
                        Entry::Vacant(e) => {
                            e.insert(row);
                        }
                        Entry::Occupied(mut e) => e.get_mut().scores.extend(row.scores),
                    }
                }
            }
            for (plan, by_arm) in plans.iter().zip(&mut searches) {
                for (&i, search) in by_arm.iter_mut() {
                    search.advance(&config.conditions[i], opt, |req, li| {
                        plan.iter()
                            .filter_map(|f| {
                                results[index[f.training.as_slice()]][&f.validation].scores[&req]
                                    [li]
                                    .0
                            })
                            .collect()
                    })?;
                }
            }
        }
        let mut choices = vec![];
        for &arm in arms {
            let condition = &config.conditions[arm];
            let name = &condition.name;
            let mut chosen = vec![];
            for (i, ids) in training.iter().enumerate() {
                let fit = i + 1;
                let groups = ids.join(" ");
                if !condition.tunes() || plans[i].is_empty() {
                    let (status, p) = if !condition.tunes() {
                        (
                            "fixed",
                            condition.penalty(condition.alphas()[0], condition.lambdas()[0]),
                        )
                    } else {
                        (
                            "insufficient_groups",
                            fallback(condition, opt).with_context(|| {
                                format!("condition {name}, {} training groups", ids.len())
                            })?,
                        )
                    };
                    self.summary.serialize((
                        name,
                        fit,
                        groups,
                        status,
                        "",
                        (p.scale == crate::config::LambdaScale::Absolute).then_some(p.lambda),
                        "",
                        "",
                        0,
                        true,
                        p.name(),
                        p.alpha,
                        p.constraint.name(),
                        pool.weighting.name(),
                        p.scale.name(),
                        (p.lambda, status, 0),
                    ))?;
                    chosen.push(p);
                    continue;
                }
                let label = if refit {
                    "final fit".to_owned()
                } else {
                    format!("CV fit {fit}")
                };
                let (points, best) = searches[i][&arm].finish(opt, name, &label)?;
                chosen.push(points[best].0.penalty);
                for (j, (point, status)) in points.into_iter().enumerate() {
                    for f in &plans[i] {
                        let r = &results[index[f.training.as_slice()]][&f.validation];
                        let (score, diagnostics, resolved) = r.scores[&point.request][point.li];
                        self.inner.serialize((
                            name,
                            fit,
                            &f.id,
                            r.job,
                            f.training.join(" "),
                            f.validation.join(" "),
                            r.n,
                            resolved.lambda,
                            metric,
                            score,
                            diagnostics.fields(resolved, pool.weighting),
                        ))?;
                    }
                    let c = point.score;
                    let p = point.penalty;
                    self.summary.serialize((
                        name,
                        fit,
                        &groups,
                        "cv",
                        metric,
                        (p.scale == crate::config::LambdaScale::Absolute).then_some(c.lambda),
                        c.mean,
                        c.se,
                        c.n,
                        best == j,
                        p.name(),
                        p.alpha,
                        p.constraint.name(),
                        pool.weighting.name(),
                        p.scale.name(),
                        (p.lambda, status, point.request.step),
                    ))?;
                }
            }
            choices.push(chosen);
        }
        self.summary.flush()?;
        self.inner.flush()?;
        Ok(choices)
    }
}

#[test]
fn selection_direction_and_one_se() {
    let values = [0.2, 0.1, 0.1, 0.12];
    let grid: Vec<_> = values
        .into_iter()
        .enumerate()
        .map(|(i, mean)| Candidate {
            lambda: (i + 1) as f64,
            mean,
            se: Some(0.03),
            n: 4,
        })
        .collect();
    assert_eq!(choose(&grid, Metric::LogLoss, Rule::Best).unwrap(), 1);
    assert_eq!(choose(&grid, Metric::LogLoss, Rule::OneSe).unwrap(), 3);
    assert_eq!(choose(&grid, Metric::Mcc, Rule::OneSe).unwrap(), 0);
}

#[test]
fn tuning_reuses_only_complete_paths_and_preserves_yaml_indices() {
    use crate::config::{Alpha, Constraint, Lambda, Regularization};
    let mut arm = Condition {
        name: "a".into(),
        feature_weighting: Default::default(),
        lambda_scale: Default::default(),
        training_subset_col: None,
        regularization: Regularization::ElasticNet,
        alpha: Some(Alpha::Grid(vec![0.2, 0.5])),
        coefficient_constraint: Constraint::None,
        lambda: Lambda::Grid(vec![0.2, 0.5]),
    };
    let mut paths = TuningPaths::default();
    let mut indices = |a: &Condition| {
        (0..a.alphas().len())
            .flat_map(|ai| paths.register((), a, a.alphas()[ai], &a.lambda_order()).0)
            .collect::<Vec<_>>()
    };
    assert_eq!(indices(&arm), [1, 0, 3, 2]);
    arm.alpha = Some(Alpha::Grid(vec![0.5, 0.9, 0.2]));
    arm.lambda = Lambda::Grid(vec![0.5, 0.2]);
    assert_eq!(indices(&arm), [2, 3, 4, 5, 0, 1]);
    arm.alpha = Some(Alpha::Fixed(0.2));
    arm.lambda = Lambda::Grid(vec![0.5, 0.3, 0.2]);
    assert_eq!(indices(&arm), [6, 7, 8]);
    arm.coefficient_constraint = Constraint::Nonnegative;
    assert_eq!(indices(&arm), [9, 10, 11]);
    assert_eq!(paths.score_count, 12);
}
