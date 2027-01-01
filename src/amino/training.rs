//! Amino-acid fits and optional grouped parameter selection. Paths with
//! identical training membership share a single compact design.
mod grid;
mod reuse;
use reuse::Reuse;
mod tuning;
use super::{
    Config, Store,
    design::{
        AminoDesign, Gram, Weighting,
        importance::{Effects, SiteReports, Slopes},
    },
    views::{Requests, Scope},
};
use crate::{
    config::{LambdaScale, SolverOptions, Split, validate_conditions},
    data::{self, Sample},
    matrix::Design,
    solver::{KernelFit, KernelPath, RidgeSlopes, sigmoid},
    sparse::{Certificate, SparsePath},
    split::{self, Fold},
};
use crate::{
    contribution::{Cv, Local, Options, Values},
    final_fit,
    output::{Reports, Table},
    robustness::{Audit, omissions},
};
use anyhow::{Context, Result, ensure};
use grid::{Grid, Shared, Solution};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

pub(super) type Condition = crate::config::Condition<Weighting>;

pub fn fit(file: &Path, out: &Path) -> Result<()> {
    fit_config(Config::<Condition>::load(file)?, out, false, 0, 0, false)
}

pub(super) fn fit_config(
    mut c: Config<Condition>,
    out: &Path,
    refit: bool,
    top: usize,
    profiles: usize,
    score_targets: bool,
) -> Result<()> {
    ensure!(
        !c.write_site_means && c.profile_samples.is_none(),
        "write_site_means and profile_samples are for prepare-aa"
    );
    let conditions = c.conditions.take().context("training needs conditions")?;
    let study = !c.study.training_group_counts.is_empty();
    ensure!(!study || c.split.is_some(), "study requires split");
    let features = c.write_feature_reports.unwrap_or(!study);
    let save = c.save_model.unwrap_or(c.split.is_none());
    ensure!(
        !save || (!study && (refit || matches!(c.split, None | Some(Split::FixedHoldout { .. })))),
        "save_model requires a final fit or single fixed_holdout"
    );
    ensure!(
        save || c.final_fit.is_none(),
        "final_fit requires save_model"
    );
    let predict = save
        && c.final_fit
            .as_ref()
            .map_or(c.split.is_none(), |f| f.predict);
    if study {
        // As for expression studies, lists request nested selection.
        c.model_selection.get_or_insert_with(Default::default);
    }
    let single = c.model_selection.is_some() || !conditions.iter().any(Condition::tunes);
    let cv = !refit && c.split.is_some() && single;
    ensure!(
        cv || c.cv_importance != Some(true),
        "cv_importance requires one fitted model per condition per outer fold"
    );
    let opts = c.contributions(cv);
    ensure!(
        cv || c.cv_contribution != Some(true) || refit,
        "cv_contribution requires one selected model per outer fold"
    );
    ensure!(
        !opts.local() || single,
        "per-sample contributions require one selected model per condition"
    );
    let options = SolverOptions {
        sparse: c.sparse_solver.unwrap_or_default(),
        ridge: c.ridge_solver.unwrap_or_default().method,
    };
    validate_conditions(&conditions, options.sparse)?;
    if let Some(opt) = &c.model_selection {
        opt.validate()?;
    }
    let mut folds = match &c.split {
        None => vec![],
        Some(s @ Split::FixedHoldout { .. }) => split::plan(s)?,
        Some(s) if single => split::plan(s)?,
        _ => anyhow::bail!("automatic or planned training folds require model_selection"),
    };
    let (mut samples, mut targets) = data::labeled_rows(
        &c.dataset.metadata.labeled()?,
        conditions.iter().map(|a| a.training_subset_col.as_deref()),
        &folds,
        predict || score_targets,
    )?;
    if refit {
        split::group_rows(&samples, &folds)?;
        split::final_training(&mut samples, &mut targets, &folds, predict);
        folds.clear();
        c.split = None;
    } else if folds.is_empty()
        && let Some(s) = &c.split
    {
        folds = split::outer(s, &samples)?;
    }
    let rows = split::group_rows(&samples, &folds)?;
    let all = Fold {
        id: "all".to_owned(),
        training: rows.keys().cloned().collect(),
        validation: vec![],
    };
    if folds.is_empty() {
        folds.push(all);
    }
    let (folds, coordinates) = split::expand(folds, &c.study)?;
    // Compact studies can reuse the entire fit across repeats and held-out
    // partitions. Keep the ordinary per-model feature tables independently keyed.
    let compact = !features && !study && (refit || (cv && c.cv_importance == Some(true)));
    let jobs = if !features && !compact && single {
        split::training_jobs(&folds)
            .into_iter()
            .map(|(_, js)| js)
            .collect::<Vec<_>>()
    } else {
        (0..folds.len()).map(|j| vec![j]).collect()
    };
    let mut subsets = BTreeMap::<_, Vec<_>>::new();
    for (i, arm) in conditions.iter().enumerate() {
        subsets.entry(&arm.training_subset_col).or_default().push(i);
    }
    let mut requested = Requests::new();
    // Keep all labeled members available for outer validation, even in pair runs.
    requested.insert(
        Scope::Outer,
        samples.iter().map(|s| s.id.as_str()).collect(),
    );
    if let Some(opt) = &c.model_selection {
        let groups: BTreeSet<_> = folds
            .iter()
            .filter(|f| f.training.len() >= tuning::required(opt))
            .flat_map(|f| &f.training)
            .collect();
        if !groups.is_empty() {
            for ids in subsets.values() {
                if let Some(&i) = ids.iter().find(|&&i| conditions[i].tunes()) {
                    requested.insert(
                        Scope::Inner(i),
                        samples
                            .iter()
                            .filter(|s| groups.contains(&s.group) && s.eligible[i])
                            .map(|s| s.id.as_str())
                            .collect(),
                    );
                }
            }
        }
    }
    let cv_targets = score_targets && !targets.is_empty();
    let usage = if cv_targets {
        super::InputUse::Scoring
    } else {
        super::InputUse::Training
    };
    let mut store = Store::load_inputs(&c, requested, usage)?;

    let mapped = store.map_samples(&samples)?;
    let reports = Reports {
        path: out,
        compression: c.output_compression,
    };
    let residues = c
        .output
        .unwrap_or_default()
        .residue_tables
        .enabled(refit || (save && !cv));
    let mut tables = Tables::open(reports, features, residues, &samples, opts)?;
    if opts.og > 0 && !study && (cv || (refit && !targets.is_empty())) {
        tables.site_reports.selected = Some(Default::default());
    }
    if cv_targets {
        tables.targets = Some(OuterTargets {
            slots: target_slots(&store, targets.iter().map(|t| t.id.as_str()))?,
            n: targets.len(),
            report: crate::metrics::TargetReport::new(reports, &targets)?,
        });
    }
    data::write_manifest(
        reports,
        &c.dataset.metadata.labeled()?,
        conditions.iter().map(|c| c.name.as_str()),
        &samples,
        &folds,
        refit.then_some(targets.as_slice()),
    )?;
    if compact {
        let mut scores = reports.writer("site_scores.tsv")?;
        scores.write_record([
            "model_id",
            "orthogroup",
            "position_1based",
            "raw_importance",
        ])?;
        tables.site_reports.compact = Some(scores);
    }
    if top > 0
        && let Some(e) = &mut tables.effects
    {
        e.tree_sites = Some(Default::default());
    }
    if let Some(opts) = c.final_fit.as_ref().and_then(|f| f.enrichment.as_ref()) {
        ensure!(single, "enrichment requires one final model per condition");
        tables.enrichment = crate::enrichment::Report::open(
            reports,
            Some(opts),
            true,
            store.profiles.iter().map(|p| p.orthogroup.as_str()),
        )?;
    }
    if opts.cv {
        tables.cv = Some(Cv::open(
            reports,
            store
                .profiles
                .iter()
                .map(|p| p.orthogroup.clone())
                .collect(),
        )?);
    }
    if refit {
        tables.final_reports = Some(FinalReports {
            members: final_fit::members_writer(reports)?,
            metrics: final_fit::metrics_writer(reports)?,
            features: final_fit::importance_writer(reports)?,
        });
    }
    if save {
        tables.bundle = Some(super::design::bundle::Writer::open(
            out,
            c.dataset.amino_acid.aggregation,
        )?);
    }
    if cv && c.cv_importance.unwrap_or(features) {
        tables.importance = Some(crate::importance::Report::new(
            reports,
            store
                .profiles
                .iter()
                .map(|p| p.orthogroup.clone())
                .collect(),
        )?);
    }
    if c.split.is_some() {
        crate::pipeline::write_plan(reports, &folds, &coordinates)?;
        if single {
            tables.report = Some(crate::metrics::Report::new(reports, study)?);
        }
    }
    let budget = crate::selection::cache::Budget::new(
        c.model_selection
            .as_ref()
            .map_or(0, |o| o.cache_mib.unwrap_or(1536) << 20),
    );
    let mut chosen = conditions.clone();
    let mut tuning = c
        .model_selection
        .as_ref()
        .map(|opt| tuning::Selection::new(opt, reports, &budget))
        .transpose()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(c.threads)
        .build()?
        .install(|| -> Result<()> {
            if let Some(t) = &mut tuning {
                for job in &jobs {
                    let fold = &folds[job[0]];
                    for ids in subsets.values() {
                        t.plan(&rows, &samples, fold, ids, &conditions)?;
                    }
                }
            }
            let filter = c.preprocess.site_filter;
            let mut support = super::support::Plan::new(rows.keys());
            for ids in subsets.values() {
                // The same design may be reused between arms and grid extensions.
                // Keep all calls if another arm can switch the weighting off.
                let cross = ids
                    .iter()
                    .all(|&i| conditions[i].feature_weighting == Weighting::SiteCross);
                let eligible = || {
                    samples.iter().zip(&mapped).filter_map(|(s, &i)| {
                        s.eligible[ids[0]].then_some((&s.group, i, s.positive))
                    })
                };
                support.request(
                    &store.views,
                    Scope::Outer,
                    ids[0],
                    cross,
                    eligible(),
                    jobs.iter().map(|job| folds[job[0]].training.as_slice()),
                )?;
                if let Some(t) = &tuning
                    && let Some(&i) = ids.iter().find(|&&i| conditions[i].tunes())
                {
                    support.request(
                        &store.views,
                        Scope::Inner(i),
                        i,
                        cross,
                        eligible(),
                        t.training_sets(ids[0]),
                    )?;
                }
            }
            support.prepare(&mut store.views, filter)?;
            store.views.finish()?;
            let dataset = DatasetView {
                store: &store,
                samples: &samples,
                mapped: &mapped,
                rows: &rows,
                filter,
                options,
                support,
                explicit_grid: !single,
            };
            if let Some(t) = &mut tuning {
                for ids in subsets.values() {
                    t.prepare(&dataset, ids, &conditions)?;
                }
            }
            let progress =
                crate::workflow::progress::Progress::new(reports.path, "training sets", jobs.len());
            for job in &jobs {
                let first = &folds[job[0]];
                let outer: Vec<_> = job.iter().map(|&j| (&folds[j], &coordinates[j])).collect();
                let union = Fold {
                    id: first.id.clone(),
                    training: first.training.clone(),
                    validation: outer
                        .iter()
                        .flat_map(|(f, _)| &f.validation)
                        .cloned()
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect(),
                };
                for ids in subsets.values() {
                    let choices = if let Some(t) = &mut tuning {
                        t.select(&dataset, &outer, ids, &conditions, refit)
                            .with_context(|| format!("selection for fold {}", first.id))?
                    } else {
                        BTreeMap::new()
                    };
                    dataset.visit(
                        &union,
                        ids,
                        &conditions,
                        &mut Reuse::new(Scope::Outer, None, None),
                        |i, x, data, shared| {
                            let fixed;
                            let arm = if let Some(p) = choices.get(&i) {
                                let original = &conditions[i];
                                fixed = Condition {
                                    name: original.name.clone(),
                                    feature_weighting: original.feature_weighting,
                                    lambda_scale: original.lambda_scale,
                                    training_subset_col: original.training_subset_col.clone(),
                                    regularization: original.regularization,
                                    coefficient_constraint: p.constraint,
                                    alpha: original
                                        .alpha
                                        .as_ref()
                                        .map(|_| crate::config::Alpha::Fixed(p.alpha)),
                                    lambda: crate::config::Lambda::Fixed(p.lambda),
                                };
                                &fixed
                            } else {
                                &conditions[i]
                            };
                            if save && single {
                                chosen[i] = arm.clone();
                            }
                            tables
                                .solve(x()?, data, arm, options, shared, &outer)
                                .with_context(|| {
                                    format!("condition {}, fold {}", arm.name, first.id)
                                })
                        },
                    )?;
                }
                progress.advance();
            }
            Ok(())
        })?;
    if let Some(t) = &mut tuning {
        t.finish()?;
    }
    if let Some(importance) = tables.importance.take() {
        importance.finish()?;
    }
    if let Some(t) = tables.cv.take() {
        t.finish()?;
    }
    if let Some(t) = &mut tables.local {
        t.flush()?;
    }
    tables.models.flush()?;
    if let Some(t) = &mut tables.site_reports.compact {
        t.flush()?;
    }
    tables.predictions.flush()?;
    if let Some(t) = &mut tables.targets {
        t.report.flush()?;
    }
    if let Some(effects) = &mut tables.effects {
        effects.flush()?;
    }
    if let Some(report) = &mut tables.report {
        for arm in &conditions {
            report.finish_condition(&arm.name, &samples)?;
        }
        report.flush()?;
    }
    if let Some(f) = &mut tables.final_reports {
        f.members.flush()?;
        f.features.flush()?;
    }
    if cv && let Some(keys) = tables.site_reports.selected.take() {
        store.evidence_sites(&c, reports, true, keys)?;
    }
    if profiles > 0 && features && !study {
        store.group_profiles(&c, reports, &samples, refit, profiles)?;
    }
    if let Some(keys) = tables.effects.as_mut().and_then(|e| e.tree_sites.take())
        && tables.final_reports.is_some()
        && let Some(t) =
            crate::workflow::phylogeny::features::Features::fitted(reports, top, Some(&keys))?
    {
        store.tree_features(&c, t)?;
    }
    if let Some(writer) = tables.bundle.take() {
        writer.finish(out)?;
        if !targets.is_empty() {
            let groups = &folds[0].training;
            let enabled = single
                && c.split.is_none()
                && c.final_fit.as_ref().is_none_or(|o| o.block_robustness);
            let mut audit = Audit::open(reports, enabled, &targets, groups.len())?;
            // Cached projections can survive deletion of the raw calls.
            // With no cache the temporary store already owns the raw calls.
            let needs_refits = audit.is_some() && groups.len() > 1;
            let training = (!c.cache.enabled || needs_refits).then_some(store);
            let raw = if c.cache.enabled {
                Some(Store::load_inputs(
                    &c,
                    Requests::new(),
                    super::InputUse::Scoring,
                )?)
            } else {
                None
            };
            if let Some(a) = &mut audit
                && groups.len() > 1
            {
                let store = training.as_ref().unwrap();
                let target_store = raw.as_ref().unwrap_or(store);
                ensure!(
                    store.samples == target_store.samples
                        && store
                            .profiles
                            .iter()
                            .map(|p| (&p.orthogroup, p.sites))
                            .eq(target_store
                                .profiles
                                .iter()
                                .map(|p| (&p.orthogroup, p.sites))),
                    "amino-acid inputs changed before block refits"
                );
                let dataset = DatasetView {
                    store,
                    samples: &samples,
                    mapped: &mapped,
                    rows: &rows,
                    filter: c.preprocess.site_filter,
                    options,
                    support: super::support::Plan::new(rows.keys()),
                    explicit_grid: false,
                };
                rayon::ThreadPoolBuilder::new()
                    .num_threads(c.threads)
                    .build()?
                    .install(|| dataset.refits(groups, &subsets, &chosen, target_store, a))?;
            }
            super::design::bundle::automatic(
                &c,
                raw.or(training).unwrap(),
                reports,
                tables.site_reports.selected.take(),
                final_fit::Evaluation {
                    targets: &targets,
                    metrics: tables.final_reports.as_mut().map(|t| &mut t.metrics),
                    audit,
                },
            )?;
        }
    }
    if let Some(mut reports) = tables.final_reports {
        reports.metrics.flush()?;
    }
    println!("{} amino-acid fits written to {}", tables.id, out.display());
    Ok(())
}

// Keep a cached Ridge extension in sample space. Sparse fits, QR and feature
// reports explicitly request the fold's columns.
type DesignRef<'a> = &'a (dyn Fn() -> Result<&'a AminoDesign<'a>> + Sync + 'a);

struct DatasetView<'a> {
    store: &'a Store,
    samples: &'a [Sample],
    mapped: &'a [usize],
    rows: &'a BTreeMap<String, Vec<usize>>,
    filter: super::SiteFilter,
    options: SolverOptions,
    support: super::support::Plan,
    explicit_grid: bool,
}
impl<'s> DatasetView<'s> {
    fn refits(
        &self,
        groups: &[String],
        subsets: &BTreeMap<&Option<String>, Vec<usize>>,
        arms: &[Condition],
        raw: &Store,
        audit: &mut Audit,
    ) -> Result<()> {
        let slots = target_slots(raw, audit.ids())?;
        let n = audit.ids().count();
        for fold in omissions(groups) {
            for ids in subsets.values() {
                let mut results = vec![];
                let result = self.visit(
                    &fold,
                    ids,
                    arms,
                    &mut Reuse::new(Scope::Outer, None, None),
                    |i, get, data, shared| {
                        let arm = &arms[i];
                        let mut solve = || -> Result<()> {
                            let x = get()?;
                            let grid =
                                Grid::new(get, data, arm, self.options, &mut shared.initial)?;

                            grid.visit(&mut shared.gram, None, |_, fit| {
                                let beta;
                                let (intercept, slopes) = match fit {
                                    Solution::Ridge(m, _) => {
                                        beta = match m.slopes {
                                            RidgeSlopes::Dual(a) => x.transpose_mul(a),
                                            RidgeSlopes::Primal(b) => b,
                                        };
                                        (m.intercept, Slopes::Dense(&beta))
                                    }
                                    Solution::Sparse(ref m, _) => {
                                        (m.intercept, Slopes::Sparse(&m.coefficients))
                                    }
                                };
                                results.push((
                                    &arm.name,
                                    super::design::bundle::refit_logits(
                                        raw, &slots, n, x, intercept, slopes,
                                    ),
                                ));
                                Ok(())
                            })
                        };
                        match solve() {
                            Ok(()) => Ok(()),
                            Err(e) if e.downcast_ref::<std::io::Error>().is_some() => Err(e),
                            Err(e) => {
                                crate::workflow::warning!(
                                    "Warning: {}, omit {}: {e:#}",
                                    arm.name,
                                    fold.id
                                );
                                Ok(())
                            }
                        }
                    },
                );
                for (name, prediction) in results {
                    audit.add(name, &fold.id, &prediction?)?;
                }
                if let Err(e) = result {
                    if e.downcast_ref::<std::io::Error>().is_some() {
                        return Err(e);
                    }
                    crate::workflow::warning!(
                        "Warning: omit {} for {}: {e:#}",
                        fold.id,
                        arms[ids[0]].name
                    );
                }
            }
        }
        Ok(())
    }

    fn visit(
        &self,
        fold: &Fold,
        ids: &[usize],
        arms: &[Condition],
        reuse: &mut Reuse<'s, '_>,
        mut visit: impl FnMut(usize, DesignRef<'_>, &Training<'_>, &mut Shared) -> Result<()>,
    ) -> Result<()> {
        let scope = reuse.scope;
        let (arm, inner) = match scope {
            Scope::Inner(i) => (i, true),
            Scope::Outer => (ids[0], false),
        };
        let data = Training::new(self.samples, self.mapped, self.rows, fold, arm, inner)?;
        let build = |weighting| -> Result<AminoDesign<'s>> {
            let selection =
                self.support
                    .select(scope, arm, &fold.training, data.labels.len(), self.filter)?;
            let mut x = AminoDesign::for_fold(
                self.store,
                &data.groups,
                self.filter,
                &data.held_out,
                self.store.views.get(scope),
                selection,
            )?;
            x.set_weighting(weighting, &data.labels, &data.weights)?;
            Ok(x)
        };
        let (mut previous, mut prepared, mut design) = match reuse.design.take() {
            Some(saved) => {
                let (method, prepared, x) = saved.value;
                (method, prepared, Some(x))
            }
            None => (None, false, reuse.ready.take()),
        };
        let mut shared = Shared::default();
        for &i in ids {
            let a = &arms[i];
            let method = a.feature_weighting;
            if previous != Some(method) {
                if let Some(last) = previous.replace(method) {
                    reuse.retain(last, std::mem::take(&mut shared));
                }
                if let Some(x) = &mut design {
                    x.set_weighting(method, &data.labels, &data.weights)?;
                }
                prepared = false;
            }
            reuse.restore(a, &mut shared);
            if inner && design.is_none() && shared.gram.is_some() && !a.has_sparse() {
                // Rebuild at most once if a QR retry needs the original columns.
                let lazy = std::sync::OnceLock::new();
                let get = || {
                    lazy.get_or_init(|| build(method))
                        .as_ref()
                        .map_err(|e| anyhow::anyhow!("{e:#}"))
                };
                visit(i, &get, &data, &mut shared)?;
                design = lazy.into_inner().transpose()?;
                continue;
            }
            let x = match &mut design {
                Some(x) => x,
                None => design.insert(build(method)?),
            };
            if (inner || (self.explicit_grid && a.tunes())) && !prepared && a.has_sparse() {
                x.prepare_sparse(&data.weights, method == Weighting::None);
                prepared = true;
            }
            if method == Weighting::None
                && a.has_ridge()
                && shared.gram.is_none()
                && reuse.common.is_some()
            {
                shared.gram =
                    Some(x.gram_with_common(&data.held_out, reuse.common, reuse.budget)?);
            }
            visit(i, &|| Ok(x), &data, &mut shared)?;
        }
        if let Some(method) = previous {
            reuse.retain(method, shared);
        }
        if let (Some(budget), Some(x)) = (reuse.budget, design) {
            let bytes = x.retained_bytes();
            reuse.design = budget.design((previous, prepared, x), bytes);
        }
        Ok(())
    }
}

struct Training<'a> {
    groups: Vec<Vec<usize>>,
    labels: Vec<bool>,
    weights: Vec<f64>,
    train: Vec<&'a Sample>,
    validation: Vec<&'a Sample>,
    held_out: Vec<usize>,
    validation_indices: Vec<usize>,
}
impl<'a> Training<'a> {
    fn new(
        samples: &'a [Sample],
        mapped: &[usize],
        rows: &BTreeMap<String, Vec<usize>>,
        fold: &Fold,
        arm: usize,
        inner: bool,
    ) -> Result<Self> {
        let mut groups = vec![];
        let mut train = vec![];
        let mut labels = vec![];
        let mut weights = vec![];
        for g in &fold.training {
            let mut group = vec![];
            let start = labels.len();
            let mut counts = [0usize; 2];
            for &i in &rows[g] {
                let s = &samples[i];
                if s.eligible[arm] {
                    group.push(mapped[i]);
                    train.push(s);
                    labels.push(s.positive);
                    counts[s.positive as usize] += 1;
                }
            }
            ensure!(!group.is_empty(), "no eligible training rows in group {g}");
            groups.push(group);
            weights.extend(
                labels[start..]
                    .iter()
                    .map(|&y| 1. / counts[y as usize] as f64),
            );
        }
        ensure!(
            labels.contains(&true) && labels.contains(&false),
            "training requires both classes"
        );
        let validation_indices: Vec<_> = fold
            .validation
            .iter()
            .flat_map(|g| &rows[g])
            .filter(|&&i| !inner || samples[i].eligible[arm])
            .copied()
            .collect();
        let (validation, held_out) = validation_indices
            .iter()
            .map(|&i| (&samples[i], mapped[i]))
            .unzip();
        Ok(Self {
            groups,
            labels,
            weights,
            train,
            validation,
            held_out,
            validation_indices,
        })
    }
}

struct Fit {
    target_logits: Vec<f64>,
    contributions: Option<Values>,
    training: Vec<f64>,
    validation: Vec<f64>,
    intercept: f64,
    steps: usize,
    quality: crate::solver::FitQuality,
    gradient_bound: Option<f64>,
    method: &'static str,
    sparse: Option<Certificate>,
    seconds: f64,
    nonzero: usize,
    scores: Vec<crate::importance::Score>,
}

type Outer<'a> = (&'a Fold, &'a split::Coordinate);

struct FinalReports {
    members: Table,
    metrics: Table,
    features: Table,
}

fn target_slots<'a>(
    store: &Store,
    ids: impl Iterator<Item = &'a str>,
) -> Result<Vec<Option<usize>>> {
    let axis: BTreeMap<_, _> = store
        .samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut slots = vec![None; store.samples.len()];
    for (i, id) in ids.enumerate() {
        slots[*axis.get(id).context("target metadata changed")?] = Some(i);
    }
    Ok(slots)
}

struct OuterTargets {
    slots: Vec<Option<usize>>,
    n: usize,
    report: crate::metrics::TargetReport,
}

struct Tables<'a> {
    targets: Option<OuterTargets>,
    cv: Option<Cv>,
    local: Option<Local>,
    opts: Options,
    final_reports: Option<FinalReports>,
    enrichment: Option<crate::enrichment::Report>,
    samples: &'a [Sample],
    report: Option<crate::metrics::Report>,
    importance: Option<crate::importance::Report>,
    bundle: Option<super::design::bundle::Writer>,
    id: usize,
    models: Table,
    effects: Option<Effects>,
    site_reports: SiteReports,
    predictions: Table,
}

impl<'a> Tables<'a> {
    fn open(
        out: Reports<'_>,
        features: bool,
        residues: bool,
        samples: &'a [Sample],
        opts: Options,
    ) -> Result<Self> {
        if let Some(parent) = out.path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(out.path)?;
        let mut models = out.writer("amino_acid_models.tsv")?;
        models.write_record([
            "model_id",
            "condition",
            "regularization",
            "alpha",
            "lambda",
            "coefficient_constraint",
            "training_samples",
            "validation_samples",
            "weight_sum",
            "sites",
            "features",
            "packed_bytes",
            "nonzero",
            "intercept",
            "objective",
            "dual_gap",
            "kkt_max",
            "kkt_sum",
            "working_set_size",
            "gradient_scans",
            "expansions",
            "steps",
            "sweeps",
            "solve_seconds",
            "gram_seconds",
            "ridge_gradient_bound",
            "solver",
            "feature_weighting",
            "lambda_max",
            "lambda_ratio",
            "fold_id",
            "relative_gap",
        ])?;
        let effects = features.then(|| Effects::open(out, residues)).transpose()?;
        let mut predictions = out.writer("amino_acid_predictions.tsv")?;
        predictions.write_record([
            "model_id",
            "partition",
            "sample_id",
            "group_id",
            "trait",
            "logit",
            "probability",
        ])?;
        Ok(Self {
            samples,
            targets: None,
            report: None,
            opts,
            cv: None,
            local: Local::open(out, opts, "")?,
            importance: None,
            final_reports: None,
            enrichment: None,
            bundle: None,
            id: 0,
            models,
            effects,
            site_reports: SiteReports::default(),
            predictions,
        })
    }

    fn solve(
        &mut self,
        x: &AminoDesign<'_>,
        data: &Training<'_>,
        arm: &Condition,
        options: SolverOptions,
        shared: &mut Shared,
        outer: &[Outer<'_>],
    ) -> Result<()> {
        let get = || Ok(x);
        let grid = Grid::new(&get, data, arm, options, &mut shared.initial)?;
        let sites = x.site_count();
        let bytes = x.packed_bytes();
        grid.visit(&mut shared.gram, None, |point, solution| {
            let alpha = arm.alphas()[point.ai];
            let lambda = point.lambda;
            let maximum = point.maximum;
            let value = arm.lambdas()[point.li];
            let mut fit = self.fit_point(&arm.name, x, data, solution, point.elapsed)?;
            if let Some(t) = &mut self.final_reports {
                for (s, &w) in data.train.iter().zip(&data.weights) {
                    t.members.serialize((&arm.name, 1, &s.group, &s.id, w))?;
                }
                let scores = crate::metrics::score_labels(
                    data.labels
                        .iter()
                        .copied()
                        .zip(fit.training.iter().copied()),
                    true,
                )?;
                t.metrics.serialize((
                    &arm.name,
                    "train",
                    data.train.len(),
                    scores,
                    crate::metrics::counts(data.labels.iter().copied()),
                ))?;
                final_fit::report_importance(
                    &mut t.features,
                    &arm.name,
                    |i| x.og_name(i),
                    std::mem::take(&mut fit.scores),
                )?;
            }
            let c = fit.sparse;
            ensure!(
                fit.validation.len() == data.validation_indices.len(),
                "validation prediction count mismatch"
            );
            for (j, &(fold, coordinate)) in outer.iter().enumerate() {
                self.id += 1;
                if let Some(t) = &mut self.targets {
                    t.report.add(&arm.name, &fold.id, &fit.target_logits)?;
                }
                self.predict("training", &data.train, &fit.training)?;
                if let Some(v) = &fit.contributions {
                    if let Some(cv) = &mut self.cv {
                        cv.add(&arm.name, fold, coordinate, v)?;
                    }
                    if let Some(t) = &mut self.local {
                        let fold_id = if data.validation.is_empty() {
                            ""
                        } else {
                            &fold.id
                        };
                        t.distributions(&arm.name, fold_id, Some(self.id), v, |j| x.og_name(j))?;
                        if data.validation.is_empty() {
                            for (i, (s, &z)) in data.train.iter().zip(&fit.training).enumerate() {
                                t.sample(
                                    (&arm.name, "", &s.id, Some(self.id)),
                                    v,
                                    i,
                                    fit.intercept,
                                    z,
                                    |j| x.og_name(j),
                                )?;
                            }
                        } else {
                            for (i, (s, &z)) in
                                data.validation.iter().zip(&fit.validation).enumerate()
                            {
                                if fold.validation.binary_search(&s.group).is_ok() {
                                    t.sample(
                                        (&arm.name, &fold.id, &s.id, Some(self.id)),
                                        v,
                                        i,
                                        fit.intercept,
                                        z,
                                        |j| x.og_name(j),
                                    )?;
                                }
                            }
                        }
                    }
                }
                let validation = data
                    .validation_indices
                    .iter()
                    .copied()
                    .zip(fit.validation.iter().copied())
                    .filter(|&(idx, _)| {
                        fold.validation
                            .binary_search(&self.samples[idx].group)
                            .is_ok()
                    })
                    .collect::<Vec<_>>();
                for &(idx, z) in &validation {
                    self.predict_one("validation", &self.samples[idx], z)?;
                }
                if let Some(importance) = &mut self.importance {
                    importance.add(&arm.name, &fold.id, coordinate, &fit.scores)?;
                }
                if let Some(report) = &mut self.report {
                    report.add(
                        &arm.name,
                        &fold.id,
                        coordinate,
                        crate::metrics::TrainingLoss::new(&data.labels, &fit.training)?,
                        self.samples,
                        &validation,
                    )?;
                }
                self.models.serialize((
                    (
                        self.id,
                        &arm.name,
                        arm.penalty(alpha, lambda).name(),
                        alpha,
                        lambda,
                        arm.coefficient_constraint.name(),
                    ),
                    (
                        x.rows(),
                        validation.len(),
                        fit.quality.weight_sum,
                        sites,
                        x.cols(),
                        bytes,
                    ),
                    (
                        fit.nonzero,
                        fit.intercept,
                        fit.quality.objective,
                        fit.quality.dual_gap,
                        c.map(|v| v.kkt_max),
                        c.map(|v| v.kkt_sum),
                    ),
                    (
                        c.map(|v| v.working_set),
                        c.map(|v| v.scans),
                        c.map(|v| v.expansions),
                        fit.steps,
                        c.map(|v| v.sweeps),
                        if j == 0 { fit.seconds } else { 0. },
                        point.setup.filter(|_| j == 0),
                        fit.gradient_bound,
                        fit.method,
                        arm.feature_weighting.name(),
                        maximum,
                        maximum.map(|_| value),
                        &fold.id,
                        fit.quality.relative_gap(),
                    ),
                ))?;
            }
            Ok(())
        })
    }

    fn summarize(
        &mut self,
        name: &str,
        x: &AminoDesign<'_>,
        w: &[f64],
        slopes: Slopes<'_>,
    ) -> Result<(usize, Vec<crate::importance::Score>)> {
        if self.effects.is_some()
            || self.importance.is_some()
            || self.final_reports.is_some()
            || self.enrichment.is_some()
        {
            return Effects::summarize(
                self.effects.as_mut(),
                self.id + 1,
                x,
                w,
                slopes,
                self.enrichment.as_mut().map(|r| (r, name)),
                &mut self.site_reports,
            );
        }
        let n = match slopes {
            Slopes::Dense(b) => crate::solver::reported_nonzero(b.iter().copied()),
            Slopes::Sparse(b) => crate::solver::reported_nonzero(b.iter().map(|&(_, v)| v)),
        };
        Ok((n, vec![]))
    }

    fn explain(
        &mut self,
        name: &str,
        intercept: f64,
        x: &AminoDesign<'_>,
        data: &Training<'_>,
        slopes: Slopes<'_>,
    ) -> Result<Option<Values>> {
        let training = data.validation.is_empty();
        let mut fitted_for_cv = None;
        if self.bundle.is_some() || self.opts.og > 0 || (training && self.opts.local()) {
            // Traverse training sites once, even when both fitted explanations
            // and a self-contained model are requested.
            let opts = if training {
                self.opts
            } else {
                Options::default()
            };
            let mut fitted = Values::training(opts, &data.labels, &data.weights);
            if self.opts.og > 0 {
                fitted.collect_training(&data.labels);
            }
            x.contributions(slopes, None, &mut fitted)?;
            if let Some(w) = &mut self.bundle {
                w.add(self.id + 1, name, intercept, x, slopes, &fitted.means)?;
            }
            if training {
                return Ok(self.opts.local().then_some(fitted));
            }
            fitted_for_cv = Some(fitted);
        }
        if training || (!self.opts.local() && !self.opts.cv) {
            return Ok(None);
        }
        let mut v = Values::held(self.opts, &data.validation, x.retained_ogs());
        if let Some(fitted) = fitted_for_cv {
            v.use_training_reference(fitted);
        }
        x.contributions(slopes, Some(&data.held_out), &mut v)?;
        v.retain_ranked_points();
        Ok(Some(v))
    }

    fn fit_point(
        &mut self,
        name: &str,
        x: &AminoDesign<'_>,
        data: &Training<'_>,
        solution: Solution<'_>,
        solve_time: std::time::Duration,
    ) -> Result<Fit> {
        let score_targets = |intercept, slopes: Slopes<'_>| match &self.targets {
            Some(t) => super::design::bundle::outer_logits(&t.slots, t.n, x, intercept, slopes),
            None => Ok(vec![]),
        };
        match solution {
            Solution::Ridge(m, validation) => {
                let validation_logits = if data.held_out.is_empty() {
                    None
                } else {
                    Some(ridge_logits(&m, &|| Ok(x), validation, &data.held_out)?)
                };
                let recovery = Instant::now();
                let method = m.method;
                let beta = match m.slopes {
                    RidgeSlopes::Dual(a) => x.transpose_mul(a),
                    RidgeSlopes::Primal(b) => b,
                };
                let seconds = (solve_time + recovery.elapsed()).as_secs_f64();
                let target_logits = score_targets(m.intercept, Slopes::Dense(&beta))?;
                let (nonzero, scores) =
                    self.summarize(name, x, &data.weights, Slopes::Dense(&beta))?;
                Ok(Fit {
                    target_logits,
                    contributions: self.explain(
                        name,
                        m.intercept,
                        x,
                        data,
                        Slopes::Dense(&beta),
                    )?,
                    training: m.logits,
                    validation: validation_logits.unwrap_or_default(),
                    intercept: m.intercept,
                    steps: m.steps,
                    quality: m.quality,
                    gradient_bound: Some(m.gradient_bound),
                    method,
                    sparse: None,
                    seconds,
                    nonzero,
                    scores,
                })
            }
            Solution::Sparse(m, logits) => {
                let seconds = solve_time.as_secs_f64();
                let validation = if data.held_out.is_empty() {
                    vec![]
                } else {
                    x.logits(&data.held_out, m.intercept, &m.coefficients)?
                };
                let target_logits = score_targets(m.intercept, Slopes::Sparse(&m.coefficients))?;
                let (nonzero, scores) =
                    self.summarize(name, x, &data.weights, Slopes::Sparse(&m.coefficients))?;
                Ok(Fit {
                    target_logits,
                    contributions: self.explain(
                        name,
                        m.intercept,
                        x,
                        data,
                        Slopes::Sparse(&m.coefficients),
                    )?,
                    training: logits,
                    validation,
                    intercept: m.intercept,
                    steps: m.steps,
                    quality: m.certificate.quality(),
                    gradient_bound: None,
                    method: m.method.name(),
                    sparse: Some(m.certificate),
                    seconds,
                    nonzero,
                    scores,
                })
            }
        }
    }

    fn predict(&mut self, part: &str, samples: &[&Sample], logits: &[f64]) -> Result<()> {
        ensure!(samples.len() == logits.len(), "prediction count mismatch");
        for (s, &z) in samples.iter().zip(logits) {
            self.predict_one(part, s, z)?;
        }
        Ok(())
    }

    fn predict_one(&mut self, part: &str, s: &Sample, z: f64) -> Result<()> {
        ensure!(z.is_finite(), "nonfinite prediction");
        self.predictions.serialize((
            self.id,
            part,
            &s.id,
            &s.group,
            s.positive as u8,
            z,
            sigmoid(z),
        ))?;
        Ok(())
    }
}

fn ridge_logits(
    m: &KernelFit<'_>,
    x: DesignRef<'_>,
    valid: &faer::Mat<f64>,
    rows: &[usize],
) -> Result<Vec<f64>> {
    match &m.slopes {
        RidgeSlopes::Dual(a) => {
            let mut values = valid.mul(a);
            for z in &mut values {
                *z += m.intercept;
            }
            Ok(values)
        }
        RidgeSlopes::Primal(b) => {
            let slopes: Vec<_> = b
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, b)| b != 0.)
                .collect();
            x()?.logits(rows, m.intercept, &slopes)
        }
    }
}
