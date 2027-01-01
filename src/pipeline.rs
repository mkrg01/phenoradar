use crate::output::{Reports, Table};
use crate::{
    config::{Config, ExpressionWeighting, Penalty},
    contribution::{Cv, Local, Options, Values, expression_reference},
    data::{self, Expression, Sample, Target},
    features, final_fit, importance,
    metrics::Report,
    selection::Tables,
    solver::{self, Diagnostics, Problem},
    split::{self, Coordinate, Fold},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

pub struct Inputs {
    pub config: Config,
    pub samples: Vec<Sample>,
    pub data: Expression,
    pub folds: Vec<Fold>,
    pub cache_status: data::CacheStatus,
    coordinates: Vec<Coordinate>,
    load_seconds: f64,
}

pub(crate) struct Pool<'a> {
    pub inputs: &'a Inputs,
    pub eligible: BTreeMap<String, Vec<usize>>,
    stats: &'a BTreeMap<String, features::Group>,
    pub weighting: ExpressionWeighting,
    pub cache: features::Cache,
}

#[derive(Clone, Copy)]
enum Mode<'a> {
    Run(&'a [Target]),
    Tune,
    Fit(&'a [Target], usize, usize),
}

impl Inputs {
    pub fn read(file: &Path) -> Result<Self> {
        Ok(Self::prepare(Config::load(file)?, false)?.0)
    }

    /// Fit once per condition using only groups that participate in training.
    pub fn fit(file: &Path, out: &Path) -> Result<()> {
        Self::fit_config(Config::load(file)?, out, 0, 0)
    }

    pub(crate) fn fit_config(
        config: Config,
        out: &Path,
        top: usize,
        profiles: usize,
    ) -> Result<()> {
        let (inputs, targets) = Self::prepare(config, true)?;
        eprintln!("TPM cache: {:?}", inputs.cache_status);
        inputs.execute(out, Mode::Fit(&targets, top, profiles))?;
        crate::workflow::profiles::expression(&inputs, out, true, profiles)
    }

    pub(crate) fn prepare(config: Config, refit: bool) -> Result<(Self, Vec<Target>)> {
        let start = Instant::now();
        let mut base = split::plan(&config.split)?;
        ensure!(
            !refit || config.study.training_group_counts.is_empty(),
            "omit study when fitting a final model"
        );
        let predict = config.final_fit.predict;
        let (mut samples, mut targets) = data::metadata(&config, &base, predict)?;
        if base.is_empty() && !refit {
            base = split::outer(&config.split, &samples)?;
        }
        split::group_rows(&samples, &base)?;
        if refit {
            let groups = split::final_training(&mut samples, &mut targets, &base, predict);
            base = vec![Fold {
                id: "final".into(),
                training: groups.into_iter().collect(),
                validation: vec![],
            }];
        }
        let (folds, coordinates) = split::expand(base, &config.study)?;
        let (data, cache_status) = data::load(&config, &samples)?;
        Ok((
            Self {
                config,
                folds,
                coordinates,
                samples,
                data,
                cache_status,
                load_seconds: start.elapsed().as_secs_f64(),
            },
            targets,
        ))
    }

    fn contributions(&self) -> Options {
        Options {
            og: self.config.contribution_top_k.unwrap_or(0),
            site: 0,
            cv: self.config.cv_contribution.unwrap_or(false),
        }
    }

    fn cv_importance(&self) -> bool {
        self.config
            .cv_importance
            .unwrap_or(self.config.study.training_group_counts.is_empty())
    }

    pub fn run(&self, out: &Path) -> Result<()> {
        self.run_cv(out, &[])
    }

    pub(crate) fn run_cv(&self, out: &Path, targets: &[Target]) -> Result<()> {
        self.execute(out, Mode::Run(targets))
    }

    /// Tune once on the union of training groups, without outer evaluation.
    pub fn tune(&self, out: &Path) -> Result<()> {
        ensure!(
            self.config.study.training_group_counts.is_empty(),
            "omit study when tuning"
        );
        ensure!(
            self.config.conditions.iter().any(|arm| arm.tunes()),
            "tune needs a lambda or alpha grid"
        );
        self.execute(out, Mode::Tune)
    }

    fn execute(&self, out: &Path, mode: Mode) -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.config.threads)
            .build()?;
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        fs::create_dir(out).context("choose a new output directory")?;
        pool.install(|| self.pipeline(out, mode))
    }

    fn pipeline(&self, out: &Path, mode: Mode) -> Result<()> {
        let start = Instant::now();
        let rows = split::group_rows(&self.samples, &self.folds)?;
        let jobs = split::training_jobs(&self.folds);
        let union: Vec<_>;
        let training = if matches!(mode, Mode::Tune) {
            union = jobs
                .iter()
                .flat_map(|(ids, _)| ids.iter())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .cloned()
                .collect();
            vec![union.as_slice()]
        } else {
            jobs.iter().map(|job| job.0).collect()
        };
        let out = Reports {
            path: out,
            compression: self.config.output_compression,
        };
        if !matches!(mode, Mode::Tune) {
            data::write_manifest(
                out,
                &self.config.dataset.metadata,
                self.config.conditions.iter().map(|c| c.name.as_str()),
                &self.samples,
                &self.folds,
                match mode {
                    Mode::Fit(targets, ..) => Some(targets),
                    _ => None,
                },
            )?;
        }
        let mut selection = Tables::new(out)?;
        let mut times = out.writer("timing.tsv")?;
        times.write_record(["condition", "fit_id", "stage", "seconds"])?;
        times.serialize(("all", "all", "load", self.load_seconds))?;
        let mut target_data = None;
        let mut output = if let Mode::Run(targets) = mode {
            write_plan(out, &self.folds, &self.coordinates)?;
            let mut output = Output::new(out, self)?;
            if !targets.is_empty() {
                target_data = Some(data::cv_targets(&self.config, targets, &self.data.names)?);
                output.targets = Some(crate::metrics::TargetReport::new(out, targets)?);
            }
            Some(output)
        } else {
            None
        };
        let mut final_tables = if let Mode::Fit(targets, ..) = mode {
            Some(final_fit::Tables::new(
                out,
                self.contributions().og,
                self,
                targets,
            )?)
        } else {
            None
        };

        // The weighting changes the normalized rows and every penalty path.
        let mut masks = BTreeMap::new();
        let mut batches = Vec::<Vec<usize>>::new();
        for c in 0..self.config.conditions.len() {
            let mask: Vec<_> = self.samples.iter().map(|s| s.eligible[c]).collect();
            let idx = *masks
                .entry((mask, self.config.conditions[c].feature_weighting))
                .or_insert_with(|| {
                    batches.push(vec![]);
                    batches.len() - 1
                });
            batches[idx].push(c);
        }
        // Keep only the last eligibility pool, preserving report order and
        // bounding memory even when there are many different sample subsets.
        let mut previous = None;
        for arms in batches {
            let c = arms[0];
            let name = &self.config.conditions[c].name;
            let begin = Instant::now();
            let stats = match previous.take() {
                Some((last, stats))
                    if self
                        .samples
                        .iter()
                        .all(|s| s.eligible[last] == s.eligible[c]) =>
                {
                    stats
                }
                _ => features::summarize(&self.data, &self.samples, &rows, &self.folds, c)
                    .with_context(|| format!("condition {name}"))?,
            };
            let (_, stats) = previous.insert((c, stats));
            let eligible = rows
                .iter()
                .map(|(id, indices)| {
                    (
                        id.clone(),
                        indices
                            .iter()
                            .copied()
                            .filter(|&i| self.samples[i].eligible[c])
                            .collect(),
                    )
                })
                .collect();
            let pool = Pool {
                inputs: self,
                eligible,
                stats,
                weighting: self.config.conditions[c].feature_weighting,
                cache: features::Cache::new(self.config.log_cache_mib),
            };
            times.serialize((name, "all", "summarize", begin.elapsed().as_secs_f64()))?;
            let begin = Instant::now();
            let selected = selection
                .select(&pool, &arms, &training, matches!(mode, Mode::Fit(..)))
                .with_context(|| format!("select for {name}"))?;
            times.serialize((name, "all", "selection", begin.elapsed().as_secs_f64()))?;
            if let Some(tables) = &mut final_tables {
                let begin = Instant::now();
                tables
                    .fit(&pool, training[0], &arms, &selected)
                    .with_context(|| format!("final fit for {name}"))?;
                times.serialize((name, 1, "final_fit", begin.elapsed().as_secs_f64()))?;
                let begin = Instant::now();
                if tables.refits(&pool, training[0], &arms, &selected)? {
                    times.serialize((
                        name,
                        1,
                        "block_robustness",
                        begin.elapsed().as_secs_f64(),
                    ))?;
                }
            }
            let Some(output) = &mut output else { continue };
            let refits: Vec<_> = training
                .iter()
                .map(|&ids| features::FitSet { ids, recipe: None })
                .collect();
            let progress =
                crate::workflow::progress::Progress::new(out.path, "outer refits", refits.len());
            let results = pool.map_fits(&refits, |i, train, prep| {
                let folds = &jobs[i].1;
                let mut penalties = vec![];
                for choices in &selected {
                    if !penalties.contains(&choices[i]) {
                        penalties.push(choices[i]);
                    }
                }
                pool.fit_job(train, prep, folds, &rows, &penalties, target_data.as_ref())
                    .inspect(|_| progress.advance())
                    .with_context(|| format!("condition {name}, fold {}", self.folds[folds[0]].id))
            })?;
            for (i, result) in results.iter().enumerate() {
                for (stage, elapsed) in result.times {
                    times.serialize((name, i + 1, stage, elapsed))?;
                }
            }
            for (&arm, choices) in arms.iter().zip(&selected) {
                for (index, res) in results.iter().enumerate() {
                    let fit_id = index + 1;
                    let model = res
                        .models
                        .iter()
                        .find(|m| m.resolved.requested == choices[index])
                        .unwrap();
                    output.write(self, arm, fit_id, res, model)?;
                }
            }
        }
        if let Some(mut output) = output {
            for arm in &self.config.conditions {
                output.report.finish_condition(&arm.name, &self.samples)?;
            }
            output.flush()?;
        }
        if let (Some(tables), Mode::Fit(targets, top, profiles)) = (final_tables, mode) {
            let begin = Instant::now();
            tables.finish(out, self, targets, top, profiles)?;
            times.serialize((
                "all",
                "all",
                "predict_and_save",
                begin.elapsed().as_secs_f64(),
            ))?;
        }
        times.serialize(("all", "all", "analysis", start.elapsed().as_secs_f64()))?;
        times.flush()?;
        Ok(())
    }
}

impl Pool<'_> {
    pub fn refit_column_bound(&self, ids: &[String]) -> usize {
        features::refit_column_bound(
            self.stats,
            ids,
            self.inputs.data.columns.len(),
            self.inputs.config.preprocess.min_nonzero_fraction,
        )
    }

    pub fn fit(&self, ids: &[String]) -> Result<features::Training> {
        features::fit_weighted(
            &self.inputs.data,
            self.stats,
            ids,
            &self.inputs.config.preprocess,
            self.weighting,
            &self.cache,
        )
    }

    pub fn map_fits<T: Send>(
        &self,
        sets: &[features::FitSet<'_>],
        visit: impl Fn(usize, features::Training, f64) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        features::map_fits(
            &self.inputs.data,
            self.stats,
            &self.inputs.config.preprocess,
            self.weighting,
            &self.cache,
            sets,
            visit,
        )
    }

    fn fit_job(
        &self,
        train: features::Training,
        prep: f64,
        folds: &[usize],
        rows: &BTreeMap<String, Vec<usize>>,
        penalties: &[Penalty],
        targets: Option<&Expression>,
    ) -> Result<FitResult> {
        let begin = Instant::now();
        let mut problem = Problem::new(&train, self.inputs.config.solvers());
        let mut solve = begin.elapsed().as_secs_f64();
        // Transform and predict each held-out species once, even for
        // repeated study folds or overlapping validation group lists.
        let predict = Instant::now();
        let held = ValidationRows::new(
            folds
                .iter()
                .flat_map(|&fi| &self.inputs.folds[fi].validation),
            rows,
        );
        let x = self
            .cache
            .apply(&train.transform, &self.inputs.data, &held.indices);
        let mut models = vec![];
        let sd = self
            .inputs
            .cv_importance()
            .then(|| final_fit::training_sd(&train));
        let mut predict_seconds = predict.elapsed().as_secs_f64();
        for &penalty in penalties {
            let begin = Instant::now();
            let (resolved, model) = problem
                .solve(penalty)
                .with_context(|| format!("{penalty:?}"))?;
            solve += begin.elapsed().as_secs_f64();
            let begin = Instant::now();
            let logits = model.logits(&x);
            ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite logit");
            let predictions = folds
                .iter()
                .map(|&fi| {
                    let pairs = held.pairs(&self.inputs.folds[fi].validation, &logits);
                    (fi, pairs)
                })
                .collect();
            let opts = self.inputs.contributions();
            let contributions = (opts.local() || opts.cv).then(|| {
                let samples = held
                    .indices
                    .iter()
                    .map(|&i| &self.inputs.samples[i])
                    .collect::<Vec<_>>();
                let mut values = Values::held(opts, &samples, train.retained.iter().copied());
                let reference = if opts.og > 0 {
                    expression_reference(&train, &model.beta)
                } else {
                    vec![]
                };
                if opts.og > 0 {
                    values.expression_distributions(
                        &train,
                        &model.beta,
                        &reference,
                        &self.inputs.data,
                    );
                }
                values.expression(
                    &x,
                    &model.beta,
                    train.transform.features.iter().map(|f| f.index),
                    &reference,
                    |j, i| {
                        self.inputs.data.columns[train.transform.features[j].index]
                            .recorded_tpm(held.indices[i])
                    },
                );
                values.retain_ranked_points();
                values
            });
            let mut target_logits = vec![];
            if let Some(targets) = targets {
                // Bound the dense scoring workspace independently of the target count.
                let batch = (2_000_000 / model.beta.len().max(1)).clamp(1, 1024);
                for first in (0..targets.recorded.len()).step_by(batch) {
                    let rows: Vec<_> =
                        (first..(first + batch).min(targets.recorded.len())).collect();
                    target_logits.extend(model.logits(&train.transform.apply(targets, &rows)));
                }
            }
            models.push(Prediction {
                target_logits,
                training: crate::metrics::TrainingLoss::new(
                    &train.labels,
                    &model.logits(&train.x),
                )?,
                contributions,
                intercept: model.intercept,
                importance: sd
                    .as_ref()
                    .map(|v| importance::expression(&train, v, &model)),
                resolved,
                diagnostics: model.diagnostics(),
                predictions,
                method: model.method,
                steps: model.steps,
                gradient: model.gradient,
            });
            predict_seconds += begin.elapsed().as_secs_f64();
        }
        Ok(FitResult {
            positions: if self.inputs.contributions().local() {
                held.indices
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (v, i))
                    .collect()
            } else {
                BTreeMap::new()
            },
            models,
            train: train.rows,
            q: train.transform.q,
            filtered: train.transform.filtered,
            active: train.transform.features.len(),
            times: [
                ("preprocess", prep),
                ("solve", solve),
                ("predict", predict_seconds),
            ],
        })
    }
}

struct FitResult {
    positions: BTreeMap<usize, usize>,
    train: Vec<usize>,
    models: Vec<Prediction>,
    q: f64,
    filtered: usize,
    active: usize,
    times: [(&'static str, f64); 3],
}

struct Prediction {
    target_logits: Vec<f64>,
    training: crate::metrics::TrainingLoss,
    contributions: Option<Values>,
    intercept: f64,
    importance: Option<Vec<importance::Score>>,
    resolved: solver::Resolved,
    diagnostics: Diagnostics,
    predictions: Vec<(usize, Vec<(usize, f64)>)>,
    method: &'static str,
    steps: usize,
    gradient: f64,
}

struct Output {
    targets: Option<crate::metrics::TargetReport>,
    cv: Option<Cv>,
    local: Option<Local>,
    fits: Table,
    members: Table,
    report: Report,
    importance: Option<importance::Report>,
}

impl Output {
    fn new(out: Reports<'_>, inputs: &Inputs) -> Result<Self> {
        let mut fits = out.writer("fits.tsv")?;
        fits.write_record(
            [
                "condition",
                "fold_id",
                "fit_id",
                "n_train",
                "n_validation",
                "lambda",
                "pseudocount",
                "filtered_ogs",
                "positive_weight_ogs",
                "solver",
                "steps",
                "max_gradient",
            ]
            .into_iter()
            .chain(solver::DIAGNOSTIC_FIELDS),
        )?;
        let mut members = out.writer("training_samples.tsv")?;
        members.write_record(["condition", "fit_id", "group_id", "sample_id"])?;
        Ok(Self {
            fits,
            members,
            targets: None,
            report: Report::new(out, !inputs.config.study.training_group_counts.is_empty())?,
            cv: inputs
                .contributions()
                .cv
                .then(|| Cv::open(out, inputs.data.names.clone()))
                .transpose()?,
            local: Local::open(out, inputs.contributions(), "")?,
            importance: inputs
                .cv_importance()
                .then(|| importance::Report::new(out, inputs.data.names.clone()))
                .transpose()?,
        })
    }
    fn write(
        &mut self,
        inputs: &Inputs,
        arm: usize,
        fit: usize,
        result: &FitResult,
        model: &Prediction,
    ) -> Result<()> {
        let condition = &inputs.config.conditions[arm];
        let name = &condition.name;
        for &i in &result.train {
            let s = &inputs.samples[i];
            self.members.serialize((name, fit, &s.group, &s.id))?;
        }
        for (fi, validation) in &model.predictions {
            let fold = &inputs.folds[*fi].id;
            if let Some(report) = &mut self.targets {
                report.add(name, fold, &model.target_logits)?;
            }
            self.fits.serialize((
                name,
                fold,
                fit,
                result.train.len(),
                validation.len(),
                model.resolved.lambda,
                result.q,
                result.filtered,
                result.active,
                model.method,
                model.steps,
                model.gradient,
                model
                    .diagnostics
                    .fields(model.resolved, condition.feature_weighting),
            ))?;
            if let (Some(report), Some(scores)) = (&mut self.importance, &model.importance) {
                report.add(name, fold, &inputs.coordinates[*fi], scores)?;
            }
            if let Some(v) = &model.contributions {
                if let Some(t) = &mut self.cv {
                    t.add(name, &inputs.folds[*fi], &inputs.coordinates[*fi], v)?;
                }
                if let Some(t) = &mut self.local {
                    t.distributions(name, fold, None, v, |j| &inputs.data.names[j])?;
                    for &(i, z) in validation {
                        t.sample(
                            (name, fold, &inputs.samples[i].id, None),
                            v,
                            result.positions[&i],
                            model.intercept,
                            z,
                            |j| &inputs.data.names[j],
                        )?;
                    }
                }
            }
            self.report.add(
                name,
                fold,
                &inputs.coordinates[*fi],
                model.training,
                &inputs.samples,
                validation,
            )?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        self.fits.flush()?;
        self.members.flush()?;
        self.report.flush()?;
        if let Some(report) = &mut self.targets {
            report.flush()?;
        }
        if let Some(t) = self.cv.take() {
            t.finish()?;
        }
        if let Some(t) = &mut self.local {
            t.flush()?;
        }
        if let Some(report) = self.importance.take() {
            report.finish()?;
        }
        Ok(())
    }
}

/// Union of holdouts for a shared model. Predictions are gathered back
/// into the original groups and order before any metric is computed.
pub(crate) struct ValidationRows<'a> {
    pub indices: Vec<usize>,
    ranges: BTreeMap<&'a str, std::ops::Range<usize>>,
}

impl<'a> ValidationRows<'a> {
    pub fn new(
        groups: impl Iterator<Item = &'a String>,
        rows: &BTreeMap<String, Vec<usize>>,
    ) -> Self {
        let mut ranges = BTreeMap::new();
        let mut indices = vec![];
        for id in groups {
            ranges.entry(id.as_str()).or_insert_with(|| {
                let start = indices.len();
                indices.extend_from_slice(&rows[id]);
                start..indices.len()
            });
        }
        Self { indices, ranges }
    }

    pub fn pairs(&self, groups: &[String], logits: &[f64]) -> Vec<(usize, f64)> {
        groups
            .iter()
            .flat_map(|id| self.ranges[id.as_str()].clone())
            .map(|i| (self.indices[i], logits[i]))
            .collect()
    }
}

pub(crate) fn write_plan(
    out: Reports<'_>,
    folds: &[Fold],
    coordinates: &[Coordinate],
) -> Result<()> {
    let mut plan = out.writer("plan.tsv")?;
    plan.write_record(["fold_id", "training_group_ids", "validation_group_ids"])?;
    let mut coords = out.writer("study_folds.tsv")?;
    coords.write_record(["fold_id", "outer_fold_id", "training_group_count", "repeat"])?;
    for (f, c) in folds.iter().zip(coordinates) {
        plan.serialize((&f.id, f.training.join(" "), f.validation.join(" ")))?;
        coords.serialize((&f.id, &c.outer_id, f.training.len(), c.repeat))?;
    }
    plan.flush()?;
    coords.flush()?;
    Ok(())
}
