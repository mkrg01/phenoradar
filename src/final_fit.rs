//! Full-data refit and inference share the same portable scoring path.
use crate::output::{Reports, Table};
use crate::workflow::phylogeny::features::Features;
use crate::{
    bundle::{self, Saved},
    config::{Cache, Penalty, PredictConfig, Tpm},
    contribution::{Local, Options, Values, expression_reference},
    data::{self, Expression, Target},
    features::Training,
    metrics,
    pipeline::Pool,
    robustness::{Audit, omissions},
    solver::{self, Model, Problem},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::{collections::HashSet, fs, path::Path};

#[derive(Default)]
struct BlockRefit {
    logits: Vec<(String, Vec<f64>)>,
    warnings: Vec<String>,
}

// Refit scratch is separate from the input and model-selection caches.
// Estimate one dense design and three sample-space matrices per extra fit.
// Beyond four simultaneous refits the extra memory gave little benefit.
fn refit_width(threads: usize, rows: usize, columns: usize) -> usize {
    let size = rows
        .saturating_mul(columns.saturating_add(rows.saturating_mul(3)))
        .saturating_mul(size_of::<f64>());
    threads.clamp(1, 4).min(1 + (512 << 20) / size.max(1))
}

#[test]
fn refits_limit_live_designs() {
    assert_eq!(refit_width(1, 1000, 11000), 1);
    assert_eq!(refit_width(16, 1000, 11000), 4);
    assert_eq!(refit_width(16, 10000, 11000), 1);
    assert_eq!(refit_width(16, usize::MAX, usize::MAX), 1);
}

pub(crate) struct Tables {
    models: Vec<Saved>,
    audit: Option<Audit>,
    refit_data: Option<Expression>,
    local: Option<Local>,
    top: usize,
    fits: Table,
    features: Table,
    enrichment: Option<crate::enrichment::Report>,
    members: Table,
    metrics: Table,
}

pub(crate) fn metrics_writer(out: Reports<'_>) -> Result<Table> {
    let mut w = out.writer("metrics_final.tsv")?;
    w.write_record(
        ["condition", "pool", "n_samples"]
            .iter()
            .chain(&metrics::NAMES)
            .chain(&["n_pos", "n_neg"]),
    )?;
    Ok(w)
}

impl Tables {
    pub fn new(
        out: Reports<'_>,
        top: usize,
        inputs: &crate::pipeline::Inputs,
        targets: &[Target],
    ) -> Result<Self> {
        let c = &inputs.config;
        let groups = inputs.folds[0].training.len();
        let audit = Audit::open(out, c.final_fit.block_robustness, targets, groups)?;
        let refit_data = if let Some(a) = &audit
            && groups > 1
        {
            // A deletion may retain an OG absent from the final design.
            let wanted = inputs.data.names.iter().map(String::as_bytes).collect();
            let mut ids = a.ids().map(str::to_owned).collect();
            let (data, status) = data::load_targets(
                &c.dataset.orthogroup_tpm,
                &c.cache,
                c.threads,
                &mut ids,
                &wanted,
            )?;
            eprintln!("Block refit TPM cache: {status:?}");
            Some(data)
        } else {
            None
        };
        let mut fits = out.writer("fits_final.tsv")?;
        fits.write_record(
            [
                "condition",
                "fit_id",
                "n_train",
                "n_groups",
                "lambda",
                "pseudocount",
                "clip_to_training_range",
                "filtered_ogs",
                "positive_weight_ogs",
                "intercept",
                "solver",
                "steps",
                "max_gradient",
            ]
            .into_iter()
            .chain(solver::DIAGNOSTIC_FIELDS),
        )?;
        let features = importance_writer(out)?;
        let members = members_writer(out)?;
        Ok(Self {
            models: vec![],
            audit,
            refit_data,
            local: Local::open(out, Options::expression(top), "")?,
            top,
            fits,
            features,
            enrichment: crate::enrichment::Report::open(
                out,
                c.final_fit.enrichment.as_ref(),
                false,
                inputs.data.names.iter().map(String::as_str),
            )?,
            members,
            metrics: metrics_writer(out)?,
        })
    }

    pub fn fit(
        &mut self,
        pool: &Pool,
        ids: &[String],
        arms: &[usize],
        choices: &[Vec<Penalty>],
    ) -> Result<()> {
        let train = pool.fit(ids)?;
        let mut problem = Problem::new(&train, pool.inputs.config.solvers());
        let sd = training_sd(&train);
        let mut solved = Vec::<(solver::Resolved, Model)>::new();
        for (&arm, values) in arms.iter().zip(choices) {
            let penalty = values[0];
            let input = pool.inputs;
            let name = &input.config.conditions[arm].name;
            let t = &train.transform;
            if !solved.iter().any(|(v, _)| v.requested == penalty) {
                solved.push(problem.solve(penalty)?);
            }
            let (resolved, model) = solved.iter().find(|(v, _)| v.requested == penalty).unwrap();
            let lambda = resolved.lambda;
            self.fits.serialize((
                name,
                1,
                train.rows.len(),
                ids.len(),
                lambda,
                t.q,
                t.clip,
                t.filtered,
                t.features.len(),
                model.intercept,
                model.method,
                model.steps,
                model.gradient,
                model.diagnostics().fields(*resolved, pool.weighting),
            ))?;
            for (&i, &weight) in train.rows.iter().zip(&train.weights) {
                let s = &input.samples[i];
                self.members.serialize((name, 1, &s.group, &s.id, weight))?;
            }
            let logits = model.logits(&train.x);
            let reference = expression_reference(&train, &model.beta);
            if let Some(t) = &mut self.local {
                let mut v = Values::new(Options::expression(self.top), train.rows.len());
                v.expression_distributions(&train, &model.beta, &reference, &input.data);
                t.distributions(name, "", None, &v, |j| &input.data.names[j])?;
                v.expression(
                    &train.x,
                    &model.beta,
                    train.transform.features.iter().map(|f| f.index),
                    &reference,
                    |j, i| {
                        input.data.columns[train.transform.features[j].index]
                            .recorded_tpm(train.rows[i])
                    },
                );
                for (i, (&idx, &z)) in train.rows.iter().zip(&logits).enumerate() {
                    t.sample(
                        (name, "", &input.samples[idx].id, None),
                        &v,
                        i,
                        model.intercept,
                        z,
                        |j| &input.data.names[j],
                    )?;
                }
            }
            let scores = metrics::score_labels(train.labels.iter().copied().zip(logits), true)?;
            self.metrics.serialize((
                name,
                "train",
                train.rows.len(),
                scores,
                metrics::counts(train.labels.iter().copied()),
            ))?;
            self.importance(name, &input.data.names, &train, &sd, model)?;
            self.models.push(Saved::from_fit(
                name,
                lambda,
                &input.data,
                &train,
                model,
                Some(reference),
            ));
        }
        Ok(())
    }

    pub fn refits(
        &mut self,
        pool: &Pool,
        groups: &[String],
        arms: &[usize],
        choices: &[Vec<Penalty>],
    ) -> Result<bool> {
        let (Some(audit), Some(data)) = (&mut self.audit, &self.refit_data) else {
            return Ok(false);
        };
        let input = pool.inputs;
        let available: HashSet<_> = data.names.iter().map(String::as_str).collect();
        let rows = groups.iter().map(|g| pool.eligible[g].len()).sum();
        let threads = rayon::current_num_threads().min(groups.len());
        let width = if threads <= 1 {
            1
        } else {
            refit_width(threads, rows, pool.refit_column_bound(groups))
        };
        eprintln!("Expression block refits: up to {width} simultaneous omissions");
        let one = |fold: &crate::split::Fold| -> Result<BlockRefit> {
            let mut result = BlockRefit::default();
            let train = match pool.fit(&fold.training) {
                Ok(t) => t,
                Err(e) => {
                    result.warnings.push(format!(
                        "Warning: omit {} from {}: {e:#}",
                        fold.id, input.config.conditions[arms[0]].name
                    ));
                    return Ok(result);
                }
            };
            let mut problem = Problem::new(&train, input.config.solvers());
            let mut models = vec![];
            for (&i, chosen) in arms.iter().zip(choices) {
                let name = &input.config.conditions[i].name;
                match problem.solve(chosen[0]) {
                    Ok((p, m)) => models.push(Saved::from_fit(
                        name,
                        p.lambda,
                        &input.data,
                        &train,
                        &m,
                        None,
                    )),
                    Err(e) => result
                        .warnings
                        .push(format!("Warning: {name}, omit {}: {e:#}", fold.id)),
                }
            }
            models.retain(|m| {
                if m.genes().next().is_none() || m.genes().any(|g| available.contains(g)) {
                    return true;
                }
                result.warnings.push(format!(
                    "Warning: {}, omit {}: no model OGs in the targets",
                    m.name, fold.id
                ));
                false
            });
            bundle::predict(&models, data, 0, |m, v| {
                result.logits.push((m.name.clone(), v.logits));
                Ok(())
            })?;
            Ok(result)
        };
        // Preserve serial output, including tie-breaking by first omission.
        let mut folds = omissions(groups).peekable();
        while folds.peek().is_some() {
            let batch: Vec<_> = folds.by_ref().take(width).collect();
            let results: Vec<_> = batch.par_iter().map(one).collect();
            for (fold, result) in batch.iter().zip(results) {
                let result = result?;
                for message in result.warnings {
                    crate::workflow::warn(message);
                }
                for (name, logits) in result.logits {
                    audit.add(&name, &fold.id, &logits)?;
                }
            }
        }
        Ok(true)
    }

    fn importance(
        &mut self,
        name: &str,
        genes: &[String],
        training: &Training,
        sd: &[f64],
        model: &Model,
    ) -> Result<()> {
        let rows = crate::importance::expression(training, sd, model);
        if let Some(t) = &mut self.enrichment {
            t.expression(
                name,
                None,
                rows.iter().map(|r| {
                    let (beta, _, _) = r.expression.expect("expression score");
                    (genes[r.index].as_str(), r.raw, beta)
                }),
            )?;
        }
        report_importance(&mut self.features, name, |i| &genes[i], rows)
    }

    pub fn finish(
        mut self,
        out: Reports<'_>,
        inputs: &crate::pipeline::Inputs,
        targets: &[Target],
        top: usize,
        profiles: usize,
    ) -> Result<()> {
        let config = &inputs.config;
        self.features.flush()?;
        let mut tree = Features::fitted(out, top, None)?;
        if let Some(t) = &mut tree {
            t.expression(&inputs.data, inputs.samples.iter().map(|s| s.id.as_str()))?;
        }
        self.fits.flush()?;
        self.members.flush()?;
        if let Some(t) = &mut self.local {
            t.flush()?;
        }
        if !targets.is_empty() {
            let mut ids: Vec<_> = targets.iter().map(|s| s.id.clone()).collect();
            let mut w = out.writer("targets.tsv")?;
            w.write_record(["sample_id", "pool", "true_label"])?;
            for s in targets {
                w.serialize((&s.id, s.pool, s.label.map(u8::from)))?;
            }
            w.flush()?;
            // In the absence of explicit holdouts the target axes coincide.
            let data = match self.refit_data {
                Some(data) if data.recorded.len() == ids.len() => data,
                _ => load(
                    &self.models,
                    &config.dataset.orthogroup_tpm,
                    &config.cache,
                    &mut ids,
                )?,
            };
            if let Some(t) = &mut tree {
                t.expression(&data, ids.iter().map(String::as_str))?;
            }
            crate::workflow::profiles::target_expression(out, &data, targets, profiles)?;
            score(
                out,
                &self.models,
                &data,
                self.top,
                &ids,
                Some(Evaluation {
                    targets,
                    metrics: Some(&mut self.metrics),
                    audit: self.audit,
                }),
            )?;
        }
        self.metrics.flush()?;
        bundle::save(&out.path.join("model.prm"), &self.models)
    }
}

pub(crate) fn training_sd(train: &Training) -> Vec<f64> {
    let sum: f64 = train.weights.iter().sum();
    (0..train.x.ncols())
        .map(|j| crate::matrix::weighted_sd(train.x.col_as_slice(j), &train.weights, sum))
        .collect()
}

pub fn predict(config: &Path, model: &Path, out: &Path) -> Result<()> {
    predict_config(PredictConfig::load(config)?, model, out, 0)
}

pub(crate) fn predict_config(
    config: PredictConfig,
    model: &Path,
    out: &Path,
    top: usize,
) -> Result<()> {
    let models = bundle::load(model)?;
    let mut ids = config
        .metadata
        .as_ref()
        .map(data::prediction_ids)
        .transpose()?
        .unwrap_or_default();
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads)
        .build()?
        .install(|| {
            let data = load(&models, &config.orthogroup_tpm, &config.cache, &mut ids)?;
            let reports = Reports {
                path: out,
                compression: config.output_compression,
            };
            if let Some(mut t) = Features::for_prediction(reports, model, top, false)? {
                t.expression(&data, ids.iter().map(String::as_str))?;
            }
            score(
                reports,
                &models,
                &data,
                config.contribution_top_k.unwrap_or(0),
                &ids,
                None,
            )
        })
}

pub(crate) struct Evaluation<'a> {
    pub targets: &'a [Target],
    pub metrics: Option<&'a mut Table>,
    pub audit: Option<Audit>,
}
impl Evaluation<'_> {
    pub fn record(&mut self, name: &str, logits: &[f64]) -> Result<()> {
        if let Some(w) = &mut self.metrics {
            target_metrics(w, name, self.targets, logits)?;
        }
        if let Some(a) = &mut self.audit {
            a.report(name, logits)?;
        }
        Ok(())
    }
}

fn load(models: &[Saved], spec: &Tpm, cache: &Cache, ids: &mut Vec<String>) -> Result<Expression> {
    let wanted: HashSet<_> = models
        .iter()
        .flat_map(|m| m.genes().map(str::as_bytes))
        .collect();
    let (data, status) =
        data::load_targets(spec, cache, rayon::current_num_threads(), ids, &wanted)?;
    eprintln!("Target TPM cache: {status:?}");
    Ok(data)
}

fn score(
    out: Reports<'_>,
    models: &[Saved],
    data: &Expression,
    top: usize,
    ids: &[String],
    mut labeled: Option<Evaluation<'_>>,
) -> Result<()> {
    let mut w = out.writer("prediction.tsv")?;
    w.write_record([
        "condition",
        "sample_id",
        "prob",
        "pred_label_fixed_threshold",
        "logit",
        "observed_ogs",
        "model_ogs",
    ])?;
    let mut coverage = out.writer("coverage.tsv")?;
    coverage.write_record([
        "condition",
        "model_ogs",
        "matched_ogs",
        "n_samples",
        "samples_without_model_ogs",
    ])?;
    let mut details = Local::open_for_model(
        out,
        Options::expression(top),
        "prediction_",
        models.iter().all(|m| m.reference.is_some()),
    )?;
    bundle::predict(models, data, top, |m, p| {
        let empty = p.observed.iter().filter(|&&n| n == 0).count();
        if empty > 0 && p.width > 0 {
            crate::workflow::warning!(
                "Warning: {} has {empty} targets without recorded model OGs",
                m.name
            );
        }
        coverage.serialize((&m.name, p.width, p.matched, ids.len(), empty))?;
        for (i, id) in ids.iter().enumerate() {
            let z = p.logits[i];
            if let (Some(t), Some(v)) = (&mut details, &p.contributions) {
                t.sample((&m.name, "", id, None), v, i, m.intercept, z, |j| m.gene(j))?;
            }
            let prob = solver::sigmoid(z);
            w.serialize((
                &m.name,
                id,
                prob,
                u8::from(prob >= 0.5),
                z,
                p.observed[i],
                p.width,
            ))?;
        }
        if let Some(evaluation) = &mut labeled {
            evaluation.record(&m.name, &p.logits)?;
        }
        Ok(())
    })?;
    w.flush()?;
    coverage.flush()?;
    if let Some(t) = &mut details {
        t.flush()?;
    }
    Ok(())
}

pub(crate) fn importance_writer(out: Reports<'_>) -> Result<Table> {
    let mut features = out.writer("feature_importance.tsv")?;
    features.write_record([
        "condition",
        "rank",
        "feature",
        "coefficient",
        "training_sd",
        "importance",
        "cumulative_importance",
        "og_weight",
        "method",
        "midrank",
    ])?;
    Ok(features)
}
pub(crate) fn members_writer(out: Reports<'_>) -> Result<Table> {
    let mut members = out.writer("training_samples.tsv")?;
    members.write_record(["condition", "fit_id", "group_id", "sample_id", "weight"])?;
    Ok(members)
}

pub(crate) fn report_importance<'a>(
    table: &mut Table,
    name: &str,
    gene: impl Fn(usize) -> &'a str,
    mut rows: Vec<crate::importance::Score>,
) -> Result<()> {
    let total = rows.iter().map(|s| s.raw).sum::<f64>();
    ensure!(total.is_finite(), "nonfinite feature importance");
    if total == 0. {
        crate::workflow::warning!("Warning: {name} has zero total feature importance");
    }
    rows.sort_unstable_by(|a, b| {
        b.raw
            .total_cmp(&a.raw)
            .then(gene(a.index).cmp(gene(b.index)))
    });
    let mut cumulative = 0.;
    for (i, (score, midrank)) in crate::importance::midranks(&rows, |s| s.raw).enumerate() {
        let id = gene(score.index);
        let (beta, spread, weight, method) = match score.expression {
            Some((b, s, w)) => (Some(b), Some(s), Some(w), "coef_abs_training_sd_l1_norm"),
            None => (None, None, None, "og_contribution_sd_l1_norm"),
        };
        let raw = score.raw;
        let importance = if total > 0. { raw / total } else { 0. };
        cumulative += importance;
        table.serialize((
            name,
            i + 1,
            id,
            beta,
            spread,
            importance,
            cumulative.min(1.),
            weight,
            method,
            midrank,
        ))?;
    }
    Ok(())
}

pub(crate) fn target_metrics(
    metrics: &mut Table,
    name: &str,
    targets: &[Target],
    logits: &[f64],
) -> Result<()> {
    for pool in ["holdout", "external_test"] {
        let pairs: Vec<_> = targets
            .iter()
            .zip(logits)
            .filter(|(s, _)| s.pool == pool)
            .filter_map(|(s, &z)| s.label.map(|y| (y, z)))
            .collect();
        if !pairs.is_empty() {
            metrics.serialize((
                name,
                pool,
                pairs.len(),
                metrics::score_labels(pairs.iter().copied(), true)?,
                metrics::counts(pairs.iter().map(|p| p.0)),
            ))?;
        }
    }
    Ok(())
}
