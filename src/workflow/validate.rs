//! Run the same input readers and split planners without fitting or writing a run.
use super::{AnalysisKind, Plan, Stage};
use crate::{
    config::{
        Condition, ExpressionWeighting, Metadata, Metric, Rule, Selection, Split, Strategy, Study,
    },
    data::{self, Sample},
    selection,
    split::{self, Counts, Fold},
};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use std::{io::Write, path::Path};

impl Plan {
    pub fn validate(&self, model: Option<&Path>, mut out: impl Write) -> Result<()> {
        self.check_model(model)?;
        let mut files = self.inputs()?;
        self.ancestry(model, &mut files)?;
        for file in &files {
            ensure!(
                file.path.is_file(),
                "missing {} input {}",
                file.role,
                file.path.display()
            );
        }
        let names = self.reports.presentation.source(model)?;
        super::figures::Names::load(names.as_deref())?;
        super::summary::Groups::load(self)?;
        writeln!(
            out,
            "Mode  {}    Stage  {}",
            self.source.mode.to_possible_value().unwrap().get_name(),
            self.stage.to_possible_value().unwrap().get_name()
        )?;
        match &self.analysis {
            AnalysisKind::Expression(c) => {
                let mut ids = Training {
                    metadata: &c.dataset.metadata,
                    split: &c.split,
                    study: &c.study,
                    arms: &c.conditions,
                    selection: &c.model_selection,
                    predict: c.final_fit.predict,
                }
                .check(
                    self.stage,
                    |w| *w == ExpressionWeighting::Cross,
                    &mut out,
                )?;
                let x = data::read_selected(&c.dataset.orthogroup_tpm, c.threads, &mut ids, None)?;
                writeln!(
                    out,
                    "Expression  {} samples, {} OGs",
                    ids.len(),
                    x.names.len()
                )?;
            }
            AnalysisKind::Targets(c) => {
                let models = crate::bundle::load(model.context("predict requires --model")?)?;
                let mut ids = c
                    .metadata
                    .as_ref()
                    .map(data::prediction_ids)
                    .transpose()?
                    .unwrap_or_default();
                let wanted = models
                    .iter()
                    .flat_map(|m| m.genes().map(str::as_bytes))
                    .collect();
                let x = data::read_selected(&c.orthogroup_tpm, c.threads, &mut ids, Some(&wanted))?;
                let found: std::collections::HashSet<_> =
                    x.names.iter().map(String::as_str).collect();
                for m in &models {
                    ensure!(
                        m.genes().next().is_none() || m.genes().any(|g| found.contains(g)),
                        "no model OGs in target expression"
                    );
                }
                writeln!(
                    out,
                    "Prediction targets  {}    Matched OGs  {}",
                    ids.len(),
                    found.len()
                )?;
            }
            AnalysisKind::Amino(c) => c.validate(self.stage, model, &mut out)?,
        }
        writeln!(out, "Input checks passed. No models fitted.")?;
        Ok(())
    }
}

pub(crate) struct Training<'a, W> {
    pub metadata: &'a Metadata,
    pub split: &'a Split,
    pub study: &'a Study,
    pub arms: &'a [Condition<W>],
    pub selection: &'a Selection,
    pub predict: bool,
}

fn counts(samples: &[Sample], arm: Option<usize>) -> Counts {
    let mut groups = Counts::new();
    for s in samples {
        let n = groups.entry(s.group.clone()).or_default();
        if arm.is_none_or(|i| s.eligible[i]) {
            n[s.positive as usize] += 1;
        }
    }
    groups
}

fn check_training(groups: &Counts, ids: &[String], cross: bool) -> Result<usize> {
    let mut total = [0usize; 2];
    let mut paired = false;
    for id in ids {
        let n = groups[id];
        ensure!(n != [0, 0], "no eligible training samples in group {id}");
        paired |= !n.contains(&0);
        total[0] += n[0];
        total[1] += n[1];
    }
    ensure!(!total.contains(&0), "training requires both classes");
    ensure!(
        !cross || paired,
        "cross weighting needs a training group containing both states"
    );
    Ok(total.iter().sum())
}

impl<W> Training<'_, W> {
    pub fn check(
        &self,
        stage: Stage,
        requires_pair: impl Fn(&W) -> bool,
        out: &mut impl Write,
    ) -> Result<Vec<String>> {
        writeln!(
            out,
            "Trait column  {}    Split column  {}",
            self.metadata.trait_state_col, self.metadata.split_group_col
        )?;
        let plan = split::plan(self.split)?;
        let predict = stage.refit() && self.predict;
        let (mut samples, mut targets) = data::labeled_rows(
            self.metadata,
            self.arms.iter().map(|a| a.training_subset_col.as_deref()),
            &plan,
            predict,
        )?;
        split::group_rows(&samples, &plan)?;
        let mut ids = samples.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
        let all = counts(&samples, None);
        writeln!(
            out,
            "Labeled samples  {}    Groups  {}",
            samples.len(),
            all.len()
        )?;
        writeln!(out, "group\tstate_0\tstate_1")?;
        for (g, [a, b]) in &all {
            writeln!(out, "{g}\t{a}\t{b}")?;
        }
        let mut folds = if stage == Stage::FinalFit {
            vec![]
        } else {
            let base = if plan.is_empty() {
                split::outer(self.split, &samples)?
            } else {
                plan.clone()
            };
            split::expand(base, self.study)?.0
        };
        let outer = folds.len();
        if stage.refit() {
            // Holdouts are already present in the labeled rows before final_training.
            ids.extend(targets.iter().map(|s| s.id.clone()));
            let groups = split::final_training(&mut samples, &mut targets, &plan, predict);
            if stage == Stage::FinalFit && !predict {
                ids = samples.iter().map(|s| s.id.clone()).collect();
            }
            folds.push(Fold {
                id: "final".into(),
                training: groups.into_iter().collect(),
                validation: vec![],
            });
        }
        if predict {
            for pool in ["holdout", "external_test", "discovery_inference"] {
                writeln!(
                    out,
                    "{pool}  {}",
                    targets.iter().filter(|s| s.pool == pool).count()
                )?;
            }
        }
        writeln!(
            out,
            "condition\tfit\ttraining\tvalidation\tinner_folds\tselection"
        )?;
        for (i, arm) in self.arms.iter().enumerate() {
            let eligible = counts(&samples, Some(i));
            let paired = requires_pair(&arm.feature_weighting);
            for (j, f) in folds.iter().enumerate() {
                let v: usize = f
                    .validation
                    .iter()
                    .map(|g| all[g].iter().sum::<usize>())
                    .sum();
                let message = || format!("condition {}, fit {}", arm.name, f.id);
                let n = check_training(&eligible, &f.training, paired).with_context(message)?;
                let opt = self.selection;
                let k = if opt.inner_cv_strategy == Strategy::Logo {
                    2
                } else {
                    opt.inner_cv_n_splits
                };
                let (inner, how) = if !arm.tunes() {
                    (0, "fixed")
                } else if f.training.len() < k {
                    selection::fallback(arm, opt).with_context(message)?;
                    (0, "fallback")
                } else {
                    let sizes = f
                        .training
                        .iter()
                        .map(|id| (id.clone(), eligible[id]))
                        .collect();
                    let inner = split::grouped(sizes, opt.inner_cv_strategy, k, opt.seed)
                        .with_context(message)?;
                    for fold in &inner {
                        check_training(&eligible, &fold.training, paired)
                            .with_context(|| format!("{}, inner fold {}", message(), fold.id))?;
                    }
                    let scored = inner
                        .iter()
                        .filter(|fold| {
                            matches!(opt.selection_metric, Metric::LogLoss)
                                || (0..2).all(|state| {
                                    fold.validation.iter().any(|id| eligible[id][state] > 0)
                                })
                        })
                        .count();
                    let needed = if opt.selection_rule == Rule::OneSe {
                        2
                    } else {
                        1
                    };
                    ensure!(
                        scored >= needed,
                        "{}, {} has {scored} scorable inner folds, needs at least {needed}",
                        message(),
                        opt.selection_metric.name()
                    );
                    (inner.len(), "cv")
                };
                let name = if j == outer { "final" } else { &f.id };
                writeln!(out, "{}\t{name}\t{n}\t{v}\t{inner}\t{how}", arm.name)?;
            }
        }
        Ok(ids)
    }
}
