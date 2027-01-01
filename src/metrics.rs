//! Evaluate each fold independently. Macro averages weight folds equally.
pub(crate) mod curves;
use crate::output::{Reports, Table};
use crate::{config::Metric, data::Sample, solver::sigmoid, split::Coordinate};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

pub(crate) const NAMES: [&str; 9] = [
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "roc_auc",
    "sensitivity",
    "specificity",
    "average_precision",
];
pub(crate) type Scores = [Option<f64>; NAMES.len()];

impl Metric {
    pub fn name(self) -> &'static str {
        NAMES[self.index()]
    }
    fn index(self) -> usize {
        match self {
            Self::LogLoss => 0,
            Self::BalancedAccuracy => 3,
            Self::Mcc => 4,
        }
    }
    pub(crate) fn score_labels(
        self,
        pairs: impl ExactSizeIterator<Item = (bool, f64)>,
    ) -> Result<Option<f64>> {
        Ok(score_labels(pairs, false)?[self.index()])
    }
    pub fn score(self, samples: &[Sample], predictions: &[(usize, f64)]) -> Result<Option<f64>> {
        Ok(evaluate(samples, predictions, false)?[self.index()])
    }
}

pub(crate) fn counts(labels: impl ExactSizeIterator<Item = bool>) -> (usize, usize) {
    let n = labels.len();
    let pos = labels.filter(|v| *v).count();
    (pos, n - pos)
}

fn evaluate(samples: &[Sample], pairs: &[(usize, f64)], auc: bool) -> Result<Scores> {
    score_labels(pairs.iter().map(|&(i, z)| (samples[i].positive, z)), auc)
}

fn log_loss(y: bool, z: f64) -> f64 {
    let u = if y { -z } else { z };
    u.max(0.) + (-u.abs()).exp().ln_1p()
}

#[derive(Clone, Copy)]
pub(crate) struct TrainingLoss(usize, f64);
impl TrainingLoss {
    pub fn new(labels: &[bool], logits: &[f64]) -> Result<Self> {
        ensure!(
            !labels.is_empty() && labels.len() == logits.len(),
            "invalid training predictions"
        );
        let mean = labels
            .iter()
            .zip(logits)
            .map(|(&y, &z)| log_loss(y, z))
            .sum::<f64>()
            / labels.len() as f64;
        ensure!(mean.is_finite(), "nonfinite training loss");
        Ok(Self(labels.len(), mean))
    }
}

pub(crate) fn score_labels(
    pairs: impl ExactSizeIterator<Item = (bool, f64)>,
    auc: bool,
) -> Result<Scores> {
    ensure!(pairs.len() > 0, "empty validation set");
    let n = pairs.len() as f64;
    let mut cells = [0.; 4];
    let mut loss = 0.;
    let mut brier = 0.;
    let mut ranked = vec![];
    for (y, z) in pairs {
        ensure!(z.is_finite(), "nonfinite logit");
        let p = sigmoid(z);
        cells[2 * usize::from(y) + usize::from(p >= 0.5)] += 1.;
        loss += log_loss(y, z);
        brier += (p - f64::from(y)).powi(2);
        if auc {
            ranked.push((z, y));
        }
    }
    let [tn, fp, fn_, tp]: [f64; 4] = cells;
    let (neg, pos) = (tn + fp, tp + fn_);
    let both = neg > 0. && pos > 0.;
    let denominator = (pos * neg * (tp + fp) * (tn + fn_)).sqrt();
    let balanced = if both {
        Some(0.5 * (tp / pos + tn / neg))
    } else {
        None
    };
    let mcc = both.then_some({
        if denominator > 0. {
            (tp * tn - fp * fn_) / denominator
        } else {
            0.
        }
    });
    let roc = (auc && both).then(|| {
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        roc_auc(&ranked, |_, _| {})
    });
    Ok([
        Some(loss / n),
        Some(brier / n),
        Some((tp + tn) / n),
        balanced,
        mcc,
        roc,
        (pos > 0.).then_some(tp / pos),
        (neg > 0.).then_some(tn / neg),
        roc.map(|_| curves::average_precision(&ranked, pos, |_, _| {})),
    ])
}

pub(crate) fn tied_logits(z: f64, v: f64) -> bool {
    (z - v).abs() <= 16. * f64::EPSILON * z.abs().max(v.abs()).max(1.)
}

/// Both labels must occur, sorted by increasing logit. Visit the counts of
/// negatives below and at-or-below each positive, with the same ties as AUC.
pub(crate) fn roc_auc(ranked: &[(f64, bool)], mut visit: impl FnMut(usize, usize)) -> f64 {
    // For each positive, partition the sorted negatives into wins, ties
    // and losses. Pairwise ties avoid chaining a run of small differences.
    let negatives: Vec<_> = ranked
        .iter()
        .filter_map(|&(z, y)| (!y).then_some(z))
        .collect();
    let (mut lo, mut hi) = (0, 0);
    let mut wins = 0.;
    for (z, _) in ranked.iter().copied().filter(|p| p.1) {
        let tied = |v| tied_logits(z, v);
        while lo < negatives.len() && negatives[lo] < z && !tied(negatives[lo]) {
            lo += 1;
        }
        hi = hi.max(lo);
        while hi < negatives.len() && tied(negatives[hi]) {
            hi += 1;
        }
        visit(lo, hi);
        wins += lo as f64 + 0.5 * (hi - lo) as f64;
    }
    wins / ((ranked.len() - negatives.len()) as f64 * negatives.len() as f64)
}

pub fn mean_se(values: &[f64]) -> (f64, Option<f64>) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let se = (n > 1.)
        .then(|| (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt());
    (mean, se)
}

fn mean(rows: &[Scores]) -> Scores {
    std::array::from_fn(|i| {
        let values: Vec<_> = rows.iter().filter_map(|r| r[i]).collect();
        (!values.is_empty()).then(|| mean_se(&values).0)
    })
}

const CLASS_COUNTS: &[&str] = &["n_pos", "n_neg"];

fn table(out: Reports<'_>, name: &str, columns: &[&str], extra: &[&str]) -> Result<Table> {
    let mut w = out.writer(name)?;
    w.write_record(columns.iter().chain(&NAMES).chain(extra))?;
    Ok(w)
}

fn class_counts(samples: &[Sample], rows: &[(usize, f64)]) -> (usize, usize) {
    counts(rows.iter().map(|&(i, _)| samples[i].positive))
}

type Key = (Option<usize>, usize);
#[derive(Default)]
struct Partition {
    folds: Vec<Scores>,
    lines: BTreeMap<String, (curves::Line, curves::Line)>,
    pooled: Vec<(usize, f64)>,
}
fn size_label(k: Option<usize>) -> String {
    k.map_or_else(|| "all".into(), |v| v.to_string())
}

/// Scores for samples outside the CV population. Never feed them into metrics.
pub(crate) struct TargetReport {
    writer: Table,
    ids: Vec<(String, &'static str)>,
}

impl TargetReport {
    pub fn new(out: Reports<'_>, targets: &[crate::data::Target]) -> Result<Self> {
        let mut writer = out.writer("target_predictions_by_fold.tsv")?;
        writer.write_record([
            "condition",
            "fold_id",
            "sample_id",
            "pool",
            "prob",
            "logit",
            "pred_label_fixed_threshold",
        ])?;
        let ids = targets.iter().map(|t| (t.id.clone(), t.pool)).collect();
        Ok(Self { writer, ids })
    }

    pub fn add(&mut self, condition: &str, fold: &str, logits: &[f64]) -> Result<()> {
        ensure!(
            logits.len() == self.ids.len() && logits.iter().all(|z| z.is_finite()),
            "invalid outer-fold target predictions"
        );
        for ((id, pool), &z) in self.ids.iter().zip(logits) {
            let p = sigmoid(z);
            self.writer
                .serialize((condition, fold, id, pool, p, z, u8::from(p >= 0.5)))?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

pub struct Report {
    predictions: Table,
    folds: Table,
    losses: Table,
    repeats: Table,
    summary: Table,
    comparisons: Table,
    per_group: Table,
    support: Table,
    curves: Option<curves::Writer>,
    current: BTreeMap<String, BTreeMap<Key, Partition>>,
    previous: Vec<(String, BTreeMap<Key, Scores>)>,
}

impl Report {
    pub fn new(out: Reports<'_>, study: bool) -> Result<Self> {
        let mut predictions = out.writer("prediction_cv.tsv")?;
        predictions.write_record([
            "condition",
            "fold_id",
            "group_id",
            "sample_id",
            "true_label",
            "prob",
            "pred_label_fixed_threshold",
            "logit",
        ])?;
        let mut losses = out.writer("loss_by_split_cv.tsv")?;
        losses.write_record([
            "condition",
            "fold_id",
            "n_train",
            "n_validation",
            "train_log_loss",
            "validation_log_loss",
        ])?;
        let mut support = out.writer("metric_support.tsv")?;
        support.write_record([
            "condition",
            "training_group_count",
            "repeat",
            "metric",
            "n_folds",
            "n_valid_folds",
        ])?;
        Ok(Self {
            support,
            losses,
            curves: (!study).then(|| curves::Writer::new(out)).transpose()?,
            per_group: table(
                out,
                "metrics_by_validation_group.tsv",
                &["condition", "fold_id", "group_id", "n_validation"],
                CLASS_COUNTS,
            )?,
            predictions,
            folds: table(
                out,
                "metrics_cv.tsv",
                &["condition", "fold_id", "n_validation"],
                CLASS_COUNTS,
            )?,
            repeats: table(
                out,
                "condition_metrics.tsv",
                &[
                    "condition",
                    "training_group_count",
                    "repeat",
                    "aggregation",
                    "n_folds",
                    "n_validation",
                ],
                CLASS_COUNTS,
            )?,
            summary: table(
                out,
                "study_summary.tsv",
                &[
                    "condition",
                    "training_group_count",
                    "aggregation",
                    "repeats",
                ],
                &[],
            )?,
            comparisons: table(
                out,
                "pairwise_comparisons.tsv",
                &["condition", "reference", "training_group_count", "repeat"],
                &[],
            )?,
            current: BTreeMap::new(),
            previous: vec![],
        })
    }

    pub fn add(
        &mut self,
        name: &str,
        fold: &str,
        coord: &Coordinate,
        training: impl Into<Option<TrainingLoss>>,
        samples: &[Sample],
        pairs: &[(usize, f64)],
    ) -> Result<()> {
        let curves = self
            .curves
            .as_ref()
            .map(|_| curves::for_pairs(samples, pairs))
            .transpose()?;
        let scores = match &curves {
            Some(v) => v.scores,
            None => evaluate(samples, pairs, true)?,
        };
        // Saved predictions do not contain in-sample logits for a combined fit.
        if let Some(training) = training.into() {
            self.losses
                .serialize((name, fold, training.0, pairs.len(), training.1, scores[0]))?;
        }
        let counts = class_counts(samples, pairs);
        self.folds
            .serialize((name, fold, pairs.len(), scores, counts))?;
        let first = &samples[pairs[0].0].group;
        if pairs.iter().all(|&(i, _)| samples[i].group == *first) {
            self.per_group
                .serialize((name, fold, first, pairs.len(), scores, counts))?;
        } else {
            let mut groups = BTreeMap::<_, Vec<_>>::new();
            for &(i, z) in pairs {
                groups.entry(&samples[i].group).or_default().push((i, z));
            }
            for (id, rows) in groups {
                self.per_group.serialize((
                    name,
                    fold,
                    id,
                    rows.len(),
                    evaluate(samples, &rows, true)?,
                    class_counts(samples, &rows),
                ))?;
            }
        }
        for &(i, z) in pairs {
            let s = &samples[i];
            let prob = sigmoid(z);
            self.predictions.serialize((
                name,
                fold,
                &s.group,
                &s.id,
                u8::from(s.positive),
                prob,
                u8::from(prob >= 0.5),
                z,
            ))?;
        }
        let part = self
            .current
            .entry(name.to_owned())
            .or_default()
            .entry((coord.count, coord.repeat))
            .or_default();
        if let Some(c) = curves
            && !c.roc.is_empty()
        {
            part.lines.insert(fold.to_owned(), (c.roc, c.pr));
        }
        part.folds.push(scores);
        part.pooled.extend_from_slice(pairs);
        Ok(())
    }

    pub fn finish_condition(&mut self, name: &str, samples: &[Sample]) -> Result<()> {
        let mut combined = BTreeMap::<_, Vec<Scores>>::new();
        let mut by_repeat = BTreeMap::new();
        for ((k, repeat), part) in self
            .current
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("missing predictions for {name}"))?
        {
            let avg = mean(&part.folds);
            let counts = class_counts(samples, &part.pooled);
            let pooled = if let Some(w) = &mut self.curves {
                let c = curves::for_pairs(samples, &part.pooled)?;
                w.write(name, part.lines, &c)?;
                c.scores
            } else {
                evaluate(samples, &part.pooled, true)?
            };
            for (i, metric) in NAMES.iter().enumerate() {
                let valid = part.folds.iter().filter(|s| s[i].is_some()).count();
                self.support.serialize((
                    name,
                    size_label(k),
                    repeat,
                    metric,
                    part.folds.len(),
                    valid,
                ))?;
            }
            by_repeat.insert((k, repeat), avg);
            for (mode, scores) in [("macro", avg), ("pooled", pooled)] {
                self.repeats.serialize((
                    name,
                    size_label(k),
                    repeat,
                    mode,
                    part.folds.len(),
                    part.pooled.len(),
                    scores,
                    counts,
                ))?;
                combined.entry((k, mode)).or_default().push(scores);
            }
            for (other, baseline) in &self.previous {
                let reference = baseline[&(k, repeat)];
                let diff: Scores = std::array::from_fn(|i| Some(avg[i]? - reference[i]?));
                self.comparisons
                    .serialize((name, other, size_label(k), repeat, diff))?;
            }
        }
        for ((k, mode), repeats) in combined {
            self.summary
                .serialize((name, size_label(k), mode, repeats.len(), mean(&repeats)))?;
        }
        self.previous.push((name.to_owned(), by_repeat));
        Ok(())
    }
    pub fn flush(&mut self) -> Result<()> {
        self.per_group.flush()?;
        self.support.flush()?;
        if let Some(c) = &mut self.curves {
            c.flush()?;
        }
        self.predictions.flush()?;
        self.losses.flush()?;
        self.folds.flush()?;
        self.repeats.flush()?;
        self.summary.flush()?;
        self.comparisons.flush()?;
        Ok(())
    }
}

#[test]
fn auc_roundoff_ties_are_pairwise_and_do_not_merge_distinct_logits() {
    let auc = |a: f64, b: f64| {
        score_labels([(true, a), (false, b)].into_iter(), true).unwrap()[5].unwrap()
    };
    assert_eq!(auc(-1.3732653608351375, -1.3732653608351377), 0.5);
    assert_eq!(auc(1.0, 1.0 + 1e-12), 0.);
    assert_eq!(auc(41., 40.), 1.);
    let d = 12. * f64::EPSILON;
    let pairs = [(false, 0.), (false, d), (true, 2. * d), (true, 3. * d)];
    // The first positive ties only the second negative.
    assert_eq!(
        score_labels(pairs.into_iter(), true).unwrap()[5],
        Some(0.875)
    );
    let flip = pairs.map(|(y, z)| (!y, -z));
    assert_eq!(
        score_labels(flip.into_iter(), true).unwrap()[5],
        Some(0.875)
    );
}

#[test]
fn ties_and_missing_class() {
    let samples: Vec<_> = [true, false, true, false]
        .into_iter()
        .map(|positive| Sample {
            positive,
            id: String::new(),
            group: String::new(),
            eligible: vec![],
        })
        .collect();
    let s = evaluate(&samples, &[(0, 0.), (1, 0.), (2, 1.), (3, -1.)], true).unwrap();
    assert_eq!(s[5], Some(0.875));
    assert_eq!(s[3], Some(0.75));
    let s = evaluate(&samples, &[(0, -1000.)], true).unwrap();
    assert_eq!(s[0], Some(1000.));
    assert_eq!(&s[3..], &[None, None, None, Some(0.), None, None]);
}
