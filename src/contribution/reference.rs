//! Contrast OG terms against the training negatives, using the fitting weights.
//! Keep all-term totals separate from the bounded directional rankings.
use super::{Ranked, Term, Values};
use crate::{
    features::Training,
    output::{Reports, Table},
    solver::sigmoid,
};
use anyhow::{Result, ensure};

pub(super) fn negative_weights(labels: &[bool], weights: &[f64]) -> Vec<f64> {
    assert_eq!(labels.len(), weights.len());
    let mass: f64 = labels
        .iter()
        .zip(weights)
        .filter_map(|(&y, &w)| (!y).then_some(w))
        .sum();
    debug_assert!(mass > 0.);
    labels
        .iter()
        .zip(weights)
        .map(|(&y, &w)| if y { 0. } else { w / mass })
        .collect()
}

pub(crate) fn expression_reference(train: &Training, beta: &[f64]) -> Vec<f64> {
    let weights = negative_weights(&train.labels, &train.weights);
    beta.iter()
        .enumerate()
        .map(|(j, &b)| {
            if b == 0. {
                return 0.;
            }
            train
                .x
                .col_as_slice(j)
                .iter()
                .zip(&weights)
                .map(|(&v, w)| v * b * w)
                .sum()
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Evidence {
    raw: f64,
    mean: f64,
    support: usize,
    tpm: Option<f64>,
}

#[derive(Default)]
pub(super) struct Contrast {
    terms: Ranked<Evidence>,
    unsupported: f64,
    unsupported_abs: f64,
    total_abs: f64,
}

impl Contrast {
    pub fn add(
        &mut self,
        k: usize,
        gene: usize,
        raw: f64,
        mean: f64,
        support: usize,
        tpm: Option<f64>,
    ) {
        let value = raw - mean;
        self.total_abs += value.abs();
        if support == 0 {
            self.unsupported += value;
            self.unsupported_abs += value.abs();
        }
        // Keep the top-ten support diagnostic independent of output truncation.
        self.terms.add(
            k.max(10),
            Term {
                value,
                gene,
                position: 0,
                detail: Evidence {
                    raw,
                    mean,
                    support,
                    tpm,
                },
            },
        );
    }
}

// Keep full, unweighted training observations for the evidence panels.
// Raw TPM excludes missing measurements. Deltas include every fitted sample.
pub(super) struct Distribution {
    gene: usize,
    quartiles: [[f64; 3]; 2],
    deltas: Option<[Vec<f64>; 2]>,
    pub tpm: Option<[Vec<f64>; 2]>,
}
impl Distribution {
    pub fn new(gene: usize, labels: &[bool], values: impl Iterator<Item = f64>) -> Self {
        let mut deltas = [Vec::new(), Vec::new()];
        for (&state, value) in labels.iter().zip(values) {
            deltas[state as usize].push(value);
        }
        for v in &mut deltas {
            v.sort_unstable_by(f64::total_cmp);
        }
        let quartiles = deltas
            .each_ref()
            .map(|v| [0.25, 0.5, 0.75].map(|p| crate::workflow::profiles::quantile(v, p)));
        Self {
            gene,
            quartiles,
            deltas: Some(deltas),
            tpm: None,
        }
    }
}

impl Values {
    // A CV model can only explain OGs ranked on its held-out rows. Release
    // all other point arrays before queueing this fit for ordered output.
    pub(crate) fn retain_ranked_points(&mut self) {
        if self.distributions.is_empty() {
            return;
        }
        let ranked = self
            .rows
            .iter()
            .flat_map(|r| r.delta.terms.best.iter().flatten().map(|t| t.gene))
            .collect::<std::collections::HashSet<_>>();
        for d in &mut self.distributions {
            if !ranked.contains(&d.gene) {
                d.deltas = None;
                d.tpm = None;
            }
        }
    }
}

pub(super) struct Report {
    distributions: Option<Table>,
    summary: Table,
    og: Table,
}

impl Report {
    pub fn open(out: Reports<'_>, prefix: &str) -> Result<Self> {
        let mut summary = out.writer(&format!("{prefix}reference_summary.tsv"))?;
        let mut og = out.writer(&format!("{prefix}reference_og.tsv"))?;
        let key = ["condition", "fold_id", "sample_id", "model_id"];
        summary.write_record(key.into_iter().chain([
            "logit",
            "negative_reference_logit",
            "positive_delta",
            "negative_delta",
            "other_positive",
            "other_negative",
            "reconstruction_error",
            "unsupported_og_net_delta",
            "unsupported_og_abs_fraction",
            "probability_if_unsupported_terms_at_reference",
            "crosses_0_5_if_unsupported_at_reference",
            "n_positive_top10",
            "observed_in_positive_top10",
            "n_negative_top10",
            "observed_in_negative_top10",
        ]))?;
        og.write_record(key.into_iter().chain([
            "direction",
            "rank",
            "feature",
            "delta",
            "raw_contribution",
            "training_negative_mean",
            "support_count",
            "probability_if_this_term_at_reference",
            "tpm",
        ]))?;
        let distributions = if prefix.is_empty() {
            let mut t = out.writer("reference_distribution.tsv")?;
            t.write_record([
                "condition",
                "fold_id",
                "model_id",
                "feature",
                "q25_0",
                "median_0",
                "q75_0",
                "q25_1",
                "median_1",
                "q75_1",
                "training_delta",
                "training_tpm",
            ])?;
            Some(t)
        } else {
            None
        };
        Ok(Self {
            summary,
            og,
            distributions,
        })
    }

    pub fn sample<'a>(
        &mut self,
        key: (&str, &str, &str, Option<usize>),
        values: &Values,
        row: usize,
        intercept: f64,
        logit: f64,
        gene: impl Fn(usize) -> &'a str,
    ) -> Result<()> {
        let d = &values.rows[row].delta;
        let base = intercept + values.reference_sum;
        let [negative, positive] = d.terms.totals;
        let residual = logit - (base + positive + negative);
        ensure!(
            residual.is_finite() && d.total_abs.is_finite(),
            "nonfinite reference contrast for {}",
            key.2
        );
        let mut counts = [[0usize; 2]; 2];
        let mut other = d.terms.omitted;
        for side in [1, 0] {
            let direction = if side == 1 { "positive" } else { "negative" };
            for (k, t) in d.terms.best[side]
                .clone()
                .into_sorted_vec()
                .into_iter()
                .enumerate()
            {
                let evidence = t.detail;
                if k < 10 {
                    counts[side][0] += 1;
                    counts[side][1] += usize::from(evidence.support > 0);
                }
                if k >= values.options.og {
                    other[side] += t.value;
                    continue;
                }
                self.og.serialize((
                    key,
                    direction,
                    k + 1,
                    gene(t.gene),
                    t.value,
                    evidence.raw,
                    evidence.mean,
                    evidence.support,
                    sigmoid(logit - t.value),
                    evidence.tpm,
                ))?;
            }
        }
        let fraction = if d.total_abs > 0. {
            Some(d.unsupported_abs / d.total_abs)
        } else {
            None
        };
        let p = sigmoid(logit - d.unsupported);
        self.summary.serialize((
            key,
            logit,
            base,
            positive,
            negative,
            other[1],
            other[0],
            residual,
            d.unsupported,
            fraction,
            p,
            (p >= 0.5) != (sigmoid(logit) >= 0.5),
            counts[1],
            counts[0],
        ))?;
        Ok(())
    }
    pub fn distributions<'a>(
        &mut self,
        condition: &str,
        fold: &str,
        model: Option<usize>,
        values: &Values,
        gene: impl Fn(usize) -> &'a str,
    ) -> Result<()> {
        if let Some(t) = &mut self.distributions {
            for d in &values.distributions {
                let points = d.deltas.as_ref().map(serde_json::to_string).transpose()?;
                let tpm = d.tpm.as_ref().map(serde_json::to_string).transpose()?;
                t.serialize((
                    condition,
                    fold,
                    model,
                    gene(d.gene),
                    d.quartiles,
                    points,
                    tpm,
                ))?;
            }
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if let Some(t) = &mut self.distributions {
            t.flush()?;
        }
        self.summary.flush()?;
        self.og.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contribution::Options;
    #[test]
    fn training_quantiles_preserve_ties_and_use_both_classes() {
        assert_eq!(
            Distribution::new(
                0,
                &[true, false, true, false, true, false, true],
                [4., 9., 0., 1., 0., 3., 8.].into_iter()
            )
            .quartiles,
            [[2., 3., 6.], [0., 2., 5.]]
        );
        assert_eq!(
            Distribution::new(0, &[true, false], [-3., 2.].into_iter()).quartiles,
            [[2.; 3], [-3.; 3]]
        );
    }
    #[test]
    fn reference_uses_negative_fit_weights_and_sums_sites_before_ranking() {
        let mut v = Values::training(
            Options::expression(1),
            &[false, true, false],
            &[1., 12., 3.],
        );
        for (i, s) in [2., 10., 6.].into_iter().enumerate() {
            v.site(i, 0, 1, s + 1.);
            v.site(i, 0, 2, -1.);
            v.support(i, 2);
        }
        v.finish_og(0);
        assert_eq!(v.means, [5.]);
        assert_eq!(v.rows[0].delta.terms.totals, [-3., 0.]);
        assert_eq!(v.rows[1].delta.terms.totals, [0., 5.]);
        assert_eq!(v.rows[2].delta.terms.totals, [0., 1.]);
        assert_eq!(v.rows[2].delta.unsupported_abs, 0.);
    }
}
