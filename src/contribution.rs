//! Signed terms in the fitted logit. Keep group contrasts independent of
//! the bounded per-sample rankings. Neither uses inner-CV predictions.
mod reference;
use crate::{
    data::Sample,
    output::{Reports, Table},
    split::{Coordinate, Fold},
};
use anyhow::{Result, ensure};
pub(crate) use reference::expression_reference;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

pub(crate) const DISPLAY_RANK: usize = 5;

/// Labeled errors and unlabeled positive calls share the fixed threshold.
pub(crate) fn show_evidence(state: Option<usize>, probability: f64) -> bool {
    let positive = probability >= 0.5;
    state.map_or(positive, |y| (y == 1) != positive)
}

pub const DEFAULT_K: usize = 20;

#[derive(Clone, Copy, Default)]
pub(crate) struct Options {
    pub og: usize,
    pub site: usize,
    pub cv: bool,
}
impl Options {
    pub fn expression(top: usize) -> Self {
        Self {
            og: top,
            ..Self::default()
        }
    }

    pub fn local(self) -> bool {
        self.og > 0 || self.site > 0
    }
}

// The weakest incumbent is at the top. Ties follow model order.
#[derive(Clone, Copy)]
struct Term<T = ()> {
    detail: T,
    value: f64,
    gene: usize,
    position: usize,
}
impl<T> PartialEq for Term<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T> Eq for Term<T> {}
impl<T> Ord for Term<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .value
            .abs()
            .total_cmp(&self.value.abs())
            .then(self.value.total_cmp(&other.value))
            .then(self.gene.cmp(&other.gene))
            .then(self.position.cmp(&other.position))
    }
}
impl<T> PartialOrd for Term<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Ranked<T = ()> {
    // Negative and positive terms are ranked separately.
    best: [BinaryHeap<Term<T>>; 2],
    totals: [f64; 2],
    omitted: [f64; 2],
}
impl<T> Default for Ranked<T> {
    fn default() -> Self {
        Self {
            best: Default::default(),
            totals: [0.; 2],
            omitted: [0.; 2],
        }
    }
}
impl<T> Ranked<T> {
    #[inline]
    fn add(&mut self, k: usize, term: Term<T>) {
        if term.value == 0. {
            return;
        }
        let side = usize::from(term.value > 0.);
        self.totals[side] += term.value;
        let heap = &mut self.best[side];
        if heap.len() < k {
            heap.push(term);
        } else if let Some(worst) = heap.peek()
            && term < *worst
        {
            self.omitted[side] += worst.value;
            *heap.peek_mut().unwrap() = term;
        } else {
            self.omitted[side] += term.value;
        }
    }
}
#[derive(Default)]
struct Row {
    og: Ranked,
    site: Ranked,
    current: f64,
    tpm: Option<f64>,
    support: usize,
    delta: reference::Contrast,
}
struct Contrast {
    start: usize,
    labels: Vec<bool>,
    counts: [usize; 2],
    values: Vec<(usize, f64)>,
}

pub(crate) struct Values {
    options: Options,
    rows: Vec<Row>,
    groups: BTreeMap<String, Contrast>,
    retained: Vec<usize>,
    reference_sum: f64,
    distributions: Vec<reference::Distribution>,
    training_labels: Vec<bool>,
    // Only training amino-acid models need to accumulate means while
    // streaming sites. Held-out rows always use the fitted means.
    negative_weights: Vec<f64>,
    pub(crate) means: Vec<f64>,
}
impl Values {
    pub fn new(options: Options, n: usize) -> Self {
        Self {
            options,
            rows: (0..n).map(|_| Row::default()).collect(),
            groups: BTreeMap::new(),
            retained: vec![],
            reference_sum: 0.,
            distributions: vec![],
            training_labels: vec![],
            negative_weights: vec![],
            means: vec![],
        }
    }
    pub fn training(options: Options, labels: &[bool], weights: &[f64]) -> Self {
        let mut v = Self::new(options, labels.len());
        v.negative_weights = reference::negative_weights(labels, weights);
        v
    }

    pub fn held(
        options: Options,
        samples: &[&Sample],
        retained: impl Iterator<Item = usize>,
    ) -> Self {
        let mut result = Self::new(options, samples.len());
        if options.cv {
            result.retained = retained.collect();
            let mut start = 0;
            for group in samples.chunk_by(|a, b| a.group == b.group) {
                let labels = group.iter().map(|s| s.positive).collect::<Vec<_>>();
                let pos = labels.iter().filter(|&&v| v).count();
                let old = result.groups.insert(
                    group[0].group.clone(),
                    Contrast {
                        start,
                        labels,
                        counts: [group.len() - pos, pos],
                        values: vec![],
                    },
                );
                debug_assert!(old.is_none());
                start += group.len();
            }
        }
        result
    }
    pub fn expression(
        &mut self,
        x: &faer::Mat<f64>,
        beta: &[f64],
        genes: impl Iterator<Item = usize>,
        means: &[f64],
        recorded: impl Fn(usize, usize) -> Option<f64>,
    ) {
        debug_assert_eq!(x.nrows(), self.rows.len());
        for (j, (gene, &b)) in genes.zip(beta).enumerate() {
            if b == 0. {
                continue;
            }
            for (i, (r, &v)) in self.rows.iter_mut().zip(x.col_as_slice(j)).enumerate() {
                r.current = v * b;
                if !means.is_empty() {
                    r.tpm = recorded(j, i);
                    r.support = usize::from(r.tpm.is_some());
                }
            }
            self.finish_with_mean(gene, means.get(j).copied().unwrap_or(0.));
        }
    }
    pub fn append(&mut self, mut other: Self) {
        debug_assert!(self.groups.is_empty() && other.groups.is_empty());
        self.reference_sum = other.reference_sum;
        self.rows.append(&mut other.rows);
    }
    #[inline]
    pub fn site(&mut self, i: usize, gene: usize, position: usize, value: f64) {
        let row = &mut self.rows[i];
        row.current += value;
        if self.options.site > 0 {
            row.site.add(
                self.options.site,
                Term {
                    detail: (),
                    value,
                    gene,
                    position,
                },
            );
        }
    }
    #[inline]
    pub fn support(&mut self, i: usize, n: usize) {
        self.rows[i].support += n;
    }

    // Full training distributions cannot be reconstructed from truncated
    // per-sample rankings. Summarize before ranking, once per selected fit.
    pub fn expression_distributions(
        &mut self,
        train: &crate::features::Training,
        beta: &[f64],
        reference: &[f64],
        data: &crate::data::Expression,
    ) {
        for (j, &b) in beta.iter().enumerate() {
            if b != 0. {
                let values = train.x.col_as_slice(j).iter().map(|x| b * x - reference[j]);
                let gene = train.transform.features[j].index;
                let mut dist = reference::Distribution::new(gene, &train.labels, values);
                let mut tpm = [Vec::new(), Vec::new()];
                for (&idx, &y) in train.rows.iter().zip(&train.labels) {
                    if let Some(v) = data.columns[gene].recorded_tpm(idx) {
                        tpm[y as usize].push(v);
                    }
                }
                dist.tpm = Some(tpm);
                self.distributions.push(dist);
            }
        }
    }
    pub fn collect_training(&mut self, labels: &[bool]) {
        self.training_labels = labels.to_vec();
    }
    pub fn use_training_reference(&mut self, fitted: Self) {
        self.distributions = fitted.distributions;
        self.means = fitted.means;
    }

    pub fn finish_og(&mut self, gene: usize) {
        let mean = if self.negative_weights.is_empty() {
            self.means.get(gene).copied().unwrap_or(0.)
        } else {
            let v = self
                .rows
                .iter()
                .zip(&self.negative_weights)
                .map(|(r, w)| r.current * w)
                .sum();
            if self.means.len() <= gene {
                self.means.resize(gene + 1, 0.);
            }
            self.means[gene] = v;
            v
        };
        if !self.training_labels.is_empty() {
            let values = self.rows.iter().map(|r| r.current - mean);
            self.distributions.push(reference::Distribution::new(
                gene,
                &self.training_labels,
                values,
            ));
        }
        self.finish_with_mean(gene, mean);
    }

    pub fn finish_with_mean(&mut self, gene: usize, mean: f64) {
        self.reference_sum += mean;
        for g in self.groups.values_mut() {
            if g.counts.contains(&0) {
                continue;
            }
            let mut sums = [0.; 2];
            for (r, &y) in self.rows[g.start..].iter().zip(&g.labels) {
                sums[y as usize] += r.current;
            }
            let value = sums[1] / g.counts[1] as f64 - sums[0] / g.counts[0] as f64;
            if value != 0. {
                g.values.push((gene, value));
            }
        }
        for row in &mut self.rows {
            let value = std::mem::take(&mut row.current);
            let support = std::mem::take(&mut row.support);
            if self.options.og > 0 {
                row.delta
                    .add(self.options.og, gene, value, mean, support, row.tpm.take());
            }
            if self.options.local() {
                row.og.add(
                    self.options.og,
                    Term {
                        detail: (),
                        value,
                        gene,
                        position: 0,
                    },
                );
            }
        }
    }
}

pub(crate) struct Local {
    reference: Option<reference::Report>,
    summary: Table,
    og: Option<Table>,
    site: Option<Table>,
}
impl Local {
    pub fn open(out: Reports<'_>, opts: Options, prefix: &str) -> Result<Option<Self>> {
        Self::open_for_model(out, opts, prefix, true)
    }
    pub fn open_for_model(
        out: Reports<'_>,
        opts: Options,
        prefix: &str,
        has_reference: bool,
    ) -> Result<Option<Self>> {
        if !opts.local() {
            return Ok(None);
        }
        let mut summary = out.writer(&format!("{prefix}contribution_summary.tsv"))?;
        summary.write_record([
            "condition",
            "fold_id",
            "sample_id",
            "model_id",
            "logit",
            "intercept",
            "positive_sum",
            "negative_sum",
            "other_positive",
            "other_negative",
            "reconstruction_error",
            "other_site_positive",
            "other_site_negative",
        ])?;
        let terms = |level: &str, k: usize| -> Result<Option<Table>> {
            if k == 0 {
                return Ok(None);
            }
            let mut t = out.writer(&format!("{prefix}{level}_contribution.tsv"))?;
            let mut header = vec![
                "condition",
                "fold_id",
                "sample_id",
                "model_id",
                "direction",
                "rank",
                "feature",
            ];
            if level == "site" {
                header.push("position_1based")
            }
            header.push("contribution");
            t.write_record(header)?;
            Ok(Some(t))
        };
        if !has_reference && opts.og > 0 {
            crate::workflow::warning!(
                "Warning: this model predates negative references. Refit to obtain reference reports."
            );
        }
        Ok(Some(Self {
            reference: (has_reference && opts.og > 0)
                .then(|| reference::Report::open(out, prefix))
                .transpose()?,
            summary,
            og: terms("og", opts.og)?,
            site: terms("site", opts.site)?,
        }))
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
        if let Some(t) = &mut self.reference {
            t.sample(key, values, row, intercept, logit, &gene)?;
        }
        let r = &values.rows[row];
        let [neg, pos] = r.og.totals;
        let error = logit - (intercept + pos + neg);
        ensure!(error.is_finite(), "nonfinite contribution for {}", key.2);
        let other = r.og.omitted;
        for (level, table) in [(&r.og, &mut self.og), (&r.site, &mut self.site)] {
            if let Some(t) = table {
                for side in [1, 0] {
                    let sign = if side == 1 { "positive" } else { "negative" };
                    let ranked = level.best[side].clone().into_sorted_vec();
                    for (rank, v) in ranked.iter().enumerate() {
                        let head = (key, sign, rank + 1, gene(v.gene));
                        if v.position == 0 {
                            t.serialize((head, v.value))?;
                        } else {
                            t.serialize((head, v.position, v.value))?;
                        }
                    }
                }
            }
        }
        let site_tail = |side: usize| self.site.as_ref().map(|_| r.site.omitted[side]);
        self.summary.serialize((
            key,
            logit,
            intercept,
            pos,
            neg,
            other[1],
            other[0],
            error,
            site_tail(1),
            site_tail(0),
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
        if let Some(t) = &mut self.reference {
            t.distributions(condition, fold, model, values, gene)?;
        }
        Ok(())
    }
    pub fn flush(&mut self) -> Result<()> {
        self.summary.flush()?;
        if let Some(t) = &mut self.reference {
            t.flush()?;
        }
        if let Some(t) = &mut self.og {
            t.flush()?
        }
        if let Some(t) = &mut self.site {
            t.flush()?
        }
        Ok(())
    }
}

// The final feature universe is the union of retained OGs in each
// condition and training size. Store only nonzero contrasts until it is known.
struct HeldOut {
    fold: String,
    counts: [usize; 2],
    values: Vec<(usize, f64)>,
}
#[derive(Default)]
struct Summary {
    genes: BTreeSet<usize>,
    groups: BTreeMap<String, Vec<HeldOut>>,
}

pub(crate) struct Cv {
    names: Vec<String>,
    by_group: Table,
    summary: Table,
    results: BTreeMap<(String, Option<usize>), Summary>,
}
impl Cv {
    pub fn open(out: Reports<'_>, names: Vec<String>) -> Result<Self> {
        let mut by_group = out.writer("cv_contribution_by_group.tsv")?;
        by_group.write_record([
            "condition",
            "training_group_count",
            "fold_id",
            "group_id",
            "feature",
            "cv_contribution",
            "n_pos",
            "n_neg",
        ])?;
        let mut summary = out.writer("cv_contribution.tsv")?;
        summary.write_record([
            "condition",
            "training_group_count",
            "feature",
            "cv_contribution",
            "cv_positive_fraction",
            "n_valid_groups",
            "n_groups",
        ])?;
        Ok(Self {
            names,
            by_group,
            summary,
            results: BTreeMap::new(),
        })
    }
    pub fn add(
        &mut self,
        name: &str,
        fold: &Fold,
        coord: &Coordinate,
        values: &Values,
    ) -> Result<()> {
        let result = self
            .results
            .entry((name.to_owned(), coord.count))
            .or_default();
        result.genes.extend(values.retained.iter().copied());
        for id in &fold.validation {
            let g = &values.groups[id];
            ensure!(
                g.values.iter().all(|&(_, v)| v.is_finite()),
                "nonfinite CV contribution for {id}"
            );
            result.groups.entry(id.clone()).or_default().push(HeldOut {
                fold: fold.id.clone(),
                counts: g.counts,
                values: g.values.clone(),
            });
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        let mut fold_values = vec![0.; self.names.len()];
        for ((name, count), s) in self.results {
            let label = count.map_or_else(|| "all".to_owned(), |n| n.to_string());
            let genes = s.genes.into_iter().collect::<Vec<_>>();
            let mut sums = vec![0.; genes.len()];
            let mut positive = vec![0; genes.len()];
            let mut n = 0;
            let groups = s.groups.len();
            let mut repeated = vec![0.; genes.len()];
            for (id, folds) in s.groups {
                repeated.fill(0.);
                let mut valid = 0;
                for f in folds {
                    let [neg, pos] = f.counts;
                    let paired = neg > 0 && pos > 0;
                    valid += usize::from(paired);
                    for &(gene, v) in &f.values {
                        fold_values[gene] = v;
                    }
                    for (k, &gene) in genes.iter().enumerate() {
                        let v = std::mem::take(&mut fold_values[gene]);
                        self.by_group.serialize((
                            &name,
                            &label,
                            &f.fold,
                            &id,
                            &self.names[gene],
                            paired.then_some(v),
                            pos,
                            neg,
                        ))?;
                        repeated[k] += v;
                    }
                }
                if valid > 0 {
                    n += 1;
                    for (k, &sum) in repeated.iter().enumerate() {
                        let v = sum / valid as f64;
                        sums[k] += v;
                        positive[k] += usize::from(v > 0.);
                    }
                }
            }
            let mean = |x: f64| if n > 0 { Some(x / n as f64) } else { None };
            for (k, &gene) in genes.iter().enumerate() {
                self.summary.serialize((
                    &name,
                    &label,
                    &self.names[gene],
                    mean(sums[k]),
                    mean(positive[k] as f64),
                    n,
                    groups,
                ))?;
            }
        }
        self.by_group.flush()?;
        self.summary.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tails_keep_evictions_ties_and_both_signs() {
        let mut ranked = Ranked::default();
        for (gene, value) in [0., 1., 3., 2., 3., 3., -1., -6., -8., -2.]
            .into_iter()
            .enumerate()
        {
            ranked.add(
                2,
                Term {
                    detail: (),
                    gene,
                    position: 0,
                    value,
                },
            );
        }
        let [negative, positive] = ranked.best;
        assert_eq!(
            positive
                .into_sorted_vec()
                .iter()
                .map(|x| x.gene)
                .collect::<Vec<_>>(),
            [2, 4]
        );
        assert_eq!(
            negative
                .into_sorted_vec()
                .iter()
                .map(|x| x.value)
                .collect::<Vec<_>>(),
            [-8., -6.]
        );
        assert_eq!(ranked.totals, [-17., 12.]);
        assert_eq!(ranked.omitted, [-3., 6.]);
    }

    #[test]
    fn opposing_sites_cancel_before_og_ranking() {
        let mut v = Values::new(
            Options {
                og: 1,
                site: 1,
                cv: false,
            },
            1,
        );
        v.site(0, 0, 1, 12.);
        v.site(0, 0, 2, -12.);
        v.finish_og(0);
        v.site(0, 1, 3, 0.5);
        v.finish_og(1);
        let r = &v.rows[0];
        assert_eq!(r.og.totals, [0., 0.5]);
        assert_eq!(r.site.totals, [-12., 12.5]);
        assert_eq!(r.og.best[1].peek().unwrap().gene, 1);
        assert_eq!(r.site.best[1].peek().unwrap().position, 1);
        assert_eq!(r.site.best[0].peek().unwrap().position, 2);
        assert_eq!(r.site.omitted, [0., 0.5]);
    }
}
