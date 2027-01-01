//! Grouped preprocessing and validation diagnostics for prepare-aa.
use super::{
    ALPHABET, Config, Store,
    transform::{BlockPlan, Partition, Summary},
};
use crate::{
    data,
    output::Reports,
    pipeline::write_plan,
    split::{self, Coordinate, Fold},
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::Write,
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Condition {
    name: String,
    training_subset_col: Option<String>,
}

pub(super) struct Plans {
    folds: Vec<Fold>,
    coords: Vec<Coordinate>,
    conditions: Vec<(String, BlockPlan)>,
}

type Means<'a> = csv::Writer<&'a mut dyn Write>;
impl Plans {
    pub fn new(config: &Config, store: &Store) -> Result<Option<Self>> {
        let Some(strategy) = &config.split else {
            return Ok(None);
        };
        let meta = config.dataset.metadata.labeled()?;
        let all = [Condition {
            name: "all".into(),
            training_subset_col: None,
        }];
        let arms = config.conditions.as_deref().unwrap_or(&all);
        let mut names = HashSet::new();
        ensure!(
            !arms.is_empty()
                && arms
                    .iter()
                    .all(|a| !a.name.trim().is_empty() && names.insert(&a.name)),
            "expected distinct, nonempty conditions"
        );
        let mut base = split::plan(strategy)?;
        let (samples, _) = data::labeled_rows(
            &meta,
            arms.iter().map(|a| a.training_subset_col.as_deref()),
            &base,
            false,
        )?;
        if base.is_empty() {
            base = split::outer(strategy, &samples)?;
        }
        let (folds, coords) = split::expand(base, &config.study)?;
        let rows = split::group_rows(&samples, &folds)?;
        let mapped = store.map_samples(&samples)?;
        let groups: Vec<Vec<_>> = rows
            .values()
            .map(|members| members.iter().map(|&i| mapped[i]).collect())
            .collect();
        let index: BTreeMap<_, _> = rows.keys().enumerate().map(|(i, g)| (g, i)).collect();
        let partitions: Vec<_> = folds
            .iter()
            .map(|f| Partition {
                training: f.training.iter().map(|g| index[g]).collect(),
                validation: f.validation.iter().map(|g| index[g]).collect(),
            })
            .collect();
        let mut conditions = vec![];
        for (j, a) in arms.iter().enumerate() {
            let mut eligible = vec![false; store.samples.len()];
            for (&i, s) in mapped.iter().zip(&samples) {
                eligible[i] = s.eligible[j];
            }
            let plan = BlockPlan::new(
                &groups,
                &eligible,
                &partitions,
                config.preprocess.site_filter,
            )
            .with_context(|| format!("condition {}", a.name))?;
            conditions.push((a.name.clone(), plan));
        }
        Ok(Some(Self {
            folds,
            coords,
            conditions,
        }))
    }

    fn one_og(
        &self,
        store: &Store,
        index: usize,
        mut output: Option<&mut Means<'_>>,
    ) -> Result<Vec<Vec<Summary>>> {
        let og = &store.profiles[index].orthogroup;
        let x = store.read(index)?;
        let plans = self.conditions.iter().map(|(_, p)| p).collect::<Vec<_>>();
        BlockPlan::scan_conditions(&plans, &x, |k, fit, site| {
            if let Some(w) = output.as_mut() {
                for a in site.residues() {
                    w.serialize((
                        &self.conditions[k].0,
                        fit + 1,
                        og,
                        site.position + 1,
                        ALPHABET[a] as char,
                        site.observed,
                        site.means[a],
                    ))?;
                }
            }
            Ok(())
        })
    }

    pub fn run<C>(&self, store: &Store, config: &Config<C>, out: Reports<'_>) -> Result<()> {
        let start = Instant::now();
        write_plan(out, &self.folds, &self.coords)?;
        let mut totals = vec![vec![Summary::default(); self.folds.len()]; self.conditions.len()];
        let mut merge = |part: Vec<Vec<Summary>>| {
            for (dest, src) in totals.iter_mut().zip(part) {
                for (a, b) in dest.iter_mut().zip(src) {
                    a.add(&b);
                }
            }
        };
        let n = store.profiles.len();
        if config.write_site_means {
            // This optional audit can be very large. Stream it in deterministic
            // OG order, including for a many-fold study.
            let mut write_means = |stream: &mut dyn Write| -> Result<()> {
                let mut w = csv::WriterBuilder::new()
                    .delimiter(b'\t')
                    .from_writer(stream);
                w.write_record([
                    "condition",
                    "fit_id",
                    "orthogroup",
                    "alignment_pos_1based",
                    "residue",
                    "observed_samples",
                    "training_mean",
                ])?;
                for i in 0..n {
                    merge(self.one_og(store, i, Some(&mut w))?);
                }
                w.flush()?;
                Ok(())
            };
            if out.compression == crate::config::OutputCompression::Zstd {
                write_means(&mut out.stream("amino_acid_site_means.tsv")?)?;
            } else {
                let mut gzip = GzEncoder::new(
                    File::create(out.path.join("amino_acid_site_means.tsv.gz"))?,
                    Compression::fast(),
                );
                write_means(&mut gzip)?;
                gzip.finish()?;
            }
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(config.threads)
                .build()?;
            // Keep only a bounded batch of OGs and merge in input order.
            let bytes_per_og = self.folds.len() * self.conditions.len() * size_of::<Summary>();
            let batch_size =
                (32 * 1024 * 1024 / bytes_per_og).clamp(config.threads, 32 * config.threads);
            for begin in (0..n).step_by(batch_size) {
                let end = n.min(begin + batch_size);
                let batch = pool.install(|| {
                    (begin..end)
                        .into_par_iter()
                        .map(|i| self.one_og(store, i, None))
                        .collect::<Result<Vec<_>>>()
                })?;
                for part in batch {
                    merge(part);
                }
            }
        }
        let mut w = out.writer("amino_acid_folds.tsv")?;
        w.write_record([
            "condition",
            "fold_id",
            "fit_id",
            "training_samples",
            "validation_samples",
            "callable_sites",
            "retained_sites",
            "features",
            "validation_missing",
            "validation_novel_only",
            "validation_partial",
            "validation_fully_known",
            "validation_sum_squares",
        ])?;
        for ((name, plan), stats) in self.conditions.iter().zip(totals) {
            for (i, s) in stats.iter().enumerate() {
                let cells = s.retained_sites * plan.validation_size(i) as u64;
                w.serialize((
                    name,
                    &self.folds[i].id,
                    plan.fit_id(i) + 1,
                    plan.training_size(i),
                    plan.validation_size(i),
                    s.callable_sites,
                    s.retained_sites,
                    s.features,
                    cells - s.validation_observed,
                    s.validation_novel_only,
                    s.validation_partial,
                    s.validation_observed - s.validation_novel_only - s.validation_partial,
                    s.validation_sum_squares,
                ))?;
            }
        }
        w.flush()?;
        let mut timing = out.writer("amino_acid_fold_timing.tsv")?;
        timing.write_record([
            "seconds",
            "conditions",
            "folds_per_condition",
            "distinct_fits",
        ])?;
        timing.serialize((
            start.elapsed().as_secs_f64(),
            self.conditions.len(),
            self.folds.len(),
            self.conditions
                .iter()
                .map(|(_, p)| p.fit_count())
                .sum::<usize>(),
        ))?;
        timing.flush()?;
        Ok(())
    }
}
