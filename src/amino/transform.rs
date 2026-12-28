//! Fold-specific transforms. One scan of the packed OG supplies every
//! training set. Only a single site's block summaries are live at a time.
use super::Compositions;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SiteFilter {
    pub min_sample_fraction: f64,
    pub min_residue_states: u32,
}
impl Default for SiteFilter {
    fn default() -> Self {
        Self {
            min_sample_fraction: 0.8,
            min_residue_states: 2,
        }
    }
}
impl SiteFilter {
    pub(super) fn validate(self) -> Result<()> {
        ensure!(
            self.min_sample_fraction > 0. && self.min_sample_fraction <= 1.,
            "min_sample_fraction must be in (0, 1]"
        );
        ensure!(
            (2..=20).contains(&self.min_residue_states),
            "min_residue_states must be in 2..=20"
        );
        Ok(())
    }
    pub(super) fn required(self, n: usize) -> usize {
        (self.min_sample_fraction * n as f64).ceil() as usize
    }
}

/// Alignment position is zero-based. Frequencies are in ALPHABET order.
/// States seen only in held-out rows never become features.
#[derive(Debug, Clone)]
pub struct Site {
    pub position: usize,
    pub observed: usize,
    pub known: u32,
    pub means: [f64; 20],
}

impl Site {
    pub fn residues(&self) -> impl Iterator<Item = usize> + use<> {
        let mut mask = self.known;
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let a = mask.trailing_zeros();
            mask &= mask - 1;
            Some(a as usize)
        })
    }

    /// Input is one composition from Compositions::visit, or an empty slice
    /// for a missing call. Never renormalize the supported part of a mixture.
    pub fn center(&self, call: &[(u8, f64)]) -> Centered {
        let mut out = Centered::default();
        for &(a, v) in call {
            if self.known & (1 << a) != 0 {
                out.values[a as usize] = v;
                out.known_mass += v;
            } else {
                out.has_novel = true;
            }
        }
        if out.known_mass > 0. {
            for a in self.residues() {
                out.values[a] -= out.known_mass * self.means[a];
            }
        }
        out
    }
}

#[derive(Default)]
pub struct Centered {
    pub values: [f64; 20],
    pub known_mass: f64,
    pub has_novel: bool,
}

#[derive(Default, Clone, Debug)]
pub struct Summary {
    pub callable_sites: u64,
    pub retained_sites: u64,
    pub features: u64,
    pub validation_observed: u64,
    pub validation_partial: u64,
    pub validation_novel_only: u64,
    pub validation_sum_squares: f64,
}
impl Summary {
    pub(super) fn add(&mut self, r: &Self) {
        self.callable_sites += r.callable_sites;
        self.retained_sites += r.retained_sites;
        self.features += r.features;
        self.validation_observed += r.validation_observed;
        self.validation_partial += r.validation_partial;
        self.validation_novel_only += r.validation_novel_only;
        self.validation_sum_squares += r.validation_sum_squares;
    }
}

/// Indices into the disjoint row groups supplied to BlockPlan::new.
/// Leave validation empty for refitting or a training-only pass.
#[derive(Clone)]
pub struct Partition {
    pub training: Vec<usize>,
    pub validation: Vec<usize>,
}
struct Fit {
    groups: Vec<usize>,
    samples: usize,
    required: usize,
    folds: Vec<usize>,
}
struct Holdout {
    groups: Vec<usize>,
    samples: usize,
    fit: usize,
}
#[derive(Clone, Copy)]
struct Member {
    group: usize,
    train: bool,
    validate: bool,
}

pub struct BlockPlan {
    filter: SiteFilter,
    members: Vec<Option<Member>>,
    group_count: usize,
    fits: Vec<Fit>,
    holdouts: Vec<Holdout>,
    min_required: usize,
}

#[derive(Default, Clone)]
pub(super) struct Block {
    n: usize,
    known: u32,
    sums: [f64; 20],
}
impl Block {
    pub(super) fn push(&mut self, call: &[(u8, f64)]) {
        self.n += 1;
        for &(a, v) in call {
            self.known |= 1 << a;
            self.sums[a as usize] += v;
        }
    }
}

// Validation rows are the same for all conditions. Keep their compositions
// once for the current site, independently of training eligibility.
#[derive(Default)]
struct Calls {
    touched: bool,
    values: Vec<(u8, f64)>,
    ends: Vec<usize>,
}
impl Calls {
    fn reset(&mut self) {
        self.touched = false;
        self.values.clear();
        self.ends.clear();
    }
    fn evaluate(&self, site: &Site, result: &mut Summary) {
        let mut start = 0;
        for &end in &self.ends {
            let centered = site.center(&self.values[start..end]);
            start = end;
            result.validation_observed += 1;
            if centered.known_mass == 0. {
                result.validation_novel_only += 1;
            } else {
                result.validation_partial += u64::from(centered.has_novel);
                result.validation_sum_squares += site
                    .residues()
                    .map(|a| centered.values[a].powi(2))
                    .sum::<f64>();
            }
        }
    }
}

impl BlockPlan {
    /// Each group contains sample indices in the Store's full row order.
    /// Eligibility is applied only to training. Unassigned rows are ignored.
    pub fn new(
        groups: &[Vec<usize>],
        eligible: &[bool],
        partitions: &[Partition],
        filter: SiteFilter,
    ) -> Result<Self> {
        filter.validate()?;
        ensure!(!partitions.is_empty(), "no amino-acid partitions");
        let mut members = vec![None; eligible.len()];
        let mut sizes = vec![0; groups.len()];
        for (g, rows) in groups.iter().enumerate() {
            for &i in rows {
                ensure!(
                    i < eligible.len() && members[i].is_none(),
                    "invalid or duplicated sample index"
                );
                members[i] = Some(Member {
                    group: g,
                    train: eligible[i],
                    validate: false,
                });
                sizes[g] += usize::from(eligible[i]);
            }
        }
        let mut train = vec![false; groups.len()];
        let mut validate = vec![false; groups.len()];
        let mut fits: Vec<Fit> = vec![];
        let mut holdouts = vec![];
        let mut ids = BTreeMap::new();
        for (index, p) in partitions.iter().enumerate() {
            ensure!(!p.training.is_empty(), "empty training partition");
            let mut seen = HashSet::new();
            for &g in p.training.iter().chain(&p.validation) {
                ensure!(
                    g < groups.len() && !groups[g].is_empty() && seen.insert(g),
                    "unknown, empty or overlapping group"
                );
            }
            let mut key = p.training.clone();
            key.sort_unstable();
            for &g in &key {
                ensure!(sizes[g] > 0, "no eligible members in training group {g}");
                train[g] = true;
            }
            for &g in &p.validation {
                validate[g] = true;
            }
            let id = *ids.entry(key.clone()).or_insert_with(|| {
                let samples = key.iter().map(|&g| sizes[g]).sum();
                fits.push(Fit {
                    groups: key,
                    samples,
                    required: filter.required(samples),
                    folds: vec![],
                });
                fits.len() - 1
            });
            fits[id].folds.push(index);
            holdouts.push(Holdout {
                samples: p.validation.iter().map(|&g| groups[g].len()).sum(),
                groups: p.validation.clone(),
                fit: id,
            });
        }
        for m in members.iter_mut().flatten() {
            m.train &= train[m.group];
            m.validate = validate[m.group];
        }
        let min_required = fits.iter().map(|f| f.required).min().unwrap();
        Ok(Self {
            filter,
            members,
            group_count: groups.len(),
            fits,
            holdouts,
            min_required,
        })
    }
    pub fn fit_count(&self) -> usize {
        self.fits.len()
    }
    pub fn fit_id(&self, fold: usize) -> usize {
        self.holdouts[fold].fit
    }
    pub fn training_size(&self, fold: usize) -> usize {
        self.fits[self.fit_id(fold)].samples
    }
    pub fn validation_size(&self, fold: usize) -> usize {
        self.holdouts[fold].samples
    }

    /// Visit each retained site once per distinct training set. Summaries
    /// follow the original partition order, including repeated training sets.
    pub fn scan(
        &self,
        x: &Compositions,
        mut visit: impl FnMut(usize, &Site) -> Result<()>,
    ) -> Result<Vec<Summary>> {
        let mut out = Self::scan_conditions(&[self], x, |_, fit, site| visit(fit, site))?;
        Ok(out.pop().unwrap())
    }

    /// Decode once for conditions with a shared group assignment. Only
    /// the training membership and the resulting transforms can differ.
    pub(super) fn scan_conditions(
        plans: &[&Self],
        x: &Compositions,
        mut visit: impl FnMut(usize, usize, &Site) -> Result<()>,
    ) -> Result<Vec<Vec<Summary>>> {
        let base = plans[0];
        ensure!(
            x.rows == base.members.len(),
            "sample axis does not match plan"
        );
        for p in &plans[1..] {
            ensure!(
                p.group_count == base.group_count
                    && p.members.len() == x.rows
                    && p.members
                        .iter()
                        .zip(&base.members)
                        .all(|(a, b)| a.map(|m| (m.group, m.validate))
                            == b.map(|m| (m.group, m.validate))),
                "conditions must share the same group assignment"
            );
        }
        let mut out: Vec<_> = plans
            .iter()
            .map(|p| vec![Summary::default(); p.holdouts.len()])
            .collect();
        let mut blocks: Vec<Vec<_>> = plans
            .iter()
            .map(|_| (0..base.group_count).map(|_| Block::default()).collect())
            .collect();
        let mut calls: Vec<_> = (0..base.group_count).map(|_| Calls::default()).collect();
        let mut touched: Vec<usize> = Vec::with_capacity(base.group_count);
        let mut counts = vec![0; plans.len()];
        let mut current = 0;
        let mut flush =
            |j, blocks: &[Vec<Block>], calls: &[Calls], counts: &[usize]| -> Result<()> {
                for (k, plan) in plans.iter().enumerate() {
                    if counts[k] >= plan.min_required {
                        plan.finish(j, &blocks[k], calls, &mut out[k], &mut |id, site| {
                            visit(k, id, site)
                        })?;
                    }
                }
                Ok(())
            };
        x.try_visit(|j, i, values| {
            let Some(m) = base.members[i] else {
                return Ok(());
            };
            if j != current {
                flush(current, &blocks, &calls, &counts)?;
                for g in touched.drain(..) {
                    for arm in &mut blocks {
                        arm[g] = Block::default();
                    }
                    calls[g].reset();
                }
                counts.fill(0);
                current = j;
            }
            let c = &mut calls[m.group];
            if !c.touched {
                touched.push(m.group);
                c.touched = true;
            }
            for (k, plan) in plans.iter().enumerate() {
                if plan.members[i].unwrap().train {
                    blocks[k][m.group].push(values);
                    counts[k] += 1;
                }
            }
            if m.validate {
                c.values.extend_from_slice(values);
                c.ends.push(c.values.len());
            }
            Ok(())
        })?;
        flush(current, &blocks, &calls, &counts)?;
        Ok(out)
    }

    /// A training design has a single partition, with no validation
    /// membership in the statistics used to retain or center a site.
    pub(super) fn training_site(&self, position: usize, blocks: &[Block]) -> Option<Site> {
        debug_assert_eq!(self.fits.len(), 1);
        let fit = &self.fits[0];
        let (n, known) = fit.support(blocks)?;
        (known.count_ones() >= self.filter.min_residue_states)
            .then(|| fit.site(position, n, known, blocks))
    }

    fn finish(
        &self,
        position: usize,
        blocks: &[Block],
        calls: &[Calls],
        out: &mut [Summary],
        visit: &mut impl FnMut(usize, &Site) -> Result<()>,
    ) -> Result<()> {
        for (id, fit) in self.fits.iter().enumerate() {
            let Some((observed, known)) = fit.support(blocks) else {
                continue;
            };
            for &i in &fit.folds {
                out[i].callable_sites += 1;
            }
            if known.count_ones() < self.filter.min_residue_states {
                continue;
            }
            let site = fit.site(position, observed, known, blocks);
            visit(id, &site)?;
            for &i in &fit.folds {
                let stats = &mut out[i];
                stats.retained_sites += 1;
                stats.features += u64::from(known.count_ones());
                for &g in &self.holdouts[i].groups {
                    calls[g].evaluate(&site, stats);
                }
            }
        }
        Ok(())
    }
}

impl Fit {
    fn support(&self, blocks: &[Block]) -> Option<(usize, u32)> {
        let mut observed = 0;
        let mut known = 0;
        for &g in &self.groups {
            observed += blocks[g].n;
            known |= blocks[g].known;
        }
        (observed >= self.required).then_some((observed, known))
    }

    fn site(&self, position: usize, observed: usize, known: u32, blocks: &[Block]) -> Site {
        // Never subtract an excluded group from the total. Even a rare
        // residue below machine epsilon in the total retains its support.
        let mut site = Site {
            position,
            observed,
            known,
            means: [0.; 20],
        };
        for &g in &self.groups {
            let b = &blocks[g];
            let mut bits = b.known;
            while bits != 0 {
                let a = bits.trailing_zeros() as usize;
                site.means[a] += b.sums[a];
                bits &= bits - 1;
            }
        }
        for v in &mut site.means {
            *v /= observed as f64;
        }
        site
    }
}
