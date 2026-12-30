//! Training-only multipliers shared by Gram and column solvers.
use super::{AminoDesign, NO_SINGLE, Segment};
use crate::amino::contrast::{Contrast, Cross, paired_blocks};
use crate::matrix::Design;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::Deserialize;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize, serde::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Weighting {
    None,
    #[default]
    SiteCross,
}

impl crate::config::DefaultPenalty for Weighting {
    fn default_regularization() -> crate::config::Regularization {
        crate::config::Regularization::Lasso
    }
}

impl Weighting {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SiteCross => "site_cross",
        }
    }
}

impl Segment {
    fn scale_sites(
        &mut self,
        membership: &[usize],
        labels: &[bool],
        weights: &[f64],
        mass: f64,
        training_pairs: Option<usize>,
    ) -> f64 {
        let scores = std::mem::take(&mut self.cross_scores);
        let mut groups = if training_pairs.is_some() && scores.is_empty() {
            vec![Contrast::default(); membership[labels.len() - 1] + 1]
        } else {
            vec![]
        };
        self.norms.resize(self.sites.len(), 0.);
        let mut weighted = 0.;
        for (k, codes) in self.codes.chunks_exact(labels.len()).enumerate() {
            if training_pairs.is_some() && scores.get(k) == Some(&0.) {
                self.sites[k].scale = 0.;
                self.norms[k] = 0.;
                continue;
            }
            let site = &self.sites[k];
            let mut mean = [0.; 20];
            let mut single = [0.; 20];
            for (a, &v) in site.residues().zip(&self.means[site.first..]) {
                mean[a] = v;
            }
            for a in site.residues() {
                single[a] = site
                    .residues()
                    .map(|b| (f64::from(a == b) - mean[b]).powi(2))
                    .sum();
            }
            groups.fill(Contrast::default());
            let mut energy = 0.;
            for (i, &code) in codes.iter().enumerate() {
                if code == NO_SINGLE {
                    continue;
                }
                if !groups.is_empty() {
                    let c = labels[i] as usize;
                    let g = &mut groups[membership[i]];
                    g.count[c] += 1;
                    g.sums[c][code as usize] += 1.;
                }
                energy += weights[i] * single[code as usize];
            }
            self.mixtures(k, |i, call| {
                let c = labels[i] as usize;
                let mut group = groups.get_mut(membership[i]);
                if let Some(g) = &mut group {
                    g.count[c] += 1;
                }
                let mut row = [0.; 20];
                let mut known = 0.;
                for &(a, f) in call {
                    if let Some(g) = &mut group {
                        g.sums[c][a as usize] += f;
                    }
                    row[a as usize] = f;
                    known += f;
                }
                energy += weights[i]
                    * site
                        .residues()
                        .map(|a| (row[a] - known * mean[a]).powi(2))
                        .sum::<f64>();
            });
            let u = match (training_pairs, scores.get(k)) {
                (None, _) => 1.,
                (Some(_), Some(&u)) => u,
                (Some(pairs), None) => {
                    let mut cross = Cross::default();
                    for g in &groups {
                        if g.paired() {
                            cross.begin_group();
                            for a in site.residues() {
                                cross.add(a, g.difference(a));
                            }
                        }
                    }
                    cross.score(pairs)
                }
            };
            self.sites[k].scale = u.sqrt();
            self.norms[k] = (energy / mass).sqrt();
            weighted += u * (energy / mass);
        }
        weighted
    }
}

impl AminoDesign<'_> {
    /// Replace, never compound, the site multipliers. Rows follow sample_rows().
    /// Both methods use a single training RMS divisor, also used on validation.
    pub fn set_weighting(
        &mut self,
        method: Weighting,
        labels: &[bool],
        weights: &[f64],
    ) -> Result<()> {
        let mass = weights.iter().sum::<f64>();
        ensure!(
            self.rows() > 0
                && self.rows() == labels.len()
                && self.rows() == weights.len()
                && weights.iter().all(|&w| w > 0.)
                && mass.is_finite(),
            "invalid site weighting inputs"
        );
        let training_pairs = if method == Weighting::SiteCross {
            let pairs = paired_blocks(
                self.membership[labels.len() - 1] + 1,
                &self.membership,
                labels,
            )
            .into_iter()
            .filter(|p| *p)
            .count();
            ensure!(
                pairs > 0,
                "cross weighting requires a training group containing both states"
            );
            Some(pairs)
        } else {
            None
        };
        // Tie the norm to its own weights even if a library caller later
        // fits the same transformed matrix with different observation weights.
        self.norm_weights = weights.iter().map(|w| w / mass).collect();
        let energy: Vec<_> = self
            .segments
            .par_iter_mut()
            .map(|s| s.scale_sites(&self.membership, labels, weights, mass, training_pairs))
            .collect();
        let total = energy.iter().sum::<f64>();
        ensure!(total.is_finite(), "nonfinite weighted training norm");
        let rms = if total > 0. { total.sqrt() } else { 1. };
        for s in &mut self.segments {
            s.modal = Default::default();
            s.zero_columns = 0;
            for site in &mut s.sites {
                site.scale /= rms;
                if site.scale == 0. {
                    s.zero_columns += site.mask.count_ones() as usize;
                }
            }
        }
        Ok(())
    }
}
