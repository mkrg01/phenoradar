//! Stream gradient pairs in feature order, with one bound per alignment site.
use super::{AminoDesign, NO_SINGLE, Segment};
use crate::matrix::{ColumnDesign, Design, GradientScan, ResidualChange};
use rayon::prelude::*;
use std::borrow::Cow;

type Pair = (usize, f64, f64);
type Bins = [[f64; 2]; 21];

#[derive(Clone, Copy)]
struct Screen<'a> {
    change: ResidualChange,
    range: Option<RangeBound>,
    cutoff: f64,
    working: &'a [usize],
}

// For a site of scale s, each residue column divided by s belongs to
// [-mu, 1-mu], including zero. Its absolute dot product with d is at most
// s times the larger of the positive and negative masses of d.
// Choose c minimizing ||r - c old||_1 and bound both r and the balanced dual.
#[derive(Clone, Copy)]
struct RangeBound {
    factor: f64,
    distance: f64,
    slack: f64,
}
impl RangeBound {
    fn new(old: &[f64], r: &[f64], dual: &[f64]) -> Option<Self> {
        if old.len() != r.len() {
            return None;
        }
        // A weighted median of r_i / old_i with weights |old_i|.
        // Rows with old_i = 0 contribute a constant to the L1 distance.
        let mut ratios: Vec<_> = old
            .iter()
            .zip(r)
            .filter(|(o, _)| **o != 0.)
            .map(|(&o, &y)| (y / o, o.abs()))
            .filter(|p| p.0.is_finite())
            .collect();
        ratios.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let half = ratios.iter().map(|p| p.1).sum::<f64>() * 0.5;
        let mut sum = 0.;
        let (c, _) = ratios.into_iter().find(|&(_, weight)| {
            sum += weight;
            sum >= half
        })?;
        let variation = |v: &[f64]| {
            let (mut pos, mut neg) = (0_f64, 0_f64);
            for (&x, &y) in old.iter().zip(v) {
                let d = y - c * x;
                pos += d.max(0.);
                neg += (-d).max(0.);
            }
            pos.max(neg)
        };
        let distance = variation(r).max(variation(dual));
        distance.is_finite().then_some(Self {
            factor: c.abs(),
            distance,
            slack: 128. * f64::EPSILON * (r.len() + 1) as f64,
        })
    }
    fn upper(self, previous: f64, scale: f64) -> f64 {
        let u = self.factor * previous + self.distance * scale;
        u + self.slack * (u + (1. + self.factor) * scale)
    }
}

// For large folds keep only departures from the modal single residue.
// NO_SINGLE is a departure too: missing and mixed rows must be removed
// before adding the exact mixture contributions.
#[derive(Default)]
pub(super) struct Modal {
    spans: Vec<(u32, u32, u8)>,
    exceptions: Vec<u32>,
}
impl Modal {
    pub(super) fn bytes(&self) -> usize {
        use crate::selection::cache::allocation;
        allocation(&self.spans) + allocation(&self.exceptions)
    }
    fn record(&mut self, k: usize, codes: &[u8], major: u8) {
        let start = self.exceptions.len();
        for (i, &c) in codes.iter().enumerate() {
            if c != major {
                self.exceptions.push((i as u32) << 5 | c as u32);
            }
        }
        // Mixed and missing calls are both exceptions. Verify the exact
        // 80% single-call threshold against all training rows.
        let end = self.exceptions.len();
        if end - start <= codes.len() / 5 {
            self.spans[k] = (start as u32, end as u32, major);
        } else {
            self.exceptions.truncate(start);
        }
    }

    fn bins(&self, k: usize, r: &[f64], dual: &[f64], totals: [f64; 2]) -> Option<Bins> {
        let &(start, end, major) = self.spans.get(k)?;
        if major == NO_SINGLE {
            return None;
        }
        let mut bins = [[0.; 2]; 21];
        let mut except = [0.; 2];
        for &op in &self.exceptions[start as usize..end as usize] {
            let i = (op >> 5) as usize;
            let bin = &mut bins[(op & 31) as usize];
            bin[0] += r[i];
            bin[1] += dual[i];
            except[0] += r[i];
            except[1] += dual[i];
        }
        bins[major as usize] = [totals[0] - except[0], totals[1] - except[1]];
        Some(bins)
    }
}

impl Segment {
    fn prepare_sparse(&mut self, weights: &[f64], plain: bool) {
        let n = weights.len();
        // Five bits encode a residue, the rest encode a row. Skip the
        // optional index if a segment might overflow its 32-bit offsets.
        let large =
            n >= 512 && n <= (u32::MAX >> 5) as usize && u32::try_from(self.codes.len()).is_ok();
        if plain {
            self.norms.resize(self.sites.len(), 0.);
        }
        if large {
            self.modal.spans.resize(self.sites.len(), (0, 0, NO_SINGLE));
        }
        if !plain && !large {
            return;
        }
        for (k, codes) in self.codes.chunks_exact(n).enumerate() {
            let site = &self.sites[k];
            if site.scale == 0. {
                continue;
            }
            let mut counts = [0u32; 21];
            if plain {
                let mut freq = [0.; 21];
                for (&c, &w) in codes.iter().zip(weights) {
                    freq[c as usize] += w;
                    if large {
                        counts[c as usize] += 1;
                    }
                }
                self.mixtures(k, |i, call| {
                    for &(a, v) in call {
                        freq[a as usize] += weights[i] * v;
                    }
                });
                // By convexity (f - m μ)² ≤ f(1-μ)² + (1-f)μ²
                // for 0 ≤ f ≤ m ≤ 1. Bound all residues of this site.
                let mut bound = 0_f64;
                for (a, &mu) in site.residues().zip(&self.means[site.first..]) {
                    let f = freq[a];
                    bound = bound.max(f * (1. - mu).powi(2) + (1. - f) * mu * mu);
                }
                let slack = 64. * f64::EPSILON * (n as f64 + 21.);
                self.norms[k] = (bound + slack).sqrt();
            }
            if !large {
                continue;
            }
            let major = if plain {
                // Counts were collected along with the screening bound.
                site.residues().find(|&a| counts[a] as usize >= n - n / 5)
            } else {
                // A residue present alone in >=80% of rows must have mean
                // frequency >=0.8 among observed calls. The converse need
                // not hold, so the mean only nominates a candidate.
                site.residues()
                    .zip(&self.means[site.first..])
                    .find_map(|(a, &mu)| (mu >= 0.8).then_some(a))
            };
            if let Some(a) = major {
                self.modal.record(k, codes, a as u8);
            }
        }
    }

    // Scatter single calls for four independent sites at once. Preserve the
    // original sample order within each site, including the mixture pass.
    fn scatter<const N: usize>(&self, keys: [usize; N], r: &[f64], dual: &[f64]) -> [Bins; N] {
        let n = r.len();
        let codes = keys.map(|k| &self.codes[k * n..(k + 1) * n]);
        let mut bins = [[[0.; 2]; 21]; N];
        for (i, (&a, &b)) in r.iter().zip(dual).enumerate() {
            for d in 0..N {
                let bin = &mut bins[d][codes[d][i] as usize];
                bin[0] += a;
                bin[1] += b;
            }
        }
        bins
    }

    fn gradients(
        &self,
        k: usize,
        mut bins: Bins,
        r: &[f64],
        dual: &[f64],
        values: &mut Vec<Pair>,
        cutoff: f64,
    ) -> f64 {
        let site = &self.sites[k];
        self.mixtures(k, |i, call| {
            for &(a, v) in call {
                let bin = &mut bins[a as usize];
                bin[0] += v * r[i];
                bin[1] += v * dual[i];
            }
        });
        let mut mass = [0.; 2];
        for a in site.residues() {
            mass[0] += bins[a][0];
            mass[1] += bins[a][1];
        }
        let mut peak = 0_f64;
        for (j, (a, &mu)) in site.residues().zip(&self.means[site.first..]).enumerate() {
            let g = (bins[a][0] - mu * mass[0]) * site.scale;
            let h = (bins[a][1] - mu * mass[1]) * site.scale;
            // The cutoff covers both the current and announced next L1
            // penalties. Working sites always pass zero here.
            if !(g.abs() < cutoff && h.abs() < cutoff) {
                values.push((self.first + site.first + j, g, h));
            }
            peak = peak.max(g.abs());
        }
        peak
    }

    fn scan(
        &self,
        r: &[f64],
        dual: &[f64],
        screen: Option<Screen<'_>>,
        bounds: &mut Vec<f64>,
    ) -> (Vec<Pair>, usize) {
        let mut values = Vec::new();
        // Preserve the exact summation order at the intercept-only scan.
        // Even a last-bit change to λ_max would rescale the entire path.
        let modal = !self.modal.spans.is_empty() && screen.is_some_and(|s| s.cutoff > 0.);
        let totals = if !modal {
            [0.; 2]
        } else {
            [r.iter().sum(), dual.iter().sum()]
        };
        let mut work = screen.map_or(&[][..], |s| s.working);
        work = &work[work.partition_point(|&j| j < self.first)..];
        if screen.is_some() {
            bounds.resize(self.sites.len(), 0.);
        }
        let mut batch = [0; 4];
        let mut cuts = [0.; 4];
        let mut count = 0;
        for (k, site) in self.sites.iter().enumerate() {
            if site.scale == 0. {
                continue;
            }
            cuts[count] = 0.;
            if let Some(s) = screen {
                let j = self.first + site.first;
                while work.first().is_some_and(|&v| v < j) {
                    work = &work[1..];
                }
                let end = j + site.mask.count_ones() as usize;
                if work.first().is_none_or(|&v| v >= end) {
                    cuts[count] = s.cutoff;
                    let norm = self.norms.get(k).copied().unwrap_or(1.) * site.scale;
                    let mut upper = s.change.upper(bounds[k], norm, site.scale);
                    if let Some(range) = s.range {
                        upper = upper.min(range.upper(bounds[k], site.scale));
                    }
                    if upper < s.cutoff {
                        bounds[k] = upper;
                        continue;
                    }
                }
            }
            if modal && let Some(bins) = self.modal.bins(k, r, dual, totals) {
                let peak = self.gradients(k, bins, r, dual, &mut values, cuts[count]);
                if screen.is_some() {
                    bounds[k] = peak;
                }
                continue;
            }
            batch[count] = k;
            count += 1;
            if count == 4 {
                for ((key, bins), cut) in batch
                    .into_iter()
                    .zip(self.scatter(batch, r, dual))
                    .zip(cuts)
                {
                    let peak = self.gradients(key, bins, r, dual, &mut values, cut);
                    if screen.is_some() {
                        bounds[key] = peak;
                    }
                }
                count = 0;
            }
        }
        for (&key, cut) in batch[..count].iter().zip(cuts) {
            let [bins] = self.scatter([key], r, dual);
            let peak = self.gradients(key, bins, r, dual, &mut values, cut);
            if screen.is_some() {
                bounds[key] = peak;
            }
        }
        // Dense sites are batched in fours, modal sites are emitted immediately.
        if modal {
            values.sort_unstable_by_key(|v| v.0);
        }
        let omitted = self.means.len() - values.len();
        (values, omitted)
    }
}

impl AminoDesign<'_> {
    pub(crate) fn prepare_sparse(&mut self, weights: &[f64], plain: bool) {
        if plain {
            let mass = weights.iter().sum::<f64>();
            self.norm_weights = weights.iter().map(|w| w / mass).collect();
        }
        self.segments
            .par_iter_mut()
            .for_each(|s| s.prepare_sparse(&self.norm_weights, plain));
    }

    fn stream(
        &self,
        r: &[f64],
        dual: &[f64],
        screen: Option<Screen<'_>>,
        bounds: &mut Vec<Vec<f64>>,
        lasso_cutoff: Option<&std::cell::Cell<f64>>,
        mut emit: impl FnMut(usize, f64, f64),
    ) -> usize {
        assert_eq!(r.len(), self.rows());
        assert_eq!(dual.len(), self.rows());
        bounds.resize_with(self.segments.len(), Vec::new);
        let mut omitted = 0;
        let threads = rayon::current_num_threads();
        let width = if threads == 1 {
            1
        } else {
            (threads * 64).min(512)
        };
        for (segs, history) in self.segments.chunks(width).zip(bounds.chunks_mut(width)) {
            let screen = screen.map(|mut s| {
                if let Some(cutoff) = lasso_cutoff {
                    s.cutoff = cutoff.get();
                }
                s
            });
            let parts: Vec<_> = segs
                .par_iter()
                .zip(history.par_iter_mut())
                .map(|(seg, caps)| seg.scan(r, dual, screen, caps))
                .collect();
            for (values, skipped) in parts {
                omitted += skipped;
                for (j, g, h) in values {
                    emit(j, g, h);
                }
            }
        }
        omitted
    }
}

impl ColumnDesign for AminoDesign<'_> {
    const COMPACT_DUAL: bool = true;

    fn column(&self, j: usize) -> Cow<'_, [f64]> {
        let (s, local) = self.locate(j);
        let mut col = vec![0.; self.rows()];
        s.fill_column(local, &mut col);
        Cow::Owned(col)
    }

    fn visit_screened(&self, scan: GradientScan<'_>, emit: impl FnMut(usize, f64, f64)) -> usize {
        // ResidualChange::new replaces the previous residual in place.
        let range = scan
            .lasso_cutoff
            .and_then(|_| RangeBound::new(&scan.history.previous, scan.r, scan.dual));
        let change = ResidualChange::new(
            &mut scan.history.previous,
            scan.r,
            scan.dual,
            &self.norm_weights,
        );
        let screen = Screen {
            range,
            change,
            cutoff: scan.cutoff,
            working: scan.working,
        };
        self.stream(
            scan.r,
            scan.dual,
            Some(screen),
            &mut scan.history.bounds,
            scan.lasso_cutoff,
            emit,
        )
    }

    fn visit_active(&self, r: &[f64], dual: &[f64], emit: impl FnMut(usize, f64, f64)) -> usize {
        self.stream(r, dual, None, &mut Vec::new(), None, emit)
    }

    fn visit_correlations(&self, r: &[f64], dual: &[f64], mut emit: impl FnMut(usize, f64, f64)) {
        let mut next = 0;
        self.visit_active(r, dual, |j, g, h| {
            for k in next..j {
                emit(k, 0., 0.);
            }
            emit(j, g, h);
            next = j + 1;
        });
        for j in next..self.cols() {
            emit(j, 0., 0.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RangeBound;
    use crate::matrix::dot;

    #[test]
    fn mean_candidates_match_exact_single_counts_with_mixtures_and_gaps() -> anyhow::Result<()> {
        use super::{Modal, NO_SINGLE, Segment};
        use crate::amino::{
            packed::Projection,
            transform::{BlockPlan, Partition, SiteFilter},
        };

        for n in [512usize, 515] {
            let rows: Vec<_> = (0..n).collect();
            let plan = BlockPlan::new(
                std::slice::from_ref(&rows),
                &vec![true; n],
                &[Partition {
                    training: vec![0],
                    validation: vec![],
                }],
                SiteFilter::default(),
            )?;
            let required = n - n / 5;
            let mut p = Projection::new(n);
            for k in 0..5 {
                for i in 0..n {
                    // Only sites 0 and 4 qualify. At 1 and 2 the mean still
                    // passes because of missing rows or mixed calls.
                    if i < required - usize::from((1..=3).contains(&k)) {
                        p.push(k, i, &[(19, 1.)]);
                    } else if k == 1 && i + 1 < n {
                        continue;
                    } else if k == 2 || (k == 4 && i == required) {
                        p.push(k, i, &[(1, 0.25), (19, 0.75)]);
                    } else if k != 4 || i + 1 < n {
                        p.push(k, i, &[(1, 1.)]);
                    }
                }
            }
            let raw = p.finish(5, n);
            let mut s = Segment::build(0, &raw, &plan, &rows, &vec![0; n], 0, None)?;
            assert_eq!(s.sites.len(), 5);
            let weights = vec![1. / n as f64; n];
            s.prepare_sparse(&weights, false);
            let weighted = std::mem::take(&mut s.modal);
            assert_eq!(
                weighted
                    .spans
                    .iter()
                    .map(|&(_, _, c)| c)
                    .collect::<Vec<_>>(),
                [19, NO_SINGLE, NO_SINGLE, NO_SINGLE, 19]
            );
            assert_eq!(weighted.exceptions.len(), 2 * (n - required));
            s.prepare_sparse(&weights, true);
            assert_eq!(weighted.spans, s.modal.spans);
            assert_eq!(weighted.exceptions, s.modal.exceptions);
            s.modal = Modal::default();
            s.sites[0].scale = 0.;
            s.prepare_sparse(&weights, false);
            assert_eq!(s.modal.spans[0].2, NO_SINGLE);
            assert_eq!(s.modal.exceptions.len(), n - required);
        }
        Ok(())
    }

    #[test]
    fn range_bounds_cover_both_correlations_and_zero_history() {
        let old = [0.0, 0.01, -0.04, 0.125, -0.125, -0.02, 0.05];
        let r = [0.01, 0.02, -0.04, 0.0625, -0.0625, -0.05, 0.001];
        let dual = [0.01, 0.02, -0.035, 0.0625, -0.049, -0.02, 0.0115];
        assert!(RangeBound::new(&[0.; 7], &r, &dual).is_none());
        let screen = RangeBound::new(&old, &r, &dual).unwrap();
        assert_eq!(screen.factor, 0.5);
        // Test all vertices, including features constant on observed rows.
        for mean in [0., 0.1, 0.5, 0.75, 1.] {
            for scale in [0., 1e-10, 0.75, 100.] {
                for mask in 0..128 {
                    let x: Vec<_> = (0..7)
                        .map(|i| (f64::from(mask & (1 << i) != 0) - mean) * scale)
                        .collect();
                    let upper = screen.upper(dot(&old, &x).abs(), scale);
                    assert!(dot(&r, &x).abs() <= upper && dot(&dual, &x).abs() <= upper);
                }
            }
        }
    }
}
