//! Fisher-Yates on a multiset of OG identifiers, one ticket per feature.
//! Every term and cell type uses the same draw. Fixed batches of 128
//! preserve the random stream independently of scoring and scheduling.
use super::stats::{Profile, score};
use crate::split::shuffle::generator;
use rayon::prelude::*;

const BATCH: u32 = 128;
const LANES: usize = 16;

pub(super) fn random_set(
    profiles: &[Profile],
    sizes: &[usize],
    positive: &[f64],
    observed: &[f64],
    draws: u32,
    seed: u32,
    expression: bool,
) -> Vec<f64> {
    let experiment = Experiment {
        sizes,
        positive,
        draws,
        seed,
    };
    if !expression
        || profiles
            .iter()
            .flatten()
            .any(|&(_, v)| v < 0. || !v.is_finite())
    {
        return experiment.simulate::<1>(profiles, observed, false);
    }

    // For nonnegative profiles a zero observed score always has p = 1.
    // Compact the tested terms without changing within-term OG order.
    let mut ids = vec![0; observed.len()];
    let mut terms = Vec::new();
    for (j, &t) in observed.iter().enumerate() {
        if t > 0. {
            ids[j] = terms.len();
            terms.push(t);
        }
    }
    if terms.is_empty() {
        return vec![1.; observed.len()];
    }
    let p = if positive.len().saturating_mul(6) < profiles.len() {
        let rows: Vec<Profile> = profiles
            .iter()
            .map(|row| {
                row.iter()
                    .filter_map(|&(j, v)| (observed[j] > 0.).then_some((ids[j], v)))
                    .collect()
            })
            .collect();
        experiment.simulate::<1>(&rows, &terms, true)
    } else {
        let mut by_term = vec![vec![]; terms.len()];
        for (i, row) in profiles.iter().enumerate() {
            for &(j, value) in row {
                if observed[j] > 0. {
                    by_term[ids[j]].push((i, value));
                }
            }
        }
        experiment.simulate::<LANES>(&by_term, &terms, false)
    };
    observed
        .iter()
        .zip(ids)
        .map(|(&t, j)| if t > 0. { p[j] } else { 1. })
        .collect()
}

struct Experiment<'a> {
    sizes: &'a [usize],
    positive: &'a [f64],
    draws: u32,
    seed: u32,
}

fn hit(s: f64, t: f64) -> bool {
    s >= t || t - s <= 1e-12 * t
}

impl Experiment<'_> {
    // L=1 uses the original OG-major profiles. L=16 uses term-major
    // profiles so one pass over the annotations can score 16 draws.
    fn simulate<const L: usize>(
        &self,
        profiles: &[Profile],
        observed: &[f64],
        sparse: bool,
    ) -> Vec<f64> {
        let n = self.sizes.iter().sum::<usize>();
        let groups = self.sizes.len();
        let bytes = 4 * n + 8 * groups * L + 12 * observed.len() + groups.div_ceil(64) * 8;
        let workers = rayon::current_num_threads()
            .min(16)
            .min(((256 << 20) / bytes.max(1)).max(1));
        let counts = (0..workers)
            .into_par_iter()
            .map(|worker| {
                let mut hits = vec![0u32; observed.len()];
                let mut tickets = Vec::with_capacity(n);
                let mut weights = vec![[0.; L]; groups];
                let mut scores = vec![0.; observed.len()];
                let mut active = vec![0u64; groups.div_ceil(64)];
                for batch in (worker as u32..self.draws.div_ceil(BATCH)).step_by(workers) {
                    let mut draw =
                        generator(self.seed.wrapping_add(batch.wrapping_mul(0x9e37_79b9)));
                    tickets.clear();
                    for (g, &size) in self.sizes.iter().enumerate() {
                        tickets.extend(std::iter::repeat_n(g as u32, size));
                    }
                    let count = BATCH.min(self.draws - batch * BATCH) as usize;
                    for start in (0..count).step_by(L) {
                        let len = (count - start).min(L);
                        if !sparse {
                            weights.fill([0.; L]);
                        }
                        (0..len).for_each(|lane| {
                            for (j, &value) in self.positive.iter().enumerate() {
                                let last = n - 1 - j;
                                let i = draw(last as u32);
                                let g = tickets[i] as usize;
                                tickets.swap(i, last);
                                weights[g][lane] += value;
                                if sparse {
                                    active[g / 64] |= 1 << (g % 64);
                                }
                            }
                        });
                        if L == 1 {
                            let w = weights.as_flattened_mut();
                            if sparse {
                                score_active(profiles, w, &mut scores, &mut active);
                            } else {
                                score(profiles, w, &mut scores);
                            }
                            for ((h, &s), &t) in hits.iter_mut().zip(&scores).zip(observed) {
                                *h += u32::from(hit(s, t));
                            }
                        } else {
                            for ((h, row), &t) in hits.iter_mut().zip(profiles).zip(observed) {
                                let mut sum = [0.; L];
                                for &(g, v) in row {
                                    for (s, &w) in sum.iter_mut().zip(&weights[g]) {
                                        *s += w * v;
                                    }
                                }
                                *h += sum[..len].iter().filter(|&&s| hit(s, t)).count() as u32;
                            }
                        }
                    }
                }
                hits
            })
            .reduce_with(|mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            })
            .unwrap();
        counts
            .into_iter()
            .map(|h| (1. + h as f64) / (1. + self.draws as f64))
            .collect()
    }
}

// Visit only drawn OGs, in ascending order to preserve exact sums at ties.
// Clear the visited slots at the same time, including repeated OG draws.
fn score_active(profiles: &[Profile], weights: &mut [f64], scores: &mut [f64], active: &mut [u64]) {
    scores.fill(0.);
    for (block, word) in active.iter_mut().enumerate() {
        let mut mask = std::mem::take(word);
        while mask != 0 {
            let i = block * 64 + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = std::mem::take(&mut weights[i]);
            for &(j, v) in &profiles[i] {
                scores[j] += w * v;
            }
        }
    }
}

#[test]
fn expression_scoring_replays_each_draw_including_partial_batches() {
    let n = 145;
    let rows: Vec<Profile> = (0..n)
        .map(|i| vec![(i % 13, 0.3), (i % 29 + 13, 1.), (42, i as f64 / 71.)])
        .collect();
    let sizes: Vec<_> = (0..n).map(|i| 1 + i % 3).collect();
    let observed: Vec<_> = (0..44)
        .map(|i| if i % 7 == 0 { 0. } else { i as f64 / 17. })
        .collect();
    for count in [12, 24, 25, n] {
        let pos: Vec<_> = (0..count).map(|j| 1. / (2. + j as f64)).collect();
        let reference = random_set(&rows, &sizes, &pos, &observed, 271, 42, false);
        for threads in [1, 4] {
            let p = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| random_set(&rows, &sizes, &pos, &observed, 271, 42, true));
            assert_eq!(p, reference);
        }
    }
    // Signed scores cannot skip a term just because its observed score is zero.
    let signed = [vec![(0, -1.)], vec![]];
    let p = random_set(&signed, &[1, 1], &[1.], &[0.], 271, 42, true);
    assert!(p[0] < 1.);
    assert_eq!(
        p,
        random_set(&signed, &[1, 1], &[1.], &[0.], 271, 42, false)
    );
}
