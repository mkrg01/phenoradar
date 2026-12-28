use crate::split::shuffle::generator;
use rayon::prelude::*;

pub(super) type Profile = Vec<(usize, f64)>;

pub(super) fn score(profiles: &[Profile], weights: &[f64], totals: &mut [f64]) {
    totals.fill(0.);
    for (row, &weight) in profiles.iter().zip(weights) {
        if weight > 0. {
            for &(term, value) in row {
                totals[term] += weight * value;
            }
        }
    }
}

// Fisher-Yates on a multiset of OG identifiers, one ticket per retained
// feature. Only the first K draws are needed for K positive scores. All
// categories of a collection share each draw, including entire cell profiles.
// Fixed batches make the simulation independent of worker count and scheduling.
pub(super) fn random_set(
    profiles: &[Profile],
    sizes: &[usize],
    positive: &[f64],
    observed: &[f64],
    draws: u32,
    seed: u32,
) -> Vec<f64> {
    let n = sizes.iter().sum::<usize>();
    let groups = profiles.len();
    let terms = observed.len();
    let workers = (rayon::current_num_threads().min(16))
        .min((256 * 1024 * 1024 / (4 * n + 8 * groups + 1)).max(1));
    let counts = (0..workers)
        .into_par_iter()
        .map(|worker| {
            let mut hits = vec![0u32; terms];
            let mut tickets = Vec::with_capacity(n);
            let mut weights = vec![0.; groups];
            let mut scores = vec![0.; terms];
            const BATCH: u32 = 128;
            for batch in (worker as u32..draws.div_ceil(BATCH)).step_by(workers) {
                // Space batch seeds apart so runs with consecutive user seeds
                // do not replay one another's batches.
                let mut draw = generator(seed.wrapping_add(batch.wrapping_mul(0x9e37_79b9)));
                tickets.clear();
                for (g, &size) in sizes.iter().enumerate() {
                    tickets.extend(std::iter::repeat_n(g as u32, size));
                }
                for _ in 0..BATCH.min(draws - batch * BATCH) {
                    weights.fill(0.);
                    for (j, &value) in positive.iter().enumerate() {
                        let last = n - 1 - j;
                        let i = draw(last as u32);
                        let g = tickets[i];
                        tickets.swap(i, last);
                        weights[g as usize] += value;
                    }
                    score(profiles, &weights, &mut scores);
                    for ((h, &s), &t) in hits.iter_mut().zip(&scores).zip(observed) {
                        // Equal sums can have slightly different reduction orders.
                        *h += u32::from(s >= t || (t - s) <= 1e-12 * t);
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
        .map(|h| (1. + h as f64) / (1. + draws as f64))
        .collect()
}

// Exact upper tail by adjacent PMF ratios. Scaling at the mode avoids
// factorials and subtracting two nearly equal cumulative probabilities.
pub(super) fn hypergeometric(n: usize, members: usize, selected: usize, hit: usize) -> f64 {
    let lo = selected.saturating_sub(n - members);
    let hi = selected.min(members);
    if hit <= lo {
        return 1.;
    }
    let mode =
        (((members as u128 + 1) * (selected as u128 + 1) / (n as u128 + 2)) as usize).clamp(lo, hi);
    let mut total = 1.;
    let mut tail = if mode >= hit { 1. } else { 0. };
    let mut p = 1.;
    for x in (lo + 1..=mode).rev() {
        p *= (x as f64 * ((n - members) - (selected - x)) as f64)
            / ((members - x + 1) as f64 * (selected - x + 1) as f64);
        if p == 0. {
            break;
        }
        total += p;
        if x > hit {
            tail += p;
        }
    }
    p = 1.;
    for x in mode..hi {
        p *= ((members - x) as f64 * (selected - x) as f64)
            / ((x + 1) as f64 * ((n - members) - (selected - x) + 1) as f64);
        if p == 0. {
            break;
        }
        total += p;
        if x + 1 >= hit {
            tail += p;
        }
    }
    tail / total
}

pub(super) fn adjust(p: &[f64], holm: bool) -> Vec<f64> {
    let mut order: Vec<_> = (0..p.len()).collect();
    order.sort_unstable_by(|&i, &j| p[i].total_cmp(&p[j]));
    let mut q = vec![1.; p.len()];
    if holm {
        let mut largest = 0_f64;
        for (rank, &i) in order.iter().enumerate() {
            largest = largest.max(p[i] * (p.len() - rank) as f64);
            q[i] = largest.min(1.);
        }
    } else {
        let mut smallest = 1_f64;
        for (rank, &i) in order.iter().enumerate().rev() {
            smallest = smallest.min(p[i] * p.len() as f64 / (rank + 1) as f64);
            q[i] = smallest;
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tails_and_adjustments() {
        // Draw four of ten, with three marked. P(X>=2)=(63+7)/210.
        assert!((hypergeometric(10, 3, 4, 2) - 1. / 3.).abs() < 1e-14);
        assert_eq!(hypergeometric(100, 100, 9, 9), 1.);
        assert!(
            (hypergeometric(1000, 900, 900, 810) - hypergeometric(1000, 100, 100, 10)).abs()
                < 1e-13
        );
        assert_eq!(adjust(&[0.5, 0.01, 0.04], false), [0.5, 0.03, 0.06]);
        assert_eq!(adjust(&[0.5, 0.01, 0.04], true), [0.5, 0.03, 0.08]);
    }
    #[test]
    fn permutes_features_including_zeros_and_preserves_cell_profiles() {
        // Four sites, two in OG A. Only one of six assignments puts both
        // nonzero scores in A. The cell score uses the same permutation.
        let profiles = vec![vec![(0, 1.), (1, 0.8)], vec![(1, 0.2)], vec![]];
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| random_set(&profiles, &[2, 1, 1], &[2., 1.], &[3., 2.4], 19999, 42))
        };
        let p = run(1);
        assert_eq!(p, run(4));
        assert_eq!(p[0], p[1]);
        assert!((p[0] - 1. / 6.).abs() < 0.01);
        let p = random_set(&[vec![(0, 1.)], vec![]], &[3, 1], &[1.], &[1.], 9999, 7);
        assert!((p[0] - 0.75).abs() < 0.02);
    }
}
