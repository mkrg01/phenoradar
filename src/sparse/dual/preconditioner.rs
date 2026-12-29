//! Projected Woodbury preconditioner for expression Elastic Net.
//! Approximate only the inverse used to choose the CG direction. The
//! Hessian product and convergence checks still use all active columns.
use super::{dot, project, wide};
use rayon::prelude::*;
use std::borrow::Cow;

const RANK: usize = 32;
const MIN_ACTIVE: usize = 256;

pub(super) struct LowRank {
    ids: Vec<usize>,
    u: Vec<Vec<f64>>,
    lower: Vec<[f64; RANK]>,
}
impl LowRank {
    pub(super) fn matches(&self, ids: &[usize]) -> bool {
        self.ids == ids
    }

    pub(super) fn build(
        x: &[Cow<'_, [f64]>],
        ids: &[usize],
        s: &[f64],
        h: &[f64],
        den: f64,
        l2: f64,
    ) -> Option<Self> {
        if ids.len() < MIN_ACTIVE {
            return None;
        }
        // Rank each active column by its squared norm after weighted
        // centering. Compute both moments in one vectorizable pass.
        let energy = |j: usize| {
            let c = &*x[j];
            let mut one = [0f64; 8];
            let mut two = [0f64; 8];
            let (a, aa) = h.as_chunks::<8>();
            let (b, bb) = c.as_chunks::<8>();
            for (p, q) in a.iter().zip(b) {
                for i in 0..8 {
                    let r = p[i] * q[i];
                    one[i] += r;
                    two[i] += r * q[i];
                }
            }
            for i in 0..aa.len() {
                let r = aa[i] * bb[i];
                one[i] += r;
                two[i] += r * bb[i];
            }
            let total = one.iter().sum::<f64>();
            (
                j,
                two.iter().sum::<f64>() - total * total / den,
                total / den,
            )
        };
        let mut strengths: Vec<_> = if wide(s.len(), ids.len()) {
            ids.par_iter()
                .with_min_len(512)
                .map(|&j| energy(j))
                .collect()
        } else {
            ids.iter().map(|&j| energy(j)).collect()
        };
        let order =
            |a: &(usize, f64, f64), b: &(usize, f64, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        strengths.select_nth_unstable_by(RANK, order);
        let mut u = Vec::with_capacity(RANK);
        let mut lower = vec![[0.; RANK]; RANK];
        for &(j, _, mean) in &strengths[..RANK] {
            let col: Vec<_> = s
                .iter()
                .zip(x[j].iter())
                .map(|(&si, &xi)| si * (xi - mean))
                .collect();
            u.push(col);
        }
        // Small Cholesky factor of l2 I + U' U. Reject loss of definiteness.
        for i in 0..RANK {
            for j in 0..=i {
                let mut a = dot(&u[i], &u[j]);
                if i == j {
                    a += l2;
                }
                for t in 0..j {
                    a -= lower[i][t] * lower[j][t];
                }
                if i == j {
                    if !a.is_finite() || a <= 0. {
                        return None;
                    }
                    lower[i][j] = a.sqrt();
                } else {
                    lower[i][j] = a / lower[j][j];
                }
            }
        }
        Some(Self {
            ids: ids.to_vec(),
            u,
            lower,
        })
    }

    /// P (I - U (l2 I + U' U)^(-1) U') P. Reproject onto the current
    /// intercept constraint even when U comes from an earlier Newton step.
    pub(super) fn apply(&self, r: &[f64], s: &[f64], den: f64, y: &mut [f64]) -> Option<f64> {
        y.copy_from_slice(r);
        project(y, s, den);
        let mut b = [0.; RANK];
        for i in 0..RANK {
            let mut v = dot(&self.u[i], y);
            for (&l, &x) in self.lower[i].iter().zip(&b[..i]) {
                v -= l * x;
            }
            b[i] = v / self.lower[i][i];
        }
        for i in (0..RANK).rev() {
            let mut v = b[i];
            for (row, &x) in self.lower[i + 1..].iter().zip(&b[i + 1..]) {
                v -= row[i] * x;
            }
            b[i] = v / self.lower[i][i];
            for (v, &x) in y.iter_mut().zip(&self.u[i]) {
                *v -= x * b[i];
            }
        }
        project(y, s, den);
        let rho = dot(y, r);
        (rho > 0. && rho.is_finite()).then_some(rho)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Working, active_product, cg};
    use super::*;

    fn columns(n: usize) -> Vec<Cow<'static, [f64]>> {
        (0..320)
            .map(|j| {
                Cow::Owned(
                    (0..n)
                        .map(|i| {
                            let v = (((j * 37 + i * (j + 101) + 7 * i * i) % 173) as f64) / 173.;
                            v / (1. + j as f64 * 0.1)
                        })
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn projected_inverse_and_cg_residuals_with_changed_curvature() {
        let n = 111;
        let x = columns(n);
        let ids = (0..x.len()).collect::<Vec<_>>();
        let w: Vec<_> = (0..n).map(|i| 1.0 / (i as f64 + 2.)).collect();
        let s: Vec<_> = w.iter().map(|x| x.sqrt()).collect();
        let den = dot(&s, &s);
        let l2 = 0.2;
        assert!(LowRank::build(&x, &ids[..MIN_ACTIVE - 1], &s, &w, den, l2).is_none());
        assert!(LowRank::build(&x, &ids[..MIN_ACTIVE], &s, &w, den, l2).is_some());
        let pc = LowRank::build(&x, &ids, &s, &w, den, l2).unwrap();
        assert!(pc.matches(&ids));
        let mut changed = ids.clone();
        changed.swap(1, 2);
        assert!(!pc.matches(&changed));
        let mut r: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
        project(&mut r, &s, den);
        let mut z = vec![0.; n];
        pc.apply(&r, &s, den, &mut z).unwrap();
        let mut got = z.clone();
        for u in &pc.u {
            let a = dot(u, &z) / l2;
            for i in 0..n {
                got[i] += a * u[i];
            }
        }
        assert!(got.iter().zip(&r).all(|(a, b)| (a - b).abs() < 1e-9));
        let new: Vec<_> = s.iter().rev().copied().collect();
        assert!(pc.apply(&r, &new, den, &mut z).unwrap() > 0.);
        assert!(dot(&z, &new).abs() < 1e-10);

        for (p, axis) in [(Some(&pc), &s), (Some(&pc), &new), (None, &s)] {
            let mut rhs = r.clone();
            project(&mut rhs, axis, den);
            let u = cg(
                Working {
                    x: &x,
                    compact: None,
                },
                &ids,
                axis,
                &rhs,
                l2,
                1e-8,
                p,
            )
            .unwrap();
            let v: Vec<_> = axis.iter().zip(&u).map(|(a, b)| a * b).collect();
            let mut y = vec![0.; n];
            active_product(&x, &ids, &v, &mut Vec::new(), &mut y);
            for i in 0..n {
                y[i] = y[i] * axis[i] / l2 + u[i];
            }
            project(&mut y, axis, den);
            let err = y
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
            assert!(err < dot(&rhs, &rhs) * 2e-16);
        }
    }
}
