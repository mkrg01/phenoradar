//! Dense expression columns keep the most recent gradients between lambdas.
//! A skipped entry stores a bound, never a fabricated gradient. A smaller
//! penalty can therefore request a fresh dot product even at the same iterate.
use super::{ColumnDesign, State, reduce};
use crate::matrix::{ResidualChange, paired_dot};
use std::sync::{Arc, OnceLock};

// Only raw intercept-only products and column norms are invariant across
// alpha, sign constraints and lambdas on the same expression training set.
#[derive(Default)]
pub(crate) struct DenseScan {
    initial: OnceLock<Option<Vec<(f64, f64)>>>,
    norms: OnceLock<Vec<f64>>,
}

impl DenseScan {
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        let v = self.initial.get()?.as_ref()?;
        // Norms initialize lazily, so reserve them even if the first grid
        // contained only intercept-only solutions.
        Some(
            size_of::<Self>() + crate::selection::cache::allocation(v) + v.len() * size_of::<f64>(),
        )
    }
}

pub(super) struct Cache {
    pub values: Vec<(f64, f64)>,
    shared: Arc<DenseScan>,
    bounds: Vec<f64>,
    previous: Vec<f64>,
    skipped: Vec<usize>,
    cutoff: f64,
}

impl Cache {
    pub fn new(shared: Arc<DenseScan>) -> Self {
        Self {
            values: vec![],
            shared,
            bounds: vec![],
            previous: vec![],
            skipped: vec![],
            cutoff: 0.,
        }
    }

    pub fn refresh(
        &mut self,
        x: &impl ColumnDesign,
        s: &State,
        dual: &[f64],
        work: &[usize],
        cutoff: f64,
    ) -> bool {
        let r = &s.residual;
        if self.values.is_empty() {
            let Some(initial) = self.shared.initial.get_or_init(|| {
                let mut values = Vec::with_capacity(x.cols());
                let mut valid = true;
                x.visit_correlations(r, dual, |j, g, h| {
                    valid &= j == values.len() && g.is_finite() && h.is_finite();
                    values.push((g, h));
                });
                (valid && values.len() == x.cols()).then_some(values)
            }) else {
                return false;
            };
            self.values.clone_from(initial);
            self.previous.clone_from(r);
            return true;
        }
        let norms = self.shared.norms.get_or_init(|| {
            (0..x.cols())
                .map(|j| reduce(&x.column(j), &s.w, |v, w| w * v * v).sqrt())
                .collect()
        });
        if self.bounds.is_empty() {
            self.bounds = self.values.iter().map(|v| v.0.abs()).collect();
        }
        let change = ResidualChange::new(&mut self.previous, r, dual, &s.w);
        self.skipped.clear();
        self.cutoff = cutoff;
        let mut active = work.iter().copied().peekable();
        for (j, &norm) in norms.iter().enumerate() {
            let bound = change.upper(self.bounds[j], norm, norm.max(1.));
            if active.peek() == Some(&j) {
                active.next();
            } else if bound < cutoff {
                self.skipped.push(j);
                self.bounds[j] = bound;
                self.values[j] = (0., 0.);
                continue;
            }
            self.values[j] = paired_dot(&x.column(j), r, dual);
            self.bounds[j] = self.values[j].0.abs();
        }
        true
    }

    pub fn ensure_cutoff(&mut self, x: &impl ColumnDesign, r: &[f64], dual: &[f64], cutoff: f64) {
        if cutoff < self.cutoff {
            for j in self.skipped.drain(..) {
                self.values[j] = paired_dot(&x.column(j), r, dual);
                self.bounds[j] = self.values[j].0.abs();
            }
            self.cutoff = 0.;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Constraint, sparse::SparsePath};
    use anyhow::Result;
    use faer::Mat;
    use rayon::prelude::*;

    #[test]
    fn shared_start_keeps_constraints_and_screening_path_local() -> Result<()> {
        let x = Mat::from_fn(12, 7, |i, j| ((i * 7 + j * 3 + i * j) as f64).sin());
        let labels: Vec<_> = (0..12).map(|i| i % 3 == 1).collect();
        let weights: Vec<_> = (0..12).map(|i| 1. + (i % 5) as f64).collect();
        let shared = Arc::new(DenseScan::default());
        let paths = [
            (1., Constraint::Nonnegative),
            (0.8, Constraint::Nonpositive),
            (1., Constraint::None),
            (0.2, Constraint::None),
        ];
        paths
            .par_iter()
            .try_for_each(|&(alpha, constraint)| -> Result<()> {
                let create = |scan| {
                    SparsePath::with_scan(
                        &x,
                        &labels,
                        &weights,
                        alpha,
                        constraint,
                        Default::default(),
                        scan,
                    )
                };
                let mut reused = create(Some(&shared))?;
                let mut single = create(None)?;
                assert_eq!(reused.lambda_max()?, single.lambda_max()?);
                for lambda in [100., 0.8, 0.15] {
                    let a = reused.solve_sparse(lambda)?;
                    let b = single.solve_sparse(lambda)?;
                    assert_eq!(a.intercept, b.intercept);
                    assert_eq!(a.coefficients, b.coefficients);
                    assert_eq!(a.certificate.kkt_max, b.certificate.kkt_max);
                    assert_eq!(a.certificate.dual_gap, b.certificate.dual_gap);
                }
                Ok(())
            })?;
        assert!(shared.initial.get().unwrap().is_some());
        assert_eq!(shared.norms.get().unwrap().len(), x.ncols());
        Ok(())
    }
}
