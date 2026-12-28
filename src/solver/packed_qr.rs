//! Stable fallback for nearly singular Gram solves. Reduce Xᵀ by thin QR
//! in a binary tree. Recompute local factors on the way back so we never
//! have to retain all the expanded residue columns or a full p × p Q.
use super::{KernelFit, KernelPath, Loss, RidgeStart, dot, max_abs};
use crate::matrix::{ColumnDesign, Design};
use anyhow::{Result, ensure};
use faer::Mat;
use std::ops::Range;

struct Panels<'a, D> {
    x: &'a D,
    width: usize,
}

impl<D: ColumnDesign> Panels<'_, D> {
    // Each internal node stacks the two child R factors. A leaf
    // contains at most one panel of actual Xᵀ.
    fn block(&self, cols: Range<usize>) -> Mat<f64> {
        let n = self.x.rows();
        if cols.len() <= self.width {
            let mut panel = Mat::zeros(n, cols.len());
            for (k, j) in cols.enumerate() {
                panel.col_as_slice_mut(k).copy_from_slice(&self.x.column(j));
            }
            return panel.transpose().to_owned();
        }
        let mid = cols.start + cols.len() / 2;
        let r1 = self.block(cols.start..mid).qr().thin_R().to_owned();
        let r2 = self.block(mid..cols.end).qr().thin_R().to_owned();
        Mat::from_fn(r1.nrows() + r2.nrows(), n, |i, j| {
            if i < r1.nrows() {
                r1[(i, j)]
            } else {
                r2[(i - r1.nrows(), j)]
            }
        })
    }

    fn expand(&self, cols: Range<usize>, c: &[f64], beta: &mut Vec<f64>) {
        let projected = self.block(cols.clone()).qr().compute_thin_Q().mul(c);
        if cols.len() <= self.width {
            beta.extend_from_slice(&projected);
        } else {
            let half = cols.len() / 2;
            let mid = cols.start + half;
            let (a, b) = projected.split_at(half.min(self.x.rows()));
            self.expand(cols.start..mid, a, beta);
            self.expand(mid..cols.end, b, beta);
        }
    }
}

impl KernelPath<'_> {
    pub(super) fn solve_qr(&self, x: &impl ColumnDesign, lam: f64) -> Result<KernelFit<'_>> {
        let width = ((32 << 20) / size_of::<f64>() / x.rows()).max(x.rows());
        let panels = Panels { x, width };
        let loss = Loss {
            sign: &self.sign,
            w: self.w,
            lam,
        };
        let range = 0..x.cols();
        let r = panels
            .block(range.clone())
            .qr()
            .thin_R()
            .transpose()
            .to_owned();
        // beta=Qc preserves both the predictions and the L2 norm. Check
        // the original gradient after mapping back into residue space.
        let (c, intercept, steps) = loss.iterate(
            &r,
            None,
            100,
            &mut RidgeStart::default(),
            |c, b, res, steps, _| {
                let g = r.transpose_mul(res);
                let norm = g
                    .iter()
                    .zip(c)
                    .map(|(v, t)| (v - lam * t).powi(2))
                    .sum::<f64>()
                    .sqrt();
                (norm.max(res.iter().sum::<f64>().abs()) < super::kernel_tolerance(res))
                    .then(|| (c.to_vec(), b, steps))
            },
        )?;
        let mut beta = Vec::with_capacity(x.cols());
        panels.expand(range, &c, &mut beta);
        let mut logits = x.mul(&beta);
        let residual = loss.residual(&logits, intercept);
        let g = x.transpose_mul(&residual);
        let gradient = max_abs(
            g.iter()
                .zip(&beta)
                .map(|(v, a)| v - lam * a)
                .chain([residual.iter().sum()]),
        );
        ensure!(
            gradient < super::kernel_tolerance(&residual),
            "Ridge failed original gradient check after packed QR"
        );
        let objective = loss.value(&logits, intercept) + 0.5 * lam * dot(&beta, &beta);
        ensure!(objective.is_finite(), "nonfinite ridge objective");
        for z in &mut logits {
            *z += intercept;
        }
        Ok(KernelFit {
            method: "qr",
            slopes: super::RidgeSlopes::Primal(beta),
            logits,
            steps,
            intercept,
            objective,
            gradient_bound: gradient,
        })
    }
}

#[test]
fn uneven_qr_panels_preserve_predictions_and_penalty() {
    let x = Mat::from_fn(5, 23, |i, j| ((7 * i + j * j) as f64).sin());
    let panels = Panels { x: &x, width: 6 };
    let r = panels.block(0..23).qr().thin_R().transpose().to_owned();
    let c = [1., -0.3, 0.2, 0.6, -0.1];
    let mut beta = vec![];
    panels.expand(0..23, &c, &mut beta);
    assert_eq!(beta.len(), 23);
    assert!((dot(&beta, &beta) - dot(&c, &c)).abs() < 1e-12);
    for (a, b) in x.mul(&beta).iter().zip(r.mul(&c)) {
        assert!((a - b).abs() < 1e-12);
    }
}
