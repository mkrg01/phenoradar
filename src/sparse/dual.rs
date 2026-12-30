//! Dual semismooth Newton on one Elastic Net working set, with a free
//! intercept. The signed weighted residual v satisfies sum(v) = 0.
//! For fixed v the slope minimizer is soft_threshold(-X'v, l1) / l2,
//! using the same one-sided threshold as the primal solver.
mod compact;
mod preconditioner;
use super::{Penalty, State, balance, dot, dual_entropy, parallel_columns, reduce, sum};
use crate::matrix::ColumnDesign;
use anyhow::{Result, ensure};
use preconditioner::LowRank;
use rayon::prelude::*;
use std::borrow::Cow;

pub(super) use compact::Compact;

#[derive(Clone, Copy)]
pub(super) struct Working<'a> {
    pub x: &'a [Cow<'a, [f64]>],
    pub compact: Option<&'a Compact>,
}

impl Working<'_> {
    fn transpose(self, v: &[f64], out: &mut [f64]) {
        if let Some(c) = self.compact {
            c.transpose(self.x, v, out);
        } else {
            transpose(self.x, v, out);
        }
    }
}

const MAX_NEWTON_STEPS: usize = 100;
const MAX_CG_STEPS: usize = 48;
// Relative residuals of the local Newton system, independent of model acceptance.
const INEXACT_STEPS: usize = 6;
const INITIAL_CG_TOL: f64 = 0.05;
const REFINED_CG_TOL: f64 = 1e-6;

pub(super) struct Start {
    precondition: bool,
    scale: f64,
}

impl Start {
    pub(super) fn new<D: ColumnDesign>(
        previous: f64,
        lambda: f64,
        first_tuning_set: bool,
        beta: &[f64],
    ) -> Self {
        // Only the first working set crosses a penalty boundary. A fresh
        // path (including a restored checkpoint) has no previous lambda.
        let mut scale = 1.;
        if D::SCALE_DUAL_START
            && first_tuning_set
            && lambda < previous
            && previous.is_finite()
            && beta.iter().any(|&b| b != 0.)
        {
            let ratio = lambda / previous;
            if ratio > 0. {
                scale = ratio;
            }
        }
        Self {
            precondition: D::PRECONDITION_CG,
            scale,
        }
    }
}

fn stationary(state: &State, x: &[Cow<'_, [f64]>], pen: Penalty, goal: f64) -> bool {
    let tol = goal.max(state.gradient_floor());
    let valid = |(col, &b): (&Cow<'_, [f64]>, &f64)| {
        let g = dot(col, &state.residual);
        g.is_finite() && pen.violation(b, g) <= tol
    };
    state.intercept_grad.abs() <= tol
        && if parallel_columns(x) {
            x.par_iter().zip(&state.beta).with_min_len(128).all(valid)
        } else {
            x.iter().zip(&state.beta).all(valid)
        }
}

/// Commit only a finite, stationary primal solution. A numerical failure
/// leaves the warm start intact for proximal Newton. The caller still checks
/// the global KKT conditions and duality gap after every restricted solve.
pub(super) fn restricted(
    state: &mut State,
    work: Working<'_>,
    pen: Penalty,
    goal: f64,
    sweeps: &mut usize,
    limit: usize,
    start: Start,
) -> Result<bool> {
    let x = work.x;
    debug_assert!(pen.l2 > 0.);
    if stationary(state, x, pen, goal) {
        return Ok(true);
    }
    let Some((intercept, beta)) = solve(state, work, pen, 0.25 * goal, sweeps, limit, start) else {
        ensure!(*sweeps < limit, "dual Newton maxit exhausted");
        return Ok(false);
    };
    let previous = std::mem::replace(&mut state.beta, beta);
    let offset = std::mem::replace(&mut state.intercept, intercept);
    if state.refresh(x, work.compact.is_some()).is_ok() && stationary(state, x, pen, goal) {
        return Ok(true);
    }
    state.beta = previous;
    state.intercept = offset;
    state.refresh(x, work.compact.is_some())?;
    Ok(false)
}

// In coordinates scaled by S = diag(s), the intercept constraint is
// orthogonality to s. Apply the projected Hessian without a Gram matrix:
// P (I + S X_active X_active' S / l2) P.
fn project(y: &mut [f64], s: &[f64], den: f64) {
    let d = dot(y, s) / den;
    for (u, &w) in y.iter_mut().zip(s) {
        *u -= d * w;
    }
}

// On large problems the two matrix products can keep the pool busy
// even after the shorter alpha paths have finished. Keep each dot
// product and each sample's feature sum in the serial order.
// Splitting the product requires two matrix passes instead of one.
// Below this size the extra traffic dominated during fold-parallel CV.
const MIN_COLUMNS: usize = 8192;
const ROW_TILE: usize = 128;

fn wide(rows: usize, columns: usize) -> bool {
    rows >= 2 * ROW_TILE && columns >= MIN_COLUMNS && rayon::current_num_threads() > 1
}

fn transpose(x: &[Cow<'_, [f64]>], v: &[f64], out: &mut [f64]) {
    let apply = |(value, col): (&mut f64, &Cow<'_, [f64]>)| *value = dot(col, v);
    if wide(v.len(), x.len()) {
        out.par_iter_mut().zip(x).with_min_len(512).for_each(apply);
    } else {
        out.iter_mut().zip(x).for_each(apply);
    }
}

// Share the input vector and update each output in the original order.
fn pair_product(x: &[Cow<'_, [f64]>], ids: &[usize], v: &[f64], out: &mut [f64]) {
    out.fill(0.);
    let (pairs, tail) = ids.as_chunks::<2>();
    for &[j, k] in pairs {
        let (c, d) = (&*x[j], &*x[k]);
        let (a, b) = crate::matrix::paired_dot(v, c, d);
        assert!(out.len() == c.len() && out.len() == d.len());
        for i in 0..out.len() {
            out[i] += a * c[i];
            out[i] += b * d[i];
        }
    }
    if let &[j] = tail {
        let a = dot(v, &x[j]);
        for (u, &b) in out.iter_mut().zip(x[j].iter()) {
            *u += a * b;
        }
    }
}

fn active_product(
    x: &[Cow<'_, [f64]>],
    active: &[usize],
    v: &[f64],
    projections: &mut Vec<f64>,
    out: &mut [f64],
) {
    if !wide(v.len(), active.len()) {
        return pair_product(x, active, v, out);
    }
    out.fill(0.);
    active
        .par_iter()
        .with_min_len(256)
        .map(|&j| dot(v, &x[j]))
        .collect_into_vec(projections);
    out.par_chunks_mut(ROW_TILE)
        .enumerate()
        .for_each(|(k, rows)| {
            let start = k * ROW_TILE;
            let end = start + rows.len();
            for (&j, &a) in active.iter().zip(projections.iter()) {
                for (u, &b) in rows.iter_mut().zip(&x[j][start..end]) {
                    *u += a * b;
                }
            }
        });
}

fn cg(
    work: Working<'_>,
    active: &[usize],
    s: &[f64],
    rhs: &[f64],
    l2: f64,
    tolerance: f64,
    pc: Option<&LowRank>,
) -> Option<Vec<f64>> {
    let n = s.len();
    let den = dot(s, s);
    let mut z = vec![0.; n];
    let mut r = rhs.to_vec();
    let mut dir = r.clone();
    // The stopping rule always uses the original residual norm.
    let rr = dot(&r, &r);
    let stop = rr * tolerance.powi(2);
    if rr <= stop {
        return Some(z);
    }
    let mut rz = match pc {
        Some(m) => m.apply(&r, s, den, &mut dir)?,
        None => rr,
    };
    let mut projections = Vec::new();
    let mut y = vec![0.; n];
    let mut v = vec![0.; n];
    for _ in 0..n.min(MAX_CG_STEPS) {
        for i in 0..n {
            v[i] = dir[i] * s[i];
        }
        if let Some(c) = work.compact {
            c.active_product(work.x, active, &v, &mut y);
        } else {
            active_product(work.x, active, &v, &mut projections, &mut y);
        }
        for i in 0..n {
            y[i] = y[i] * s[i] / l2 + dir[i];
        }
        project(&mut y, s, den);
        let rho = dot(&dir, &y);
        if !rho.is_finite() || rho <= 0. {
            return None;
        }
        let a = rz / rho;
        for i in 0..n {
            z[i] += a * dir[i];
            r[i] -= a * y[i];
        }
        let next = dot(&r, &r);
        if next <= stop {
            break;
        }
        // Reuse the product buffer as the preconditioned residual.
        let (next_rz, residual) = match pc {
            Some(m) => (m.apply(&r, s, den, &mut y)?, &y),
            None => (next, &r),
        };
        for i in 0..n {
            dir[i] = residual[i] + (next_rz / rz) * dir[i];
        }
        rz = next_rz;
    }
    project(&mut z, s, den);
    Some(z)
}

fn solve(
    state: &State,
    work: Working<'_>,
    pen: Penalty,
    goal: f64,
    sweeps: &mut usize,
    limit: usize,
    start: Start,
) -> Option<(f64, Vec<f64>)> {
    let x = work.x;
    // Never share a factor across working sets, penalties or training folds.
    let mut pc: Option<LowRank> = None;
    let n = state.w.len();
    let mut v = vec![0.; n];
    balance(&state.residual, &mut v);
    let mut h = vec![0.; n];
    let mut s = vec![0.; n];
    let mut eta = vec![0.; n];
    let mut beta = vec![0.; x.len()];
    let mut active = Vec::with_capacity(x.len());
    let mut g = vec![0.; x.len()];
    work.transpose(&v, &mut g);
    // Scaling v and X'v by the same ratio as L1 and L2 preserves
    // soft_threshold(-X'v, L1) / L2 and the free-intercept constraint.
    if start.scale < 1. {
        for a in v.iter_mut().chain(&mut g) {
            *a *= start.scale;
        }
    }
    let mut dg = vec![0.; x.len()];
    let mut mismatch = vec![0.; n];
    let mut rhs = vec![0.; n];
    let mut trial = vec![0.; n];
    for it in 0..=MAX_NEWTON_STEPS {
        // Gradient and inverse curvature of negative binary entropy.
        for i in 0..n {
            let z = v[i] * state.sign[i];
            let rem = state.w[i] - z;
            if z <= 0. || rem <= 0. {
                return None;
            }
            eta[i] = state.sign[i] * (z / rem).ln();
            h[i] = z * rem / state.w[i];
            s[i] = h[i].sqrt();
        }
        rhs.fill(0.);
        active.clear();
        for (j, col) in x.iter().enumerate() {
            let b = pen.update(0., g[j], 0.);
            beta[j] = b;
            if b != 0. {
                active.push(j);
                if work.compact.is_none() {
                    for (z, &value) in rhs.iter_mut().zip(col.iter()) {
                        *z += b * value;
                    }
                }
            }
        }
        if let Some(c) = work.compact {
            c.multiply(x, &active, &beta, &mut rhs);
        }
        let den = dot(&s, &s);
        let intercept = reduce(&h, &eta, |a, b| a * b) / den - dot(&h, &rhs) / den;
        if !intercept.is_finite() {
            return None;
        }
        for i in 0..n {
            let pred = rhs[i] + intercept;
            rhs[i] = s[i] * (pred - eta[i]);
            let y = state.sign[i] * pred;
            let e = (-y.abs()).exp();
            let w = state.sign[i] * state.w[i];
            mismatch[i] = w * if y > 0. { 1. / (1. + e) } else { e / (1. + e) } - v[i];
        }
        // At the primal-dual solution both residual vectors agree. Check
        // the intercept and every working column before returning slopes.
        if sum(mismatch.iter().copied()).abs() <= goal
            && if work.compact.is_some() {
                x.par_iter()
                    .with_min_len(512)
                    .all(|col| dot(col, &mismatch).abs() <= goal)
            } else {
                x.iter().all(|col| dot(col, &mismatch).abs() <= goal)
            }
        {
            return Some((intercept, beta));
        }
        if *sweeps >= limit || it == MAX_NEWTON_STEPS {
            return None;
        }
        *sweeps += 1;
        project(&mut rhs, &s, den);
        // Inexact early solves save products. Tighten CG for slow cases,
        // particularly when the L2 penalty is small relative to L1.
        let tolerance = if it < INEXACT_STEPS {
            INITIAL_CG_TOL
        } else {
            REFINED_CG_TOL
        };
        if start.precondition && pc.as_ref().is_none_or(|m| !m.matches(&active)) {
            pc = LowRank::build(x, &active, &s, &h, den, pen.l2);
        }
        let solve_cg = |factor| cg(work, &active, &s, &rhs, pen.l2, tolerance, factor);
        let mut dir = match pc.as_ref() {
            Some(m) => solve_cg(Some(m)).or_else(|| solve_cg(None))?,
            None => solve_cg(None)?,
        };
        let slope = -dot(&dir, &rhs);
        if slope >= 0. || !slope.is_finite() {
            return None;
        }
        // Stay strictly inside the entropy domain, then backtrack on
        // negative entropy plus the conjugate Elastic Net penalty.
        let mut step = 1f64;
        for i in 0..n {
            dir[i] *= s[i];
            let pos = v[i] * state.sign[i];
            let d = dir[i] * state.sign[i];
            if d > 0. {
                step = step.min(0.995 * (state.w[i] - pos) / d);
            } else if d < 0. {
                step = step.min(0.995 * pos / -d);
            }
        }
        work.transpose(&dir, &mut dg);
        let current = dual_entropy(&v, &state.w, 1.);
        loop {
            if step <= 1e-15 {
                return None;
            }
            for i in 0..n {
                trial[i] = v[i] + step * dir[i];
            }
            let loss = current - dual_entropy(&trial, &state.w, 1.);
            let change = 0.5
                * pen.l2
                * sum((0..x.len()).map(|j| {
                    let b = pen.update(0., g[j] + step * dg[j], 0.);
                    (b - beta[j]) * (b + beta[j])
                }));
            if loss + change <= 1e-4 * step * slope + 1e-15 {
                break;
            }
            step *= 0.5;
        }
        std::mem::swap(&mut v, &mut trial);
        for j in 0..x.len() {
            g[j] += step * dg[j];
        }
    }
    None
}

#[test]
fn products_keep_serial_order_with_inactive_columns_and_a_partial_tile() {
    // Exercise both borrowed expression columns and decoded residue columns.
    let n = 2 * ROW_TILE + 7;
    let make = |j: usize| {
        (0..n)
            .map(|i| (((i + 7) * (j + 3)) % 109) as f64 / 59. - 1.)
            .collect::<Vec<_>>()
    };
    let data: Vec<_> = (0..MIN_COLUMNS + MIN_COLUMNS / 32).map(make).collect();
    let x: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(j, col)| {
            if j % 2 == 0 {
                Cow::Borrowed(col.as_slice())
            } else {
                Cow::Owned(col.clone())
            }
        })
        .collect();
    let active: Vec<_> = (0..x.len()).filter(|j| j % 53 != 0).collect();
    let v = make(39);
    let expected: Vec<_> = data.iter().map(|col| dot(col, &v)).collect();
    let mut y = vec![0.; n];
    for &j in &active {
        for (a, &b) in y.iter_mut().zip(&data[j]) {
            *a += expected[j] * b;
        }
    }
    // Paired and leftover columns must preserve the scalar accumulation
    // order, including across gaps and a partial last vector.
    let mut out = vec![f64::NAN; n];
    let mut reference = vec![0.; n];
    let subset = [1, 4, 7, 8, 15];
    for len in 0..=subset.len() {
        if len > 0 {
            let j = subset[len - 1];
            for (z, &a) in reference.iter_mut().zip(&data[j]) {
                *z += expected[j] * a;
            }
        }
        pair_product(&x, &subset[..len], &v, &mut out);
        assert!(
            out.iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    for threads in [1, 2, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(wide(n, active.len()), threads > 1);
                assert!(!wide(n, MIN_COLUMNS - 1));
                assert!(!wide(2 * ROW_TILE - 1, MIN_COLUMNS));
                let mut g = vec![f64::NAN; x.len()];
                transpose(&x, &v, &mut g);
                assert_eq!(expected, g);
                let mut workspace = Vec::new();
                let mut out = vec![f64::NAN; n];
                for ids in [active.as_slice(), &[], active.as_slice()] {
                    active_product(&x, ids, &v, &mut workspace, &mut out);
                    if ids.is_empty() {
                        assert!(out.iter().all(|&v| v == 0.));
                    } else {
                        assert_eq!(out, y);
                    }
                }
            });
    }
}

#[test]
fn penalty_rescaling_only_applies_to_nonzero_dense_path_transitions() {
    let scale = |old, new, rounds, beta: &[f64]| {
        Start::new::<faer::Mat<f64>>(old, new, rounds == 0, beta).scale
    };
    let b = &[0., -1.];
    assert_eq!(scale(2., 0.5, 0, b), 0.25);
    assert_eq!(scale(2., 0.5, 1, b), 1.);
    assert_eq!(scale(2., 0.5, 0, &[0.]), 1.);
    assert_eq!(scale(f64::INFINITY, 0.5, 0, b), 1.);
    assert_eq!(scale(0.5, 0.5, 0, b), 1.);
    assert_eq!(scale(f64::MAX, f64::MIN_POSITIVE, 0, b), 1.);
    assert_eq!(
        Start::new::<crate::amino::design::AminoDesign<'_>>(2., 0.5, true, b).scale,
        1.
    );
}
