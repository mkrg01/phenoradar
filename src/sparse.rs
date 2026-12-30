//! Working-set solvers for weighted binary logistic LASSO and
//! Elastic Net. Both observation weights
//! and lambda are normalized by training mass.
//! Only a global KKT scan and primal-dual certificate can finish a fit.
mod cache;
mod dual;
mod initial;
use crate::{
    config::{Constraint, ElasticNetMethod, SparseOptions},
    matrix::{ColumnDesign, GradientScan, ScanHistory},
    solver::Model,
};
use anyhow::{Result, ensure};
pub(crate) use cache::DenseScan;
pub(crate) use initial::InitialScan;
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::Arc;

// Bound the work spent on a local quadratic. Only the global
// certificate determines when fitting is complete.
const CG_SWEEP_INTERVAL: usize = 5;
const CG_MAX_STEPS: usize = 32;
const KKT_TOL: f64 = 1e-9;

#[derive(Default, Debug, Clone, Copy)]
pub struct Certificate {
    pub objective: f64,
    pub dual_gap: f64,
    pub kkt_max: f64,
    pub kkt_sum: f64,
    pub working_set: usize,
    pub scans: usize,
    pub sweeps: usize,
    pub expansions: usize,
}

#[derive(Clone, Copy)]
struct Penalty {
    l1: f64,
    l2: f64,
    constraint: Constraint,
}

impl Penalty {
    fn inner_target(self, gap_limit: f64, columns: usize) -> f64 {
        if self.l2 > 0. {
            (0.5 * (gap_limit * self.l2 / columns.max(1) as f64).sqrt()).min(5e-10)
        } else {
            gap_limit.min(1e-10) * 0.15
        }
    }

    fn value(self, b: f64) -> f64 {
        self.l1 * b.abs() + 0.5 * self.l2 * b * b
    }
    fn correlation(self, g: f64) -> f64 {
        match self.constraint {
            Constraint::None => g.abs(),
            Constraint::Nonnegative => -g,
            Constraint::Nonpositive => g,
        }
    }
    fn excess(self, g: f64) -> f64 {
        (self.correlation(g) - self.l1).max(0.)
    }
    fn violation(self, b: f64, g: f64) -> f64 {
        if b == 0. {
            self.excess(g)
        } else {
            (g + self.l2 * b + self.l1.copysign(b)).abs()
        }
    }
    fn update(self, b: f64, g: f64, h: f64) -> f64 {
        let u = h * b - g;
        let shrunk = self.excess(-u);
        shrunk.copysign(u) / (h + self.l2)
    }
}

// Compensate the sums used for the intercept and the dual lower bound.
fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0., 0.);
    for x in values {
        let y = x - correction;
        let next = total + y;
        correction = (next - total) - y;
        total = next;
    }
    total
}

// Fixed lanes let LLVM vectorize reductions without reassociating the
// likelihood or the convergence checks.
#[inline]
fn reduce(x: &[f64], y: &[f64], term: impl Fn(f64, f64) -> f64) -> f64 {
    assert_eq!(x.len(), y.len());
    let (left, lt) = x.as_chunks::<8>();
    let (right, rt) = y.as_chunks::<8>();
    let mut a = [0.; 8];
    for (u, v) in left.iter().zip(right) {
        for k in 0..8 {
            a[k] += term(u[k], v[k]);
        }
    }
    for (k, (&u, &v)) in lt.iter().zip(rt).enumerate() {
        a[k] += term(u, v);
    }
    a.iter().sum()
}

#[inline]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    reduce(x, y, |a, b| a * b)
}

// Return an upper bound on the L1 change in the residual.
fn balance(r: &[f64], out: &mut [f64]) -> f64 {
    // Balance class masses to make the dual vector feasible for a free
    // intercept while staying inside each observation's entropy domain.
    let pos = sum(r.iter().copied().filter(|v| *v > 0.));
    let neg = -sum(r.iter().copied().filter(|v| *v < 0.));
    let mass = pos.min(neg);
    for (u, &v) in out.iter_mut().zip(r) {
        let total = if v > 0. { pos } else { neg };
        *u = if total > 0. { v * (mass / total) } else { 0. };
    }
    (pos - neg).abs()
}

fn dual_entropy(balanced: &[f64], weights: &[f64], scale: f64) -> f64 {
    sum(balanced.iter().zip(weights).map(|(&v, &w)| {
        let u = (v.abs() * scale / w).min(1.);
        if u > 0. && u < 1. {
            -w * (u * u.ln() + (1. - u) * (-u).ln_1p())
        } else {
            0.
        }
    }))
}

struct State {
    beta: Vec<f64>,
    intercept: f64,
    eta: Vec<f64>,
    residual: Vec<f64>,
    hessian: Vec<f64>,
    sign: Vec<f64>,
    w: Vec<f64>,
    loss: f64,
    norm: f64,
    intercept_grad: f64,
    curvature: f64,
}

impl State {
    // A fixed rounding floor can stop refinement too early when the
    // residuals are tiny. Both Newton methods use the same local scale.
    fn gradient_floor(&self) -> f64 {
        4. * f64::EPSILON * self.residual.iter().map(|x| x.abs()).sum::<f64>()
    }

    fn refresh(&mut self, x: &[Cow<'_, [f64]>], parallel: bool) -> Result<()> {
        self.eta.fill(self.intercept);
        self.norm = self.beta.iter().map(|b| b.abs()).sum();
        if x.len() <= 4096 {
            for (&b, col) in self.beta.iter().zip(x) {
                if b != 0. {
                    for (z, &v) in self.eta.iter_mut().zip(col.iter()) {
                        *z += b * v;
                    }
                }
            }
        } else {
            // Repeated amino-acid patterns can yield over a million nonzero
            // slopes. Keep compensated sums in feature order for each row.
            let add = |start: usize, rows: &mut [f64], correction: &mut [f64]| {
                for (&b, col) in self.beta.iter().zip(x) {
                    if b != 0. {
                        for ((z, c), &v) in rows.iter_mut().zip(&mut *correction).zip(&col[start..])
                        {
                            let y = b * v - *c;
                            let next = *z + y;
                            *c = (next - *z) - y;
                            *z = next;
                        }
                    }
                }
            };
            if parallel {
                const TILE: usize = 128;
                self.eta
                    .par_chunks_mut(TILE)
                    .enumerate()
                    .for_each(|(k, rows)| {
                        add(k * TILE, rows, &mut [0.; TILE]);
                    });
            } else {
                let mut correction = vec![0.; self.eta.len()];
                add(0, &mut self.eta, &mut correction);
            }
        }
        self.intercept_grad = 0.;
        self.curvature = 0.;
        self.loss = 0.;
        for i in 0..self.eta.len() {
            let t = self.sign[i] * self.eta[i];
            let e = (-t.abs()).exp();
            let p = 1. / (1. + e);
            self.loss += self.w[i] * (t.max(0.) + e.ln_1p());
            self.residual[i] = self.w[i] * self.sign[i] * if t > 0. { p } else { e * p };
            self.hessian[i] = self.w[i] * e * p * p;
            self.intercept_grad += self.residual[i];
            self.curvature += self.hessian[i];
        }
        ensure!(self.loss.is_finite(), "nonfinite logistic loss");
        Ok(())
    }

    fn primal(&self, pen: Penalty) -> f64 {
        self.loss + sum(self.beta.iter().map(|&b| pen.value(b)))
    }

    fn advance(&mut self, pen: Penalty, q: &Quadratic) -> Result<()> {
        let mut slope = self.intercept_grad * q.shift;
        for a in 0..self.beta.len() {
            let b = self.beta[a];
            slope += q.grad[a] * q.delta[a] + pen.value(b + q.delta[a]) - pen.value(b);
        }
        let before = self.primal(pen);
        let mut step = 1.;
        loop {
            let mut obj = 0.;
            for i in 0..self.eta.len() {
                let t = self.sign[i] * (self.eta[i] + step * q.change[i]);
                obj += self.w[i] * (t.max(0.) + (-t.abs()).exp().ln_1p());
            }
            obj += sum(self
                .beta
                .iter()
                .zip(&q.delta)
                .map(|(&b, &d)| pen.value(b + step * d)));
            if obj <= before + 1e-4 * step * slope + 1e-14 {
                break;
            }
            step *= 0.5;
            ensure!(step >= 1e-13, "proximal Newton line search failed");
        }
        self.intercept += step * q.shift;
        for a in 0..self.beta.len() {
            self.beta[a] += step * q.delta[a];
        }
        Ok(())
    }
}

/// Solver for this lambda, independent of earlier warm starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseMethod {
    ProxNewton,
    DualNewton,
    DualNewtonFallback,
}

impl SparseMethod {
    pub(crate) fn name(self, proximal_name: &'static str) -> &'static str {
        match self {
            Self::ProxNewton => proximal_name,
            Self::DualNewton => "dual_newton",
            Self::DualNewtonFallback => "dual_newton_fallback",
        }
    }
}

/// Exact nonzero slopes in ascending feature order. No vector of design
/// width is allocated unless the caller explicitly requests a dense model.
pub struct SparseModel {
    pub method: SparseMethod,
    pub intercept: f64,
    pub coefficients: Vec<(usize, f64)>,
    pub steps: usize,
    pub gradient: f64,
    pub certificate: Certificate,
}

// Retain the strongest violations with a deterministic column tie break.
// Discarding candidates affects only the next restricted solve. Every
// feature contributes to both certificates and is reconsidered next scan.
fn trim(candidates: &mut Vec<(usize, f64)>, cap: usize) {
    if candidates.len() > cap {
        candidates.select_nth_unstable_by(cap, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        candidates.truncate(cap);
    }
}

/// One path for a fixed design, alpha and sign constraint. Call solve in
/// descending order of summed-loss lambda to warm start subsequent fits.
pub struct SparsePath<'a, D: ColumnDesign> {
    x: &'a D,
    state: State,
    mass: f64,
    alpha: f64,
    constraint: Constraint,
    options: SparseOptions,
    previous: f64,
    adaptive: bool,
    columns: Vec<usize>,
    compact: dual::Compact,
    working: Vec<Cow<'a, [f64]>>,
    balanced: Vec<f64>,
    cached: Option<cache::Cache>,
    // Only the strongest violations for the next normalized L1 penalty.
    pending: Option<(f64, Vec<(usize, f64)>)>,
    stats: Certificate,
    history: ScanHistory,
    steps: usize,
}

impl<'a, D: ColumnDesign> SparsePath<'a, D> {
    pub fn new(
        x: &'a D,
        labels: &[bool],
        weights: &[f64],
        alpha: f64,
        constraint: Constraint,
        options: SparseOptions,
    ) -> Result<Self> {
        Self::with_scan(x, labels, weights, alpha, constraint, options, None)
    }

    pub(crate) fn with_scan(
        x: &'a D,
        labels: &[bool],
        weights: &[f64],
        alpha: f64,
        constraint: Constraint,
        options: SparseOptions,
        scan: Option<&Arc<DenseScan>>,
    ) -> Result<Self> {
        let n = x.rows();
        ensure!(
            labels.len() == n && weights.len() == n,
            "incompatible dimensions"
        );
        ensure!(
            alpha > 0. && alpha <= 1.,
            "sparse solver needs 0 < alpha <= 1"
        );
        options.validate()?;
        let mass = sum(weights.iter().copied());
        ensure!(mass > 0. && mass.is_finite(), "invalid weight sum");
        let w: Vec<_> = weights.iter().map(|v| v / mass).collect();
        ensure!(
            w.iter().all(|v| *v > 0. && v.is_finite()),
            "invalid normalized sample weight"
        );
        let class_mass = |class: bool| {
            sum(w
                .iter()
                .zip(labels)
                .filter(|(_, y)| **y == class)
                .map(|(&v, _)| v))
        };
        let (pos, neg) = (class_mass(true), class_mass(false));
        ensure!(pos > 0. && neg > 0., "both classes need positive mass");
        let intercept = if (pos - neg).abs() <= 32. * f64::EPSILON {
            0.
        } else {
            pos.ln() - neg.ln()
        };
        let sign = labels.iter().map(|&y| if y { -1. } else { 1. }).collect();
        let mut state = State {
            beta: vec![],
            intercept,
            eta: vec![0.; n],
            residual: vec![0.; n],
            hessian: vec![0.; n],
            sign,
            w,
            loss: 0.,
            norm: 0.,
            intercept_grad: 0.,
            curvature: 0.,
        };
        state.refresh(&[], false)?;
        let mut path = Self {
            x,
            state,
            mass,
            alpha,
            constraint,
            options,
            previous: f64::INFINITY,
            adaptive: false,
            columns: vec![],
            compact: dual::Compact::default(),
            working: vec![],
            balanced: vec![0.; n],
            pending: None,
            cached: x
                .cache_correlations()
                .then(|| cache::Cache::new(scan.cloned().unwrap_or_default())),
            stats: Certificate::default(),
            history: ScanHistory::default(),
            steps: 0,
        };
        path.refresh_scan(0.)?;
        Ok(path)
    }

    /// Smallest summed-loss lambda with all slopes zero. Compute it only at
    /// the intercept-only solution, respecting any sign restriction.
    pub fn lambda_max(&self) -> Result<f64> {
        let value = self.lambda_peak()? / self.alpha;
        ensure!(value.is_finite(), "invalid lambda_max");
        Ok(value)
    }

    pub(crate) fn lambda_peak(&self) -> Result<f64> {
        ensure!(
            self.previous.is_infinite(),
            "lambda_max requires a fresh path"
        );
        let mut maximum = 0_f64;
        let mut n = 0;
        let mut valid = true;
        let mut visit = |j: usize, g: f64, _: f64| {
            valid &= j == n && g.is_finite();
            n += 1;
            let magnitude = match self.constraint {
                Constraint::None => g.abs(),
                Constraint::Nonnegative => -g,
                Constraint::Nonpositive => g,
            };
            maximum = maximum.max(magnitude);
        };
        if let Some(cache) = &self.cached {
            for (j, &(g, h)) in cache.values.iter().enumerate() {
                visit(j, g, h);
            }
        } else {
            self.x
                .visit_correlations(&self.state.residual, &self.balanced, visit);
        }
        let value = maximum * self.mass;
        ensure!(
            valid && n == self.x.cols() && value.is_finite(),
            "invalid lambda_max scan"
        );
        Ok(value)
    }

    fn refresh_scan(&mut self, cutoff: f64) -> Result<()> {
        let r = &self.state.residual;
        balance(r, &mut self.balanced);
        if let Some(cache) = &mut self.cached {
            self.stats.scans += 1;
            ensure!(
                cache.refresh(self.x, &self.state, &self.balanced, &self.columns, cutoff),
                "incomplete or nonfinite gradient scan"
            );
        }
        Ok(())
    }

    fn scan(
        &mut self,
        pen: Penalty,
        cap: usize,
        next: Option<(f64, usize)>,
    ) -> Result<Option<Vec<(usize, f64)>>> {
        let mut candidates = vec![];
        let mut max = self.state.intercept_grad.abs();
        let mut total = max;
        let mut bound = pen.l1;
        let mut squared = 0.;
        let mut correction = 0.;
        let mut cursor = 0;
        let mut previous = None;
        let mut ahead = Vec::new();
        let (cut, limit) = next.unwrap_or((f64::INFINITY, 0));
        let mut seen = 0;
        let mut valid = true;
        let lasso_cutoff =
            (pen.l2 == 0. && self.cached.is_none()).then(|| std::cell::Cell::new(pen.l1.min(cut)));
        let mut emit = |j: usize, g: f64, h: f64| {
            valid &= j < self.x.cols()
                && previous.is_none_or(|p| j > p)
                && g.is_finite()
                && h.is_finite();
            previous = Some(j);
            seen += 1;
            let error = if self.columns.get(cursor) == Some(&j) {
                let b = self.state.beta[cursor];
                cursor += 1;
                pen.violation(b, g)
            } else {
                if limit > 0 {
                    let score = pen.correlation(g) - cut;
                    if score > 0. {
                        ahead.push((j, score));
                        if ahead.len() == 2 * limit {
                            trim(&mut ahead, limit);
                            // A later column must beat the kth score to enter
                            // the next set. Round down to preserve boundary ties
                            // and cap at the current L1 penalty for both checks.
                            if let Some(threshold) = &lasso_cutoff
                                && cut < pen.l1
                            {
                                let kth = ahead.iter().map(|v| v.1).fold(f64::INFINITY, f64::min);
                                let bound = cut + kth;
                                threshold
                                    .set((bound - 16. * f64::EPSILON * bound).min(pen.l1).max(cut));
                            }
                        }
                    }
                }
                let excess = pen.excess(g);
                if excess > 0. {
                    candidates.push((j, excess));
                    if candidates.len() == 2 * cap {
                        trim(&mut candidates, cap);
                    }
                }
                excess
            };
            max = max.max(error);
            total += error;
            if pen.l2 == 0. {
                bound = bound.max(pen.correlation(h));
            } else {
                let y = pen.excess(h).powi(2) - correction;
                let next = squared + y;
                correction = (next - squared) - y;
                squared = next;
            }
        };
        if let Some(cache) = &mut self.cached {
            cache.ensure_cutoff(
                self.x,
                &self.state.residual,
                &self.balanced,
                pen.l1.min(cut),
            );
            let threshold = pen.l1.min(cut);
            let mut active = self.columns.iter().copied().peekable();
            let mut omitted = 0;
            for (j, &(g, h)) in cache.values.iter().enumerate() {
                if active.peek() == Some(&j) {
                    active.next();
                } else if g.abs() < threshold && h.abs() < threshold {
                    omitted += 1;
                    continue;
                }
                emit(j, g, h);
            }
            seen += omitted;
        } else {
            self.stats.scans += 1;
            seen += self.x.visit_screened(
                GradientScan {
                    r: &self.state.residual,
                    dual: &self.balanced,
                    cutoff: pen.l1.min(cut),
                    lasso_cutoff: lasso_cutoff.as_ref(),
                    working: &self.columns,
                    history: &mut self.history,
                },
                emit,
            );
        }
        ensure!(
            valid && seen == self.x.cols() && cursor == self.columns.len(),
            "incomplete or nonfinite gradient scan"
        );
        let (scale, conjugate) = if pen.l2 == 0. {
            (pen.l1 / bound, 0.)
        } else {
            (1., 0.5 * squared / pen.l2)
        };
        let entropy = dual_entropy(&self.balanced, &self.state.w, scale);
        let objective = self.state.primal(pen);
        let gap = objective - entropy + conjugate;
        ensure!(
            gap.is_finite() && gap >= -1e-12,
            "invalid duality gap {gap}"
        );
        self.stats.kkt_max = max;
        self.stats.kkt_sum = total;
        self.stats.dual_gap = gap.max(0.);
        self.stats.objective = objective * self.mass;
        self.stats.working_set = self.columns.len();
        if gap <= self.options.gap_limit(objective) && max <= KKT_TOL {
            // If the next problem already meets KKT tolerance, keep its ordinary scan.
            if ahead.iter().any(|p| p.1 > KKT_TOL) {
                trim(&mut ahead, limit);
                self.pending = Some((cut, ahead));
            }
            return Ok(None);
        }
        trim(&mut candidates, cap);
        Ok(Some(candidates))
    }

    fn expand(&mut self, add: Vec<(usize, f64)>) {
        // Local coefficient order always follows sorted global indices.
        // Decode new columns once, retaining them for subsequent lambdas.
        let mut entries: Vec<_> = self
            .columns
            .drain(..)
            .zip(self.state.beta.drain(..))
            .zip(self.working.drain(..))
            .collect();
        for (j, _) in add {
            entries.push(((j, 0.), self.x.column(j)));
        }
        entries.sort_unstable_by_key(|&((j, _), _)| j);
        for ((j, b), col) in entries {
            self.columns.push(j);
            self.state.beta.push(b);
            self.working.push(col);
        }
        self.stats.expansions += 1;
    }

    pub fn solve(&mut self, lambda: f64) -> Result<Model> {
        let m = self.solve_sparse(lambda)?;
        let mut beta = vec![0.; self.x.cols()];
        for (j, b) in m.coefficients {
            beta[j] = b;
        }
        Ok(Model {
            intercept: m.intercept,
            beta,
            method: m.method.name("prox_newton"),
            steps: m.steps,
            gradient: m.gradient,
            certificate: Some(m.certificate),
        })
    }

    /// Linear predictors in input row order for the most recent solution.
    pub fn training_logits(&self) -> &[f64] {
        &self.state.eta
    }

    pub fn solve_sparse(&mut self, lambda: f64) -> Result<SparseModel> {
        self.solve_ahead(lambda, None)
    }

    // Only candidate scoring opts in. In particular, final/outer fits
    // and explicit grids keep their independent working-set policy.
    pub(crate) fn tune(&mut self) {
        self.adaptive = self.alpha < 1.;
    }

    pub(crate) fn resume(&mut self, intercept: f64, beta: &[(usize, f64)]) -> Result<()> {
        ensure!(
            self.adaptive && self.previous.is_infinite() && self.columns.is_empty(),
            "expected a fresh Elastic Net tuning path"
        );
        self.state.intercept = intercept;
        for &(j, b) in beta {
            ensure!(
                j < self.x.cols()
                    && self.columns.last().is_none_or(|&i| i < j)
                    && b.is_finite()
                    && b != 0.,
                "invalid Elastic Net checkpoint"
            );
            self.columns.push(j);
            self.working.push(self.x.column(j));
            self.state.beta.push(b);
        }
        // Only coefficients carry over. Rebuild all residuals and bounds
        // for this design and give the new path its own iteration budget.
        self.state.refresh(&self.working, false)?;
        self.refresh_scan(0.)
    }

    fn initial_method(&self) -> SparseMethod {
        if self.alpha < 1. && self.options.elastic_net == ElasticNetMethod::DualNewton {
            SparseMethod::DualNewton
        } else {
            SparseMethod::ProxNewton
        }
    }

    /// Reuse the final gradient for the next warm start. A different next
    /// penalty discards the hint. Only a fresh certificate can finish a fit.
    pub fn solve_ahead(&mut self, lambda: f64, next_lambda: Option<f64>) -> Result<SparseModel> {
        ensure!(
            lambda > 0. && lambda.is_finite() && lambda <= self.previous,
            "expected positive decreasing lambda"
        );
        let previous = std::mem::replace(&mut self.previous, lambda);
        let l = lambda / self.mass;
        let pen = Penalty {
            l1: l * self.alpha,
            l2: l * (1. - self.alpha),
            constraint: self.constraint,
        };
        ensure!(
            l.is_finite() && pen.l1 > 0. && (self.alpha == 1. || pen.l2 > 0.),
            "unrepresentable normalized penalty"
        );
        let p = self.x.cols();
        // A wide streamed Elastic Net fit can admit many equivalent
        // columns at once. Amortize the expensive full scans over batches.
        let mut cap = self.initial_cap();
        let wide = self.adaptive || cap == initial::WIDE_CAP;
        let mut target = f64::INFINITY;
        let mut rounds = 0;
        let mut method = self.initial_method();
        let next = next_lambda.map(|v| (v / self.mass * self.alpha, cap));
        let prior = self.pending.take().filter(|p| p.0 == pen.l1).map(|p| p.1);
        let mut candidates = match prior {
            Some(mut add) => {
                // The preceding scan used the preceding support size.
                trim(&mut add, cap);
                Some(add)
            }
            None => self.scan(pen, cap, next)?,
        };
        while let Some(add) = candidates {
            ensure!(
                rounds < 40,
                "unreachable solver tolerance at lambda {lambda}, gap {} (limit {}), KKT {} (limit {KKT_TOL})",
                self.stats.dual_gap,
                self.options.gap_limit(self.stats.objective / self.mass),
                self.stats.kkt_max
            );
            let saturated = wide && add.len() == cap;
            if !add.is_empty() {
                self.expand(add);
                cap = (cap * 2).min(p);
            } else if rounds > 0 {
                target *= 0.1;
            }
            // Guide the restricted solve with the current objective. Only
            // the global scan can certify the solution at its new objective.
            let limit = self.options.gap_limit(self.state.primal(pen));
            target = target.min(pen.inner_target(limit, p));
            let inner = if saturated {
                target.max(0.01 * pen.l1)
            } else {
                target
            };
            if method == SparseMethod::DualNewton {
                self.steps += 1;
                let start = dual::Start::new::<D>(
                    previous,
                    lambda,
                    self.adaptive && rounds == 0,
                    &self.state.beta,
                );
                let compact = if D::COMPACT_DUAL && self.adaptive {
                    self.compact.update(&self.columns, &self.working)
                } else {
                    None
                };
                if !dual::restricted(
                    &mut self.state,
                    dual::Working {
                        x: &self.working,
                        compact,
                    },
                    pen,
                    inner,
                    &mut self.stats.sweeps,
                    self.options.maxit,
                    start,
                )? {
                    // Keep all later expansions of this lambda on the
                    // proximal solver. Both methods share the path budget.
                    method = SparseMethod::DualNewtonFallback;
                }
            }
            if method != SparseMethod::DualNewton {
                self.restricted(pen, inner)?;
            }
            self.refresh_scan(next.map_or(pen.l1, |(cut, _)| cut.min(pen.l1)))?;
            rounds += 1;
            candidates = self.scan(pen, cap, next)?;
        }
        Ok(SparseModel {
            method,
            intercept: self.state.intercept,
            coefficients: self
                .columns
                .iter()
                .copied()
                .zip(self.state.beta.iter().copied())
                .filter(|&(_, b)| b != 0.)
                .collect(),
            steps: self.steps,
            gradient: self.stats.kkt_max * self.mass,
            certificate: self.stats,
        })
    }

    fn restricted(&mut self, pen: Penalty, target: f64) -> Result<()> {
        let x = &self.working;
        let mut q = Quadratic::new(x.len(), self.x.rows());
        let s = &mut self.state;
        let mut screen = (pen.l2 == 0.).then(|| GapSafe::new(x, &s.w));
        for iteration in 0.. {
            let mut error = s.intercept_grad.abs();
            if parallel_columns(x) {
                q.grad
                    .par_iter_mut()
                    .zip(x.par_iter())
                    .with_min_len(128)
                    .for_each(|(g, col)| *g = dot(col, &s.residual));
            } else {
                for (g, col) in q.grad.iter_mut().zip(x) {
                    *g = dot(col, &s.residual);
                }
            }
            for (&b, &g) in s.beta.iter().zip(&q.grad) {
                error = error.max(pen.violation(b, g));
            }
            let goal = if pen.l2 > 0. {
                target
            } else {
                target / (1. + s.norm)
            };
            if error <= goal.max(s.gradient_floor()) {
                return Ok(());
            }
            ensure!(s.curvature > 0., "vanishing logistic curvature");
            self.steps += 1;
            if let Some(rule) = &mut screen {
                rule.update(s, pen, &q.grad, &mut self.balanced);
            }
            q.center(s, x, screen.as_ref());
            let stop = (0.03 * goal).max((0.15 * error).min(0.05 * (pen.l1 + pen.l2)));
            let mut full = true;
            for pass in 0..100 {
                ensure!(
                    self.stats.sweeps < self.options.maxit,
                    "proximal Newton maxit exhausted"
                );
                self.stats.sweeps += 1;
                let worst = q.sweep(s, x, pen, full)?;
                // Strong correlations can hide large end-of-sweep residuals
                // behind small single-coordinate updates.
                if full && worst <= stop && (pen.l2 == 0. || q.kkt_satisfied(s, x, pen, stop)) {
                    break;
                }
                full = worst <= stop || (pass + 1) % 10 == 0;
                // With no L2 the active Hessian can be singular. Use the
                // guarded correction less often and keep pass 100 for exchange.
                let correct = if pen.l2 > 0. {
                    (pass + 1) % CG_SWEEP_INTERVAL == 0
                } else {
                    D::LASSO_CG && pass < 99 && (pass + 1) % 10 == 0
                };
                if correct {
                    q.cg_correction(s, x, pen, stop);
                    full = true;
                } else if pen.l2 == 0. && pass == 99 && iteration >= 5 {
                    q.exchange(s, x, pen, iteration);
                }
            }
            s.advance(pen, &q)?;
            s.refresh(x, false)?;
        }
        unreachable!()
    }
}

// Gap Safe for the current restricted LASSO only. Rebuild the mask
// every Newton step. The global KKT and gap checks always visit all columns.
struct GapSafe {
    norms: Vec<(f64, f64)>,
    skip: Vec<bool>,
}

impl GapSafe {
    fn new(x: &[Cow<'_, [f64]>], w: &[f64]) -> Self {
        let norms = x
            .iter()
            .map(|col| {
                let max_abs = col.iter().fold(0_f64, |a, v| a.max(v.abs()));
                let rms = reduce(col, w, |v, t| t * v * v).sqrt();
                (max_abs, rms)
            })
            .collect();
        Self {
            norms,
            skip: vec![false; x.len()],
        }
    }

    fn update(&mut self, s: &State, pen: Penalty, grad: &[f64], balanced: &mut [f64]) {
        debug_assert_eq!(pen.l2, 0.);
        self.skip.fill(false);
        let change = balance(&s.residual, balanced);
        // Balancing changes a correlation by at most ||x_j||∞ * change.
        // Bound both signs even for one-sided constraints. Columns need
        // not be standardized. Allow for rounding in sums and dot products.
        let guard = (s.w.len() as f64 + 32.) * 4. * f64::EPSILON;
        let bound = |j: usize| grad[j].abs() + self.norms[j].0 * (change + guard);
        let largest = (0..grad.len()).map(bound).fold(pen.l1, f64::max);
        let scale = pen.l1 / largest;
        let primal = s.primal(pen);
        let gap = primal - dual_entropy(balanced, &s.w, scale);
        if !gap.is_finite() || gap < -guard {
            return;
        }
        // Negative binary entropy has curvature >= 4/w_i. The optimum
        // is within sqrt(gap/2) of this feasible point in the 1/w norm.
        let radius = ((gap.max(0.) + guard * (1. + primal)) * 0.5).sqrt();
        for (j, skip) in self.skip.iter_mut().enumerate() {
            *skip = s.beta[j] == 0. && scale * bound(j) + self.norms[j].1 * radius + guard < pen.l1;
        }
    }
}

// The quadratic subproblem is centered under Newton weights to eliminate
// the free intercept. The original columns remain unchanged.
struct Quadratic {
    mean: Vec<f64>,
    diagonal: Vec<f64>,
    grad: Vec<f64>,
    delta: Vec<f64>,
    shift: f64,
    change: Vec<f64>,
    weighted: Vec<f64>,
    active: Vec<usize>,
}

// Keep small working sets serial. Parallel tasks own entire columns so
// the floating point order within every dot product stays unchanged.
fn parallel_columns(x: &[Cow<'_, [f64]>]) -> bool {
    x.len().saturating_mul(x.first().map_or(0, |v| v.len())) >= 500_000
        && rayon::current_num_threads() > 1
}

impl Quadratic {
    fn new(m: usize, n: usize) -> Self {
        Self {
            mean: vec![0.; m],
            diagonal: vec![0.; m],
            grad: vec![0.; m],
            delta: vec![0.; m],
            shift: 0.,
            change: vec![0.; n],
            weighted: vec![0.; n],
            active: Vec::new(),
        }
    }
    fn center(&mut self, s: &State, x: &[Cow<'_, [f64]>], screen: Option<&GapSafe>) {
        let compute = |(a, (mean, h)): (usize, (&mut f64, &mut f64))| {
            if screen.is_some_and(|rule| rule.skip[a]) {
                *h = 0.;
                return;
            }
            let mu = dot(&x[a], &s.hessian) / s.curvature;
            *mean = mu;
            *h = reduce(&x[a], &s.hessian, |v, h| h * (v - mu) * (v - mu));
        };
        if parallel_columns(x) {
            self.mean
                .par_iter_mut()
                .zip(&mut self.diagonal)
                .enumerate()
                .with_min_len(128)
                .for_each(compute);
        } else {
            self.mean
                .iter_mut()
                .zip(&mut self.diagonal)
                .enumerate()
                .for_each(compute);
        }
        self.delta.fill(0.);
        self.shift = -s.intercept_grad / s.curvature;
        self.change.fill(self.shift);
        for (v, &h) in self.weighted.iter_mut().zip(&s.hessian) {
            *v = h * self.shift;
        }
    }

    fn sweep(&mut self, s: &State, x: &[Cow<'_, [f64]>], pen: Penalty, full: bool) -> Result<f64> {
        let mut worst: f64 = 0.;
        // A partial LASSO sweep cannot activate a zero slope. Reuse the
        // previous full sweep's indices in column order, still skipping
        // any slopes that have since become zero. Rebuild on every full pass.
        let lasso = pen.l2 == 0.;
        let partial = lasso && !full;
        if lasso && full {
            self.active.clear();
        }
        let n = if partial { self.active.len() } else { x.len() };
        for i in 0..n {
            let a = if partial { self.active[i] } else { i };
            let col = &x[a];
            let b = s.beta[a] + self.delta[a];
            let h = self.diagonal[a];
            if (!full && b == 0.) || h + pen.l2 == 0. {
                continue;
            }
            let g = self.grad[a] + dot(col, &self.weighted);
            let now = pen.update(b, g, h);
            let diff = now - b;
            ensure!(diff.is_finite(), "nonfinite coordinate update");
            if diff != 0. {
                self.delta[a] = now - s.beta[a];
            }
            if lasso && full && s.beta[a] + self.delta[a] != 0. {
                self.active.push(a);
            }
            if diff == 0. {
                continue;
            }
            worst = worst.max(diff.abs() * (h + pen.l2));
            let mu = self.mean[a];
            self.shift -= mu * diff;
            for (((dz, w), &v), &hess) in self
                .change
                .iter_mut()
                .zip(&mut self.weighted)
                .zip(col.iter())
                .zip(&s.hessian)
            {
                *dz += diff * (v - mu);
                *w = hess * *dz;
            }
        }
        Ok(worst)
    }

    // Test the quadratic KKT residual with all coordinates at the same iterate.
    fn kkt_satisfied(&self, s: &State, x: &[Cow<'_, [f64]>], p: Penalty, tol: f64) -> bool {
        x.iter().enumerate().all(|(a, col)| {
            let g = self.grad[a] + dot(col, &self.weighted);
            p.violation(s.beta[a] + self.delta[a], g) <= tol
        })
    }

    // Newton correction on the current face of the L1 penalty, using
    // matrix-free CG. Only active columns are used in Hessian products.
    fn cg_correction(&mut self, s: &State, x: &[Cow<'_, [f64]>], p: Penalty, stop: f64) {
        let active: Vec<usize> = (0..x.len())
            .filter(|&a| s.beta[a] + self.delta[a] != 0.)
            .collect();
        let m = active.len();
        if m < 2 {
            return;
        }
        let rhs: Vec<_> = active
            .iter()
            .map(|&a| {
                let b = s.beta[a] + self.delta[a];
                -(self.grad[a] + dot(&x[a], &self.weighted) + p.l2 * b + p.l1.copysign(b))
            })
            .collect();

        // Solve for a change in the active slopes with the current signs.
        // If the quadratic is ill-conditioned, the CD iterate remains valid.
        let mut r = rhs.clone();
        let mut rr = dot(&r, &r);
        if rr <= stop * stop || !rr.is_finite() {
            return;
        }
        let mut direction = r.clone();
        let mut d = vec![0.; m];
        let mut h_direction = vec![0.; m];
        let mut z = vec![0.; s.eta.len()];
        // Centering removes the intercept for this Newton subproblem.
        // The Hessian action is Xc' H Xc v + l2 v, with diagonal H.
        let forward = |v: &[f64], z: &mut [f64]| {
            let mut shift = 0.;
            z.fill(0.);
            for (&a, &t) in active.iter().zip(v) {
                shift -= self.mean[a] * t;
                for (y, &f) in z.iter_mut().zip(x[a].iter()) {
                    *y += t * f;
                }
            }
            for y in z.iter_mut() {
                *y += shift;
            }
            shift
        };

        for _ in 0..CG_MAX_STEPS.min(m) {
            forward(&direction, &mut z);
            for (v, &h) in z.iter_mut().zip(&s.hessian) {
                *v *= h;
            }
            let total = z.iter().sum::<f64>();
            for ((v, &a), &e) in h_direction.iter_mut().zip(&active).zip(&direction) {
                *v = dot(&x[a], &z) - self.mean[a] * total + p.l2 * e;
            }
            let curvature = dot(&direction, &h_direction);
            if !curvature.is_finite() || curvature <= 0. {
                break;
            }
            let ratio = rr / curvature;
            for i in 0..m {
                d[i] += ratio * direction[i];
                r[i] -= ratio * h_direction[i];
            }
            let next = dot(&r, &r);
            if !next.is_finite() {
                return;
            }
            if next <= stop * stop {
                break;
            }
            for i in 0..m {
                direction[i] = r[i] + (next / rr) * direction[i];
            }
            rr = next;
        }

        // Stop each coordinate at zero to preserve its sign. Projection can
        // spoil descent, so check the slope and minimize on the segment.
        for (&a, t) in active.iter().zip(&mut d) {
            let b = s.beta[a] + self.delta[a];
            if (b + *t).is_sign_positive() != b.is_sign_positive() {
                *t = -b;
            }
        }
        let gain = dot(&rhs, &d);
        let shift = forward(&d, &mut z);
        let h = reduce(&z, &s.hessian, |y, h| h * y * y) + p.l2 * dot(&d, &d);
        if !gain.is_finite() || gain <= 0. || !h.is_finite() || h <= 0. {
            return;
        }
        let scale = (gain / h).min(1.);
        for (&a, &t) in active.iter().zip(&d) {
            self.delta[a] = ((s.beta[a] + self.delta[a]) + scale * t) - s.beta[a];
        }
        self.shift += scale * shift;
        for (i, v) in z.into_iter().enumerate() {
            self.change[i] += scale * v;
            self.weighted[i] = self.change[i] * s.hessian[i];
        }
    }

    // Highly correlated columns can exchange mass extremely slowly. After
    // stalled sweeps, minimize along a segment preserving signs and L1 norm.
    fn exchange(&mut self, s: &State, x: &[Cow<'_, [f64]>], pen: Penalty, iteration: usize) {
        let value = |a: usize| s.beta[a] + self.delta[a];
        let active: Vec<_> = (0..x.len()).filter(|&a| value(a) != 0.).collect();
        if active.len() < 2 {
            return;
        }
        let pivot = active[iteration % active.len()];
        let u = value(pivot);
        let centered = |a: usize, i: usize| value(a).signum() * (x[a][i] - self.mean[a]);
        let mut best = None;
        let mut gain = 0.;
        for &a in &active {
            if a == pivot {
                continue;
            }
            let v = value(a);
            let mut g = pen.l2 * (u.abs() - v.abs());
            let mut h = 2. * pen.l2;
            for i in 0..s.eta.len() {
                let d = centered(pivot, i) - centered(a, i);
                g += (s.residual[i] + self.weighted[i]) * d;
                h += s.hessian[i] * d * d;
            }
            if h == 0. {
                continue;
            }
            let t = (-g / h).clamp(-u.abs(), v.abs());
            let improvement = -t * (g + 0.5 * h * t);
            if improvement > gain {
                gain = improvement;
                best = Some((a, t));
            }
        }
        if let Some((a, t)) = best {
            let v = value(a);
            self.shift -= t * (u.signum() * self.mean[pivot] - v.signum() * self.mean[a]);
            for (i, d) in self.change.iter_mut().enumerate() {
                *d += t * (centered(pivot, i) - centered(a, i));
            }
            self.delta[pivot] = (u + u.signum() * t) - s.beta[pivot];
            self.delta[a] = (v - v.signum() * t) - s.beta[a];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Design;
    use faer::Mat;

    #[test]
    fn only_elastic_net_tuning_adapts_the_batch() -> Result<()> {
        let x = Mat::from_fn(128, 160, |i, j| ((i + j) % 3) as f64);
        let labels: Vec<_> = (0..128).map(|i| i % 2 == 0).collect();
        let make = |a| {
            SparsePath::new(
                &x,
                &labels,
                &[1.; 128],
                a,
                Constraint::None,
                Default::default(),
            )
        };
        let mut path = make(0.5)?;
        assert_eq!(path.initial_cap(), 32);
        path.tune();
        assert_eq!(path.initial_cap(), 128);
        let slopes: Vec<_> = (0..80).map(|j| (j, 0.01)).collect();
        path.resume(0., &slopes)?;
        assert_eq!(path.initial_cap(), 160);
        for (alpha, expected) in [(0.001, 8192), (0.99, 32), (1., 32)] {
            let mut p = make(alpha)?;
            p.tune();
            assert_eq!(p.initial_cap(), expected);
        }
        Ok(())
    }

    #[test]
    fn wide_tuning_certifies_repeated_columns_on_original_scale() -> Result<()> {
        // At logits ±log(3) each column has summed loss gradient -0.01.
        // Exercise a growing tuning set and the ordinary outer-fit path.
        struct Repeated(Mat<f64>);
        impl Design for Repeated {
            fn rows(&self) -> usize {
                self.0.nrows()
            }
            fn cols(&self) -> usize {
                self.0.ncols()
            }
            fn mul(&self, b: &[f64]) -> Vec<f64> {
                self.0.mul(b)
            }
            fn transpose_mul(&self, v: &[f64]) -> Vec<f64> {
                self.0.transpose_mul(v)
            }
        }
        impl ColumnDesign for Repeated {
            const COMPACT_DUAL: bool = true;
            fn column(&self, j: usize) -> Cow<'_, [f64]> {
                self.0.column(j)
            }
        }
        let x = Repeated(Mat::from_fn(4, 10_000, |i, _| {
            if i % 2 == 0 { -0.01 } else { 0.01 }
        }));
        for tune in [false, true] {
            let mut path = SparsePath::new(
                &x,
                &[false, true, false, true],
                &[1.; 4],
                0.5,
                Constraint::None,
                Default::default(),
            )?;
            if tune {
                path.tune();
            }
            let eta = 3f64.ln();
            let model = path.solve_sparse(0.01 / (0.5 + 0.5 * eta / 100.))?;
            assert_eq!(model.method, SparseMethod::DualNewton);
            assert_eq!(model.coefficients.len(), x.cols());
            assert!(model.certificate.dual_gap <= 1e-11);
            assert!(model.certificate.kkt_max <= KKT_TOL);
            for (&z, expected) in path.training_logits().iter().zip([-eta, eta, -eta, eta]) {
                assert!((z - expected).abs() < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn relative_gap_rejects_an_otherwise_acceptable_warm_start() -> Result<()> {
        let x = Mat::from_fn(2, 1, |i, _| if i == 0 { -1. } else { 1. });
        let opts = SparseOptions::default();
        let mut path = SparsePath::new(&x, &[false, true], &[1.; 2], 1., Constraint::None, opts)?;
        // For this design the optimal margin at normalized lambda p
        // is log((1 - p) / p). Start slightly above it.
        let p = 1e-8_f64;
        path.expand(vec![(0, 0.)]);
        path.state.beta[0] = (p.recip() - 1.).ln() + 4e-6;
        path.state.refresh(&path.working, false)?;
        path.refresh_scan(0.)?;
        let penalty = Penalty {
            l1: p,
            l2: 0.,
            constraint: Constraint::None,
        };
        assert!(path.scan(penalty, 1, None)?.is_some());
        assert!(path.stats.kkt_max <= KKT_TOL && path.stats.dual_gap < opts.thresh);
        assert!(path.stats.dual_gap > opts.relative_thresh * path.stats.objective / 2.);
        let cert = path.solve_sparse(2. * p)?.certificate;
        assert!(cert.dual_gap <= opts.relative_thresh * cert.objective / 2.);
        Ok(())
    }

    #[test]
    fn lasso_refines_small_residuals_until_the_global_gap_passes() -> Result<()> {
        // The exact margin is log(999) at a normalized penalty of 1e-7.
        // Just above it, the gradient error is below 4 eps but the large
        // coefficient makes the dual gap exceed the requested tolerance.
        let x = Mat::from_fn(2, 1, |i, _| if i == 0 { -1e-4 } else { 1e-4 });
        let mut path = SparsePath::new(
            &x,
            &[false, true],
            &[1.; 2],
            1.,
            Constraint::None,
            Default::default(),
        )?;
        let margin = 999_f64.ln();
        path.expand(vec![(0, 0.)]);
        path.state.beta[0] = (margin + 4e-9) / 1e-4;
        path.state.refresh(&path.working, false)?;
        path.refresh_scan(0.)?;
        let model = path.solve_sparse(2e-7)?;
        assert!(model.certificate.dual_gap <= path.options.thresh);
        assert!(model.certificate.kkt_max <= KKT_TOL);
        assert!((path.training_logits()[1] - margin).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn lasso_partial_sweeps_preserve_order_and_allow_reentry() -> Result<()> {
        let x = Mat::from_fn(6, 3, |i, j| {
            if i / 2 == j {
                (i % 2) as f64 * 2. - 1.
            } else {
                0.
            }
        });
        let mut p = SparsePath::new(
            &x,
            &[false, true, false, true, false, true],
            &[1.; 6],
            1.,
            Constraint::None,
            Default::default(),
        )?;
        p.expand(vec![(2, 1.), (0, 1.), (1, 1.)]);
        let (s, cols) = (&p.state, &p.working);
        let mut q = Quadratic::new(3, 6);
        let pen = Penalty {
            l1: 0.1,
            l2: 0.,
            constraint: Constraint::None,
        };
        q.center(s, cols, None);
        q.grad.copy_from_slice(&[-0.2, 0., 0.2]);
        q.sweep(s, cols, pen, true)?;
        assert_eq!(q.active, [0, 2]);
        q.grad.copy_from_slice(&[-0.25, 0.25, 0.]);
        q.sweep(s, cols, pen, false)?;
        assert_eq!(q.delta[1], 0.);
        assert_eq!(q.delta[2], 0.);
        let mut reference = Quadratic::new(3, 6);
        reference.center(s, cols, None);
        reference.grad.copy_from_slice(&[-0.2, 0., 0.2]);
        reference.sweep(s, cols, pen, true)?;
        reference.grad.clone_from(&q.grad);
        reference.active = (0..3).collect();
        reference.sweep(s, cols, pen, false)?;
        assert_eq!(q.delta, reference.delta);
        assert_eq!(q.weighted, reference.weighted);
        q.sweep(s, cols, pen, true)?;
        assert_eq!(q.active, [0, 1]);
        assert_ne!(q.delta[1], 0.);
        Ok(())
    }

    #[test]
    fn lower_unannounced_lambda_rechecks_screened_dense_gradients() -> Result<()> {
        let x = Mat::from_fn(4, 2, |i, j| [[-4., 4., 0., 0.], [0., 0., -1., 1.]][j][i]);
        for alpha in [0.5, 1.] {
            let path = || {
                SparsePath::new(
                    &x,
                    &[false, true, false, true],
                    &[1.; 4],
                    alpha,
                    Constraint::None,
                    Default::default(),
                )
            };
            let mut hinted = path()?;
            let mut direct = path()?;
            hinted.solve_ahead(3. / alpha, Some(2. / alpha))?;
            direct.solve_ahead(3. / alpha, Some(0.5 / alpha))?;
            assert_eq!(hinted.cached.as_ref().unwrap().values[1], (0., 0.));
            assert_ne!(direct.cached.as_ref().unwrap().values[1], (0., 0.));
            let a = hinted.solve_sparse(0.5 / alpha)?;
            let b = direct.solve_sparse(0.5 / alpha)?;
            assert_eq!(a.coefficients.len(), 2);
            assert_eq!(a.coefficients, b.coefficients);
            assert_eq!(a.certificate.dual_gap, b.certificate.dual_gap);
        }
        Ok(())
    }

    #[test]
    fn gap_safe_screened_coordinate_can_enter_at_a_smaller_lambda() {
        // Disjoint balanced pairs give independent slopes. At summed
        // lambda 3 the zero-slope correlations have magnitudes 4 and 2.
        let x = Mat::from_fn(4, 2, |i, j| [[-4., 4., 0., 0.], [0., 0., -2., 2.]][j][i]);
        let mut path = SparsePath::new(
            &x,
            &[false, true, false, true],
            &[1.; 4],
            1.,
            Constraint::None,
            Default::default(),
        )
        .unwrap();
        path.expand(vec![(0, 1.), (1, 0.5)]);
        let first = path.solve(3.).unwrap();
        assert!((first.beta[0] - (5_f64 / 3.).ln() / 4.).abs() < 1e-9);
        assert_eq!(first.beta[1], 0.);
        let mut screen = GapSafe::new(&path.working, &path.state.w);
        let grad = x.transpose_mul(&path.state.residual);
        let mut pen = Penalty {
            l1: 0.75,
            l2: 0.,
            constraint: Constraint::None,
        };
        screen.update(&path.state, pen, &grad, &mut path.balanced);
        assert_eq!(screen.skip, [false, true]);
        pen.l1 = 0.25;
        screen.update(&path.state, pen, &grad, &mut path.balanced);
        assert_eq!(screen.skip, [false, false]);
        let last = path.solve(1.).unwrap();
        assert!((last.beta[1] - 3_f64.ln() / 2.).abs() < 1e-9);
        assert!(last.certificate.unwrap().dual_gap <= 1e-11);
    }
}
