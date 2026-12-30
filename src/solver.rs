//! Weighted binary logistic regression. The intercept is free. Lambda penalizes
//! the sum of weighted log losses, including for the sample-space solve.
mod packed_qr;
mod projected;
use crate::config::RidgeMethod;
use crate::duality::{ABSOLUTE_GAP, RELATIVE_GAP, balance, dual_entropy};
use crate::matrix::{ColumnDesign, Design, dot, mul_columns};
use crate::selection::cache::{Budget, Saved, matrix};
use anyhow::{Context, Result, ensure};
use faer::{
    Accum, Mat, MatRef, Par, Side,
    linalg::matmul::triangular::{
        BlockStructure::{Rectangular, TriangularLower},
        matmul,
    },
    prelude::Solve,
};
pub(crate) use projected::CgAccuracy;
use std::sync::{Arc, OnceLock};

// Cholesky reads only the lower triangle. Newton products with the sample
// Gram matrix, in contrast, need the reflected half too.
fn lower_gram(x: MatRef<'_, f64>) -> Mat<f64> {
    let mut gram = Mat::zeros(x.nrows(), x.nrows());
    matmul(
        &mut gram,
        TriangularLower,
        Accum::Replace,
        x,
        Rectangular,
        x.transpose(),
        Rectangular,
        1.,
        Par::Seq,
    );
    gram
}

fn sample_gram(x: &Mat<f64>) -> Mat<f64> {
    let mut gram = lower_gram(x.as_ref());
    for j in 0..x.nrows() {
        for i in 0..j {
            gram[(i, j)] = gram[(j, i)];
        }
    }
    gram
}

/// Summed primal objective and duality gap per unit of training weight.
/// Retain the certificate used for acceptance, including on QR retries.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FitQuality {
    pub objective: f64,
    pub weight_sum: f64,
    pub dual_gap: f64,
}

impl FitQuality {
    pub fn relative_gap(self) -> Option<f64> {
        let primal = self.objective / self.weight_sum;
        if primal > 0. {
            Some(self.dual_gap / primal)
        } else {
            None
        }
    }
}

pub struct Model {
    pub quality: FitQuality,
    pub intercept: f64,
    pub beta: Vec<f64>,
    pub steps: usize,
    pub gradient: f64,
    pub certificate: Option<crate::sparse::Certificate>,
    pub method: &'static str,
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

impl Model {
    pub fn predict(&self, x: &impl Design) -> Vec<f64> {
        self.logits(x).into_iter().map(sigmoid).collect()
    }

    pub fn logits(&self, x: &impl Design) -> Vec<f64> {
        add_intercept(x.mul(&self.beta), self.intercept)
    }
}

fn add_intercept(mut z: Vec<f64>, intercept: f64) -> Vec<f64> {
    for v in &mut z {
        *v += intercept;
    }
    z
}

// Coordinates are sample multipliers in Gram space, slopes in primal space.
// Only reuse them inside one path with an identical training design.
struct RidgePoint {
    a: Vec<f64>,
    b: f64,
    // Exact design product before adding the intercept, including at a warm start.
    z: Vec<f64>,
}

type RidgeStart = Option<RidgePoint>;

struct Loss<'a> {
    sign: &'a [f64],
    w: &'a [f64],
    lam: f64,
}

fn max_abs(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0, |a, b| {
        if b.is_finite() {
            a.max(b.abs())
        } else {
            f64::INFINITY
        }
    })
}

impl Loss<'_> {
    fn value(&self, z: &[f64], b: f64) -> f64 {
        z.iter()
            .enumerate()
            .map(|(i, u)| {
                let t = -self.sign[i] * (u + b);
                self.w[i] * (t.max(0.) + (-t.abs()).exp().ln_1p())
            })
            .sum()
    }
    fn residual(&self, z: &[f64], b: f64) -> Vec<f64> {
        z.iter()
            .enumerate()
            .map(|(i, u)| self.w[i] * self.sign[i] * sigmoid(-self.sign[i] * (u + b)))
            .collect()
    }
    fn gradient(&self, x: &impl Design, beta: &[f64], r: &[f64]) -> f64 {
        let g = x.transpose_mul(r);
        max_abs(
            g.iter()
                .zip(beta)
                .map(|(v, a)| v - self.lam * a)
                .chain([r.iter().sum()]),
        )
    }

    // The free intercept requires a balanced dual vector u. With K = XXᵀ,
    // ||Xᵀu||² = uᵀKu, so a Gram fit needs no additional feature scan.
    fn certify(
        &self,
        design: &impl Design,
        sample: bool,
        a: &[f64],
        z: &[f64],
        b: f64,
        residual: &[f64],
    ) -> Option<FitQuality> {
        let mut u = vec![0.; residual.len()];
        balance(residual, &mut u);
        let squared = if sample {
            dot(&u, &design.mul(&u))
        } else {
            let g = design.transpose_mul(&u);
            dot(&g, &g)
        };
        let primal = self.value(z, b) + 0.5 * self.lam * dot(a, if sample { z } else { a });
        let gap = primal - dual_entropy(&u, self.w, 1.) + 0.5 * squared / self.lam;
        // Ridge uses summed loss. Scale only the absolute limit by training
        // mass, and allow the same negative roundoff as the sparse solvers.
        let mass = self.w.iter().sum::<f64>();
        let limit = (ABSOLUTE_GAP * mass).min(RELATIVE_GAP * primal);
        (primal.is_finite()
            && primal >= 0.
            && mass.is_finite()
            && (-1e-12 * mass..=limit).contains(&gap))
        .then_some(FitQuality {
            objective: primal,
            weight_sum: mass,
            dual_gap: gap.max(0.) / mass,
        })
    }

    // Verify the expanded coefficients on the original design after QR.
    fn verify_qr(
        &self,
        x: &impl Design,
        beta: &[f64],
        b: f64,
    ) -> Result<(Vec<f64>, f64, FitQuality)> {
        let z = x.mul(beta);
        let r = self.residual(&z, b);
        let gradient = self.gradient(x, beta, &r);
        ensure!(
            gradient < gradient_tolerance(&r),
            "ridge failed original gradient check after QR"
        );
        let quality = self
            .certify(x, false, beta, &z, b, &r)
            .context("ridge failed original duality gap check after QR")?;
        Ok((z, gradient, quality))
    }

    // In sample space z = K a and beta = Xᵀ a. Eliminate the intercept
    // using two right-hand sides for (S K S + lambda I).
    fn sample_step(
        &self,
        k: &Mat<f64>,
        a: &[f64],
        s: &[f64],
        z: &[f64],
        r: &[f64],
    ) -> Result<(f64, Vec<f64>)> {
        let n = s.len();
        let mut h = Mat::zeros(n, n);
        for j in 0..n {
            for ((dest, &value), &si) in h.col_as_slice_mut(j)[j..]
                .iter_mut()
                .zip(&k.col_as_slice(j)[j..])
                .zip(&s[j..])
            {
                *dest = si * value * s[j];
            }
            h[(j, j)] += self.lam;
        }
        let mut u = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                s[i] * z[i] + r[i] / s[i]
            } else {
                s[i]
            }
        });
        h.llt(Side::Lower)
            .ok()
            .context("sample Hessian factorization")?
            .solve_in_place(&mut u);
        let db = dot(s, u.col_as_slice(0)) / dot(s, u.col_as_slice(1));
        let da = (0..n)
            .map(|i| s[i] * (u[(i, 0)] - db * u[(i, 1)]) - a[i])
            .collect();
        Ok((db, da))
    }

    fn primal_step(
        &self,
        x: &Mat<f64>,
        a: &[f64],
        s: &[f64],
        r: &[f64],
    ) -> Result<(f64, Vec<f64>)> {
        let p = a.len();
        let h = Mat::from_fn(s.len(), p + 1, |i, j| {
            if j == 0 { s[i] } else { s[i] * x[(i, j - 1)] }
        });
        let mut h = lower_gram(h.transpose().as_dyn_stride());
        let g = x.transpose_mul(r);
        let mut rhs = Mat::zeros(p + 1, 1);
        rhs[(0, 0)] = r.iter().sum();
        for j in 0..p {
            h[(j + 1, j + 1)] += self.lam;
            rhs[(j + 1, 0)] = g[j] - self.lam * a[j];
        }
        h.llt(Side::Lower)
            .ok()
            .context("feature Hessian factorization")?
            .solve_in_place(&mut rhs);
        Ok((rhs[(0, 0)], rhs.col_as_slice(0)[1..].to_owned()))
    }

    fn newton(
        &self,
        x: &Mat<f64>,
        gram: Option<&Mat<f64>>,
        method: RidgeMethod,
        start: &mut RidgeStart,
    ) -> Result<Model> {
        let limit = if gram.is_some() { GRAM_STEPS } else { 100 };
        let ((intercept, beta, steps, gradient, method), quality) = self.iterate(
            gram.unwrap_or(x),
            gram.map(|_| (method, CgAccuracy::Fixed, true)),
            limit,
            start,
            |a, b, r, steps, method| {
                // This inexpensive precheck only postpones slope recovery.
                let possible = gram.is_none()
                    || (r.iter().sum::<f64>().abs() < 1e-8
                        && max_abs(a.iter().zip(r).map(|(v, t)| self.lam * v - t)) < 1e-8);
                if possible {
                    let beta = if gram.is_some() {
                        x.transpose_mul(a)
                    } else {
                        a.to_vec()
                    };
                    let actual = self.residual(&x.mul(&beta), b);
                    let gradient = self.gradient(x, &beta, &actual);
                    if gradient < gradient_tolerance(&actual) {
                        return Some((b, beta, steps, gradient, method));
                    }
                }
                None
            },
        )?;
        Ok(Model {
            quality,
            certificate: None,
            intercept,
            beta,
            steps,
            gradient,
            method,
        })
    }

    // Dense and packed designs share Newton steps and backtracking. Their
    // stationarity checks differ because a packed X is never materialized.
    fn iterate<T>(
        &self,
        design: &Mat<f64>,
        gram_method: Option<(RidgeMethod, CgAccuracy, bool)>,
        limit: usize,
        start: &mut RidgeStart,
        accept: impl Fn(&[f64], f64, &[f64], usize, &'static str) -> Option<T>,
    ) -> Result<(T, FitQuality)> {
        let warm = start.is_some();
        let cg = gram_method.and_then(|(method, accuracy, grouped)| {
            method.use_cg(design.nrows()).then_some((accuracy, grouped))
        });
        let attempt = |start: &mut RidgeStart, cg| {
            self.iterate_once(design, gram_method.is_some(), cg, limit, start, &accept)
        };
        let mut result = attempt(start, cg);
        // A failed attempt consumes its warm start. Retry from zero
        // before switching algorithms or falling back to QR.
        if warm && result.is_err() {
            result = attempt(start, cg);
        }
        if cg.is_some() && result.is_err() {
            return attempt(start, None);
        }
        result
    }

    fn iterate_once<T>(
        &self,
        design: &Mat<f64>,
        sample: bool,
        cg: Option<(CgAccuracy, bool)>,
        limit: usize,
        start: &mut RidgeStart,
        accept: impl Fn(&[f64], f64, &[f64], usize, &'static str) -> Option<T>,
    ) -> Result<(T, FitQuality)> {
        let mut cg_steps = 0;
        let RidgePoint {
            mut a,
            mut b,
            mut z,
        } = start.take().unwrap_or_else(|| RidgePoint {
            a: vec![0.; design.ncols()],
            b: 0.,
            z: vec![0.; design.nrows()],
        });
        for steps in 0..=limit {
            let r = self.residual(&z, b);
            let method = if !sample {
                "primal"
            } else if cg_steps == 0 {
                "gram"
            } else if cg_steps == steps {
                "gram_projected_cg"
            } else {
                "gram_mixed"
            };
            if let Some(solution) = accept(&a, b, &r, steps, method)
                && let Some(quality) = self.certify(design, sample, &a, &z, b, &r)
            {
                *start = Some(RidgePoint { a, b, z });
                return Ok((solution, quality));
            }
            ensure!(
                steps < limit,
                "ridge gradient or duality gap did not converge within {limit} steps"
            );
            let s: Vec<_> = z
                .iter()
                .enumerate()
                .map(|(i, u)| {
                    let t = u + b;
                    (self.w[i] * (sigmoid(t) * sigmoid(-t)).max(f64::EPSILON)).sqrt()
                })
                .collect();
            let (db, da, dz) = if let Some((accuracy, grouped)) = cg
                && let Some(step) = projected::step(design, &a, &s, &r, self.lam, accuracy, grouped)
            {
                cg_steps += 1;
                step
            } else {
                let (db, da) = if sample {
                    self.sample_step(design, &a, &s, &z, &r)?
                } else {
                    self.primal_step(design, &a, &s, &r)?
                };
                let dz = design.mul(&da);
                (db, da, dz)
            };
            let penalty = if sample { &z } else { &a };
            let slope = self.lam * dot(&da, penalty) - dot(&r, &dz) - db * r.iter().sum::<f64>();
            let old = self.value(&z, b) + 0.5 * self.lam * dot(&a, penalty);
            let mut scale = 1.;
            loop {
                let advance = |u: &[f64], du: &[f64]| {
                    u.iter()
                        .zip(du)
                        .map(|(v, d)| v + scale * d)
                        .collect::<Vec<_>>()
                };
                let trial = advance(&a, &da);
                let scores = advance(&z, &dz);
                let intercept = b + scale * db;
                let obj = self.value(&scores, intercept)
                    + 0.5 * self.lam * dot(&trial, if sample { &scores } else { &trial });
                if obj.is_finite() && obj <= old + 1e-4 * scale * slope + 5e-14 * old.abs().max(1.)
                {
                    a = trial;
                    b = intercept;
                    // Preserve the original summation order for the stationarity check.
                    z = design.mul(&a);
                    break;
                }
                scale *= 0.5;
                ensure!(scale >= 1e-12, "ridge line search failed");
            }
        }
        unreachable!()
    }
}

const GRAM_STEPS: usize = 50;

fn gradient_tolerance(r: &[f64]) -> f64 {
    (1e-11 * r.iter().map(|v| v.abs()).sum::<f64>()).clamp(1e-17, 1e-10)
}

/// Path for a training Gram with a supplied bound on |X_ij|. The caller recovers slopes
/// with Xᵀa only for models that need feature-level outputs.
pub(crate) struct KernelPath<'a> {
    gram: &'a Mat<f64>,
    method: RidgeMethod,
    entry_bound: f64,
    sign: Vec<f64>,
    w: &'a [f64],
    start: RidgeStart,
}

pub(crate) enum RidgeSlopes<'a> {
    Dual(&'a [f64]),
    Primal(Vec<f64>),
}

pub(crate) struct KernelFit<'a> {
    pub method: &'static str,
    pub slopes: RidgeSlopes<'a>,
    pub intercept: f64,
    pub steps: usize,
    pub gradient_bound: f64,
    pub quality: FitQuality,
    pub logits: Vec<f64>,
}

impl<'a> KernelPath<'a> {
    pub fn new(
        gram: &'a Mat<f64>,
        labels: &[bool],
        w: &'a [f64],
        entry_bound: f64,
        method: RidgeMethod,
    ) -> Self {
        debug_assert_eq!(gram.shape(), (labels.len(), labels.len()));
        debug_assert_eq!(w.len(), labels.len());
        Self {
            gram,
            method,
            entry_bound,
            sign: labels.iter().map(|&y| if y { 1. } else { -1. }).collect(),
            w,
            start: RidgeStart::default(),
        }
    }

    pub fn solve(
        &mut self,
        x: &impl ColumnDesign,
        lam: f64,
        accuracy: CgAccuracy,
    ) -> Result<KernelFit<'_>> {
        self.solve_with(|| Ok(x), lam, accuracy)
    }

    // A cached Gram path only needs the original columns for a QR retry.
    pub(crate) fn solve_with<'x, X: ColumnDesign + 'x>(
        &mut self,
        design: impl FnOnce() -> Result<&'x X>,
        lam: f64,
        accuracy: CgAccuracy,
    ) -> Result<KernelFit<'_>> {
        let loss = Loss {
            sign: &self.sign,
            w: self.w,
            lam,
        };
        let check = |a: &[f64], _: f64, r: &[f64], steps: usize, method| {
            // ||Xᵀ(r - λa)||∞ ≤ max |X_ij| · ||r - λa||₁.
            // Tighten near separation, where tiny absolute residuals can
            // still shift held-out probabilities at weak penalties.
            let slopes = a
                .iter()
                .zip(r)
                .map(|(u, t)| (lam * u - t).abs())
                .sum::<f64>();
            let bound = (slopes * self.entry_bound).max(r.iter().sum::<f64>().abs());
            let tol = gradient_tolerance(r);
            (bound < tol).then_some((steps, bound, method))
        };
        let fit = loss.iterate(
            self.gram,
            Some((self.method, accuracy, X::GROUP_GRAM_COLUMNS)),
            GRAM_STEPS,
            &mut self.start,
            check,
        );
        let ((steps, gradient_bound, method), quality) = match fit {
            Ok(done) => done,
            Err(cause) => {
                return self
                    .solve_qr(design()?, lam)
                    .with_context(|| format!("Gram solve failed ({cause}) and QR retry failed"));
            }
        };
        let RidgePoint { a, b, z } = self.start.as_ref().unwrap();
        let mut logits = z.clone();
        for v in &mut logits {
            *v += b;
        }
        Ok(KernelFit {
            method,
            slopes: RidgeSlopes::Dual(a),
            intercept: *b,
            steps,
            gradient_bound,
            quality,
            logits,
        })
    }

    // Newton solves still warm-start in descending lambda order. Only the
    // X^T a products share a pass through the training data. Each lane
    // accumulates in the scalar dot product's original sample order.
    fn visit_dense(
        &mut self,
        train: &Mat<f64>,
        held: &Mat<f64>,
        path: &[Penalty],
        mut visit: impl FnMut(&[f64], Diagnostics, Resolved) -> Result<()>,
    ) -> Result<()> {
        const WIDTH: usize = 4;
        let mut dual = vec![[0.; WIDTH]; train.nrows()];
        let mut projected = vec![[0.; WIDTH]; train.ncols()];
        for batch in path.chunks(WIDTH) {
            let mut intercept = [0.; WIDTH];
            let mut quality = [FitQuality::default(); WIDTH];
            let mut primal: [Option<Vec<f64>>; WIDTH] = Default::default();
            for (k, penalty) in batch.iter().enumerate() {
                let model = self
                    .solve(train, penalty.lambda, CgAccuracy::Adaptive)
                    .with_context(|| format!("ridge lambda {}", penalty.lambda))?;
                intercept[k] = model.intercept;
                quality[k] = model.quality;
                match model.slopes {
                    RidgeSlopes::Dual(a) => {
                        for (row, &v) in dual.iter_mut().zip(a) {
                            row[k] = v;
                        }
                    }
                    // QR already returned slopes in feature space.
                    RidgeSlopes::Primal(beta) => primal[k] = Some(beta),
                }
            }
            if primal[..batch.len()].iter().any(Option::is_none) {
                for (j, column) in projected.iter_mut().enumerate() {
                    let mut sums = [-0.; WIDTH];
                    for (&v, a) in train.col_as_slice(j).iter().zip(&dual) {
                        for k in 0..WIDTH {
                            sums[k] += v * a[k];
                        }
                    }
                    *column = sums;
                }
            }
            for (k, &penalty) in batch.iter().enumerate() {
                let beta = primal[k]
                    .take()
                    .unwrap_or_else(|| projected.iter().map(|row| row[k]).collect());
                let logits = add_intercept(held.mul(&beta), intercept[k]);
                visit(
                    &logits,
                    Diagnostics {
                        sparse_null: false,
                        nonzero: reported_nonzero(beta.into_iter()),
                        quality: quality[k],
                        certificate: None,
                    },
                    Resolved::new(penalty, None)?,
                )?;
            }
        }
        Ok(())
    }
}

pub fn ridge(x: &Mat<f64>, labels: &[bool], weights: &[f64], lambda: f64) -> Result<Model> {
    RidgeProblem::new(x, labels, weights)?.solve(lambda)
}

/// All penalties for the same training design share one Gram matrix.
pub struct RidgeProblem<'a> {
    x: &'a Mat<f64>,
    sign: Vec<f64>,
    weights: &'a [f64],
    gram: Option<Arc<Mat<f64>>>,
    method: RidgeMethod,
}

impl<'a> RidgeProblem<'a> {
    pub fn new(x: &'a Mat<f64>, labels: &[bool], weights: &'a [f64]) -> Result<Self> {
        Self::with_method(x, labels, weights, RidgeMethod::Auto)
    }

    pub fn with_method(
        x: &'a Mat<f64>,
        labels: &[bool],
        weights: &'a [f64],
        method: RidgeMethod,
    ) -> Result<Self> {
        ensure!(
            x.nrows() == labels.len() && labels.len() == weights.len(),
            "incompatible dimensions"
        );
        ensure!(
            labels.contains(&true) && labels.contains(&false),
            "ridge needs both states"
        );
        ensure!(
            weights.iter().all(|t| t.is_finite() && *t > 0.),
            "invalid lambda or weight"
        );
        ensure!(
            (0..x.ncols()).all(|j| x.col_as_slice(j).iter().all(|t| t.is_finite())),
            "nonfinite feature"
        );
        Ok(Self {
            x,
            weights,
            sign: labels.iter().map(|&y| if y { 1. } else { -1. }).collect(),
            method,
            gram: (x.nrows() <= x.ncols() || method == RidgeMethod::ProjectedCg)
                .then(|| Arc::new(sample_gram(x))),
        })
    }
    pub fn solve(&self, lambda: f64) -> Result<Model> {
        self.solve_from(lambda, &mut RidgeStart::default())
    }

    fn solve_from(&self, lambda: f64, start: &mut RidgeStart) -> Result<Model> {
        ensure!(
            lambda.is_finite() && lambda > 0.,
            "invalid lambda or weight"
        );
        let loss = Loss {
            sign: &self.sign,
            w: self.weights,
            lam: lambda,
        };
        let x = self.x;
        let gram = self.gram.as_deref();
        let result = loss.newton(x, gram, self.method, start);
        if result.is_ok() || gram.is_none() {
            return result;
        }
        // Repeated rows can cause cancellation at small lambda. Xᵀ = QR,
        // beta = Qc preserves the penalty and permits a stable primal solve.
        let qr = x.transpose().qr();
        let mut model = loss.newton(
            &qr.thin_R().transpose().to_owned(),
            None,
            RidgeMethod::Cholesky,
            &mut RidgeStart::default(),
        )?;
        model.beta = qr.compute_thin_Q().mul(&model.beta);
        (_, model.gradient, model.quality) = loss.verify_qr(x, &model.beta, model.intercept)?;
        model.method = "qr";
        Ok(model)
    }
}

use crate::{
    config::{LambdaScale, Penalty, SolverOptions},
    features::Training,
    sparse::{DenseScan, SparseModel, SparsePath},
};

// The triangle is an exact copy, including the diagonal. Reconstruct a full
// matrix only when a later batch has a Ridge request on this training set.
enum CachedGram {
    Full(Arc<Mat<f64>>),
    Lower(Vec<f64>),
}
impl CachedGram {
    fn save<'b>(g: &Arc<Mat<f64>>, budget: &'b Budget, compact: bool) -> Option<Saved<'b, Self>> {
        if !compact {
            return budget.save(Self::Full(g.clone()), matrix(g));
        }
        let n = g.nrows();
        let len = n.checked_mul(n.checked_add(1)?)? / 2;
        let bytes = len.checked_mul(size_of::<f64>())?;
        if budget.available() < bytes {
            return None;
        }
        let mut v = Vec::with_capacity(len);
        for j in 0..n {
            v.extend_from_slice(&g.col_as_slice(j)[j..]);
        }
        let used = crate::selection::cache::allocation(&v);
        budget.save(Self::Lower(v), used)
    }
    fn restore(&self, n: usize) -> Arc<Mat<f64>> {
        match self {
            Self::Full(g) => g.clone(),
            Self::Lower(v) => {
                let mut g = Mat::zeros(n, n);
                let mut start = 0;
                for j in 0..n {
                    let end = start + n - j;
                    g.col_as_slice_mut(j)[j..].copy_from_slice(&v[start..end]);
                    start = end;
                    for i in 0..j {
                        g[(i, j)] = g[(j, i)];
                    }
                }
                Arc::new(g)
            }
        }
    }
}
#[test]
fn compact_gram_cache_tracks_bytes_and_exact_values() {
    let n = 37;
    let x = Mat::from_fn(n, 54, |i, j| ((3 * i + j * i + 2 * j) as f64).sin());
    let g = Arc::new(sample_gram(&x));
    let cap = n * n * size_of::<f64>() - 1;
    let b = Budget::new(cap);
    assert!(CachedGram::save(&g, &b, false).is_none());
    let stored = CachedGram::save(&g, &b, true).unwrap();
    let restored = stored.value.restore(n);
    for j in 0..n {
        for i in 0..n {
            assert_eq!(g[(i, j)].to_bits(), restored[(i, j)].to_bits());
        }
    }
    assert!(b.available() < cap / 2);
    drop(stored);
    assert_eq!(b.available(), cap);
    let b = Budget::new(matrix(&g) + size_of::<CachedGram>());
    let stored = CachedGram::save(&g, &b, false).unwrap();
    assert!(Arc::ptr_eq(&stored.value.restore(n), &g));
    assert_eq!(b.available(), 0);
}
/// Retain only immutable data from the same inner fit. No working sets,
/// coefficients or path-specific screening bounds survive an extension.
#[derive(Default)]
pub(crate) struct Prepared<'b> {
    gram: OnceLock<Saved<'b, CachedGram>>,
    scan: OnceLock<Saved<'b, Arc<DenseScan>>>,
}

impl Prepared<'_> {
    pub(crate) fn has_compact_gram(&self) -> bool {
        self.gram
            .get()
            .is_some_and(|saved| matches!(&saved.value, CachedGram::Lower(_)))
    }
}

/// Reuse the training design across model families. Materialize the Gram
/// matrix only when a ridge candidate actually needs it.
pub(crate) struct Problem<'a> {
    train: &'a Training,
    options: SolverOptions,
    ridge: Option<RidgeProblem<'a>>,
    scan: std::sync::Arc<DenseScan>,
}

#[derive(Clone, Copy)]
pub(crate) struct Resolved {
    pub requested: Penalty,
    pub lambda: f64,
    pub maximum: Option<f64>,
}

impl Resolved {
    fn new(requested: Penalty, maximum: Option<f64>) -> Result<Self> {
        Ok(Self {
            requested,
            lambda: requested.actual(maximum)?,
            maximum,
        })
    }
}

impl<'a> Problem<'a> {
    pub fn new(train: &'a Training, options: SolverOptions) -> Self {
        Self {
            train,
            options,
            ridge: None,
            scan: Default::default(),
        }
    }

    pub(crate) fn resume(
        train: &'a Training,
        options: SolverOptions,
        state: &Prepared<'_>,
        need_ridge: bool,
    ) -> Self {
        let mut p = Self::new(train, options);
        if need_ridge && let Some(g) = state.gram.get() {
            p.ridge = Some(RidgeProblem {
                x: &train.x,
                weights: &train.weights,
                method: options.ridge,
                sign: train
                    .labels
                    .iter()
                    .map(|&y| if y { 1. } else { -1. })
                    .collect(),
                gram: Some(g.value.restore(train.x.nrows())),
            });
        }
        if let Some(s) = state.scan.get() {
            p.scan = s.value.clone();
        }
        p
    }

    pub(crate) fn retain<'b>(&self, state: &Prepared<'b>, budget: &'b Budget, compact: bool) {
        if state.gram.get().is_none()
            && let Some(g) = self.ridge.as_ref().and_then(|r| r.gram.as_ref())
            && let Some(saved) = CachedGram::save(g, budget, compact)
        {
            let _ = state.gram.set(saved);
        }
        if state.scan.get().is_none()
            && let Some(bytes) = self.scan.retained_bytes()
            && let Some(saved) = budget.save(self.scan.clone(), bytes)
        {
            let _ = state.scan.set(saved);
        }
    }

    pub(crate) fn sparse_worker(&self) -> Self {
        Self {
            train: self.train,
            options: self.options,
            ridge: None,
            scan: self.scan.clone(),
        }
    }

    fn ridge(&mut self) -> Result<&RidgeProblem<'a>> {
        let fit = self.train;
        if self.ridge.is_none() {
            self.ridge = Some(RidgeProblem::with_method(
                &fit.x,
                &fit.labels,
                &fit.weights,
                self.options.ridge,
            )?);
        }
        Ok(self.ridge.as_ref().unwrap())
    }

    fn sparse(&self, p: Penalty) -> Result<SparsePath<'a, Mat<f64>>> {
        let fit = self.train;
        SparsePath::with_scan(
            &fit.x,
            &fit.labels,
            &fit.weights,
            p.alpha,
            p.constraint,
            self.options.sparse,
            Some(&self.scan),
        )
    }

    /// Fresh starts for the final/outer fits keep them independent of which
    /// other conditions were requested.
    pub fn solve(&mut self, p: Penalty) -> Result<(Resolved, Model)> {
        if p.alpha == 0. {
            Ok((Resolved::new(p, None)?, self.ridge()?.solve(p.lambda)?))
        } else {
            let mut path = self.sparse(p)?;
            let maximum = (p.scale == LambdaScale::Ratio)
                .then(|| path.lambda_max())
                .transpose()?;
            let resolved = Resolved::new(p, maximum)?;
            Ok((resolved, path.solve(resolved.lambda)?))
        }
    }

    /// The validation matrix is shared across all tuning paths. Project each
    /// sparse solution directly, retaining no coefficient grid.
    pub fn visit_validation(
        &mut self,
        path: &[Penalty],
        x: &Mat<f64>,
        continuation: crate::selection::continuation::Link<'_, '_>,
        mut visit: impl FnMut(&[f64], Diagnostics, Resolved) -> Result<()>,
    ) -> Result<()> {
        let p = path[0];
        let mut start = RidgeStart::default();
        let mut sparse = if p.alpha == 0. {
            // Expression rows have unit L2 norm or are zero. Certify
            // validation candidates in sample space as for packed inputs.
            // Still recover every slope for the reported support count.
            let fit = self.train;
            let ridge = self.ridge()?;
            if let Some(gram) = &ridge.gram {
                let mut solver =
                    KernelPath::new(gram, &fit.labels, &fit.weights, 1. + 1e-12, ridge.method);
                return solver.visit_dense(&fit.x, x, path, visit);
            }
            None
        } else {
            Some(self.sparse(p)?)
        };
        let maximum = if p.scale == LambdaScale::Ratio {
            Some(
                sparse
                    .as_ref()
                    .context("ratio requires sparse solver")?
                    .lambda_max()?,
            )
        } else {
            None
        };
        if let Some(s) = &mut sparse {
            continuation.prepare(s)?;
        }
        for (i, &candidate) in path.iter().enumerate() {
            debug_assert_eq!(candidate.alpha, p.alpha);
            debug_assert_eq!(candidate.constraint, p.constraint);
            let resolved = Resolved::new(candidate, maximum)?;
            let lambda = resolved.lambda;
            let (logits, diagnostics) = match &mut sparse {
                Some(s) => s
                    .solve_ahead(
                        lambda,
                        path.get(i + 1).map(|p| p.actual(maximum)).transpose()?,
                    )
                    .and_then(|m| {
                        let result = m.validation(x);
                        if i + 1 == path.len() {
                            continuation.save(&m)?;
                        }
                        Ok(result)
                    }),
                None => self
                    .ridge()?
                    .solve_from(lambda, &mut start)
                    .map(|m| (m.logits(x), m.diagnostics())),
            }
            .with_context(|| format!("{} alpha {} lambda {lambda}", p.name(), p.alpha))?;
            visit(&logits, diagnostics, resolved)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Diagnostics {
    // Exact sparse support, independent of the reporting threshold.
    pub sparse_null: bool,
    pub quality: FitQuality,
    pub nonzero: usize,
    pub certificate: Option<crate::sparse::Certificate>,
}

impl Model {
    pub(crate) fn diagnostics(&self) -> Diagnostics {
        Diagnostics {
            sparse_null: self.certificate.is_some() && self.beta.iter().all(|&b| b == 0.),
            nonzero: reported_nonzero(self.beta.iter().copied()),
            quality: self.quality,
            certificate: self.certificate,
        }
    }
}

// The reporting threshold never removes a slope from prediction.
pub(crate) fn is_reported_nonzero(value: f64) -> bool {
    value.abs() > 1e-12
}

pub(crate) fn reported_nonzero(beta: impl Iterator<Item = f64>) -> usize {
    beta.filter(|&b| is_reported_nonzero(b)).count()
}

impl SparseModel {
    fn validation(&self, x: &Mat<f64>) -> (Vec<f64>, Diagnostics) {
        let z = mul_columns(x, self.coefficients.iter().copied());
        let diagnostics = Diagnostics {
            sparse_null: self.coefficients.is_empty(),
            nonzero: reported_nonzero(self.coefficients.iter().map(|&(_, b)| b)),
            certificate: Some(self.certificate),
            quality: self.certificate.quality(),
        };
        (add_intercept(z, self.intercept), diagnostics)
    }
}

pub(crate) const DIAGNOSTIC_FIELDS: [&str; 19] = [
    "regularization",
    "alpha",
    "coefficient_constraint",
    "nonzero_ogs",
    "kkt_max",
    "kkt_sum",
    "dual_gap",
    "objective",
    "working_set_size",
    "gradient_scans",
    "sweeps",
    "expansions",
    "feature_weighting",
    "lambda_scale",
    "lambda_value",
    "lambda_max",
    "lambda_ratio",
    "weight_sum",
    "relative_gap",
];

impl Diagnostics {
    pub(crate) fn fields(
        self,
        resolved: Resolved,
        weighting: crate::config::ExpressionWeighting,
    ) -> impl serde::Serialize {
        let p = resolved.requested;
        let cert = self.certificate;
        (
            p.name(),
            p.alpha,
            p.constraint.name(),
            self.nonzero,
            cert.map(|c| c.kkt_max),
            cert.map(|c| c.kkt_sum),
            self.quality.dual_gap,
            self.quality.objective,
            cert.map(|c| c.working_set),
            cert.map(|c| c.scans),
            cert.map(|c| c.sweeps),
            cert.map(|c| c.expansions),
            (
                weighting.name(),
                p.scale.name(),
                p.lambda,
                resolved.maximum,
                resolved.maximum.map(|_| p.lambda),
                self.quality.weight_sum,
                self.quality.relative_gap(),
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Constraint;

    #[test]
    fn ridge_absolute_gap_is_per_unit_of_weight() {
        // A biased intercept on balanced zero rows has a gap of about b²/4
        // per unit weight after balancing the dual vector.
        let x = Mat::zeros(2, 1);
        for weight in [0.01, 100.] {
            let loss = Loss {
                sign: &[-1., 1.],
                w: &[weight; 2],
                lam: 1.,
            };
            let check = |b| {
                let z = [0.; 2];
                loss.certify(&x, false, &[0.], &z, b, &loss.residual(&z, b))
                    .is_some()
            };
            assert!(check(4e-6));
            assert!(!check(1e-5));
        }
    }

    #[test]
    fn ridge_relative_gap_rejects_small_absolute_errors_in_both_spaces() {
        // Choose lambda so that the optimum is exactly beta = 25. A 0.001
        // perturbation leaves an absolute gap below 1e-11 but fails the ratio.
        let sign = [-1., 1.];
        let x = Mat::from_fn(2, 1, |i, _| sign[i]);
        let gram = sample_gram(&x);
        let loss = Loss {
            sign: &sign,
            w: &[1.; 2],
            lam: 2. * sigmoid(-25.) / 25.,
        };
        for (beta, ok) in [(25., true), (25.001, false)] {
            let z = x.mul(&[beta]);
            let r = loss.residual(&z, 0.);
            let a = [-beta / 2., beta / 2.];
            assert_eq!(loss.certify(&x, false, &[beta], &z, 0., &r).is_some(), ok);
            assert_eq!(loss.certify(&gram, true, &a, &z, 0., &r).is_some(), ok);
        }
    }

    #[test]
    fn ridge_near_separation_refines_past_twenty_steps() -> Result<()> {
        let y = [false, true];
        let w = [1.; 2];
        let lam = 1e-11;
        // Padding by zero columns switches from feature to sample space.
        for cols in [1, 3] {
            let x = Mat::from_fn(2, cols, |i, j| if j == 0 { [-1., 1.][i] } else { 0. });
            let fit = ridge(&x, &y, &w, lam)?;
            assert!(fit.steps > 20);
            let beta = fit.beta[0];
            assert!((lam * beta - 2. * sigmoid(-beta)).abs() < 1e-17);
            assert!(fit.gradient < 1e-17);
            let gram = sample_gram(&x);
            let mut path = KernelPath::new(&gram, &y, &w, 1., RidgeMethod::Cholesky);
            let cached = path.solve(&x, lam, CgAccuracy::Adaptive)?;
            assert!(cached.gradient_bound < 1e-17);
            assert!((cached.logits[1] - beta).abs() < 1e-7);
        }
        Ok(())
    }

    #[test]
    fn cached_ridge_requests_columns_only_for_qr() -> Result<()> {
        let x = Mat::from_fn(6, 13, |i, j| ((3 * i + j * i + j) as f64).sin());
        let y = [true, false, true, false, true, false];
        let w = [1.; 6];
        let gram = sample_gram(&x);
        let mut path = KernelPath::new(&gram, &y, &w, 1., RidgeMethod::Cholesky);
        for lambda in [10., 1., 0.1] {
            let fit = path.solve_with(
                || -> Result<&Mat<f64>> { panic!("unnecessary design") },
                lambda,
                CgAccuracy::Adaptive,
            )?;
            assert!(matches!(fit.slopes, RidgeSlopes::Dual(_)));
        }
        // A non-positive Hessian forces a QR retry on the original columns.
        let invalid = Mat::from_fn(6, 6, |i, j| if i == j { -100. } else { 0. });
        let mut path = KernelPath::new(&invalid, &y, &w, 1., RidgeMethod::Cholesky);
        let mut requested = false;
        let fit = path.solve_with(
            || {
                requested = true;
                Ok(&x)
            },
            1.,
            CgAccuracy::Adaptive,
        )?;
        assert!(requested);
        assert!(matches!(fit.slopes, RidgeSlopes::Primal(_)));
        let reference = ridge(&x, &y, &w, 1.)?;
        for (a, b) in fit.logits.iter().zip(reference.logits(&x)) {
            assert!((a - b).abs() < 1e-8);
        }
        Ok(())
    }

    #[test]
    fn projected_step_returns_the_unscaled_line_search_product() {
        let x = Mat::from_fn(11, 17, |i, j| ((3 * i + 5 * j + i * j) as f64).sin());
        let k = sample_gram(&x);
        let s: Vec<_> = (1..=11).map(|i| (i as f64).sqrt() / 7.).collect();
        let a: Vec<_> = (0..11).map(|i| (i as f64 - 5.) / 100.).collect();
        let r: Vec<_> = (0..11).map(|i| (i as f64).cos() * 0.01).collect();
        for accuracy in [CgAccuracy::Fixed, CgAccuracy::Adaptive] {
            let (_, da, dz) = projected::step(&k, &a, &s, &r, 1., accuracy, true).unwrap();
            assert_eq!(dz, k.mul(&da));
        }
    }

    #[test]
    fn unresolved_projected_step_falls_back_to_cholesky() {
        let n = 100;
        let k = Mat::from_fn(n, n, |i, j| {
            if i == j {
                10f64.powf(5. * i as f64 / n as f64)
            } else {
                0.
            }
        });
        let s = vec![0.5; n];
        let a = vec![0.; n];
        let sign: Vec<_> = (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect();
        let w = vec![1.; n];
        let loss = Loss {
            sign: &sign,
            w: &w,
            lam: 0.1,
        };
        let r = loss.residual(&a, 0.);
        assert!(projected::step(&k, &a, &s, &r, 0.1, CgAccuracy::Fixed, false).is_none());
        let first = |method| {
            let step = std::cell::OnceCell::new();
            let result = loss.iterate(
                &k,
                Some((method, CgAccuracy::Fixed, true)),
                1,
                &mut RidgeStart::default(),
                |x, b, _, i, used| {
                    (i == 1).then(|| {
                        step.get_or_init(|| (x.to_vec(), b, used));
                    })
                },
            );
            // Capture the first step even though its gap precludes acceptance.
            assert!(result.is_err());
            step.into_inner().unwrap()
        };
        let got = first(RidgeMethod::ProjectedCg);
        assert_eq!(got.2, "gram");
        assert_eq!(got, first(RidgeMethod::Cholesky));
    }

    #[test]
    fn adaptive_cg_certifies_the_same_ridge_path_as_fixed_cg() -> Result<()> {
        let x = Mat::from_fn(80, 160, |i, j| 0.06 * (((i + 5) * (j + 1)) as f64).sin());
        let y: Vec<_> = (0..80).map(|i| i % 3 == 0).collect();
        let w: Vec<_> = (0..80).map(|i| (i % 5 + 1) as f64 / 3.).collect();
        let gram = sample_gram(&x);
        let path = || KernelPath::new(&gram, &y, &w, 1., RidgeMethod::ProjectedCg);
        let (mut fixed, mut adaptive) = (path(), path());
        for lambda in [1., 0.1, 0.001] {
            let a = fixed.solve(&x, lambda, CgAccuracy::Fixed)?;
            let b = adaptive.solve(&x, lambda, CgAccuracy::Adaptive)?;
            assert!(b.method.contains("cg") || b.method == "gram_mixed");
            assert!(b.gradient_bound < 1e-10);
            assert!((a.quality.objective - b.quality.objective).abs() < 1e-10);
            for (left, right) in a.logits.iter().zip(b.logits) {
                assert!((left - right).abs() < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn gram_and_hessian_triangles_match_dense_products() {
        for (n, p) in [(1, 3), (17, 29), (39, 7)] {
            let x = Mat::from_fn(n, p, |i, j| ((i * 11 + j * 7 + i * j) as f64).cos());
            let k = sample_gram(&x);
            let h = lower_gram(x.transpose().as_dyn_stride());
            let full = &x * x.transpose();
            let dense = x.transpose() * &x;
            for i in 0..n {
                for j in 0..=i {
                    assert_eq!(k[(i, j)], k[(j, i)]);
                    assert!((k[(i, j)] - full[(i, j)]).abs() < 1e-12);
                }
            }
            for i in 0..p {
                for j in 0..=i {
                    assert!((h[(i, j)] - dense[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn expression_lookahead_matches_dense_validation_and_diagnostics() {
        let x = Mat::from_fn(20, 73, |i, j| ((i * 7 + j * 13 + i * j) as f64).sin());
        let held = Mat::from_fn(7, 73, |i, j| ((i * 5 + j * 2) as f64).cos());
        let labels: Vec<_> = (0..20).map(|i| i % 3 == 0).collect();
        let weights: Vec<_> = (0..20).map(|i| 1. / (i % 5 + 1) as f64).collect();
        for alpha in [1., 0.5] {
            for sign in [
                Constraint::None,
                Constraint::Nonnegative,
                Constraint::Nonpositive,
            ] {
                let make = || {
                    SparsePath::new(&x, &labels, &weights, alpha, sign, Default::default()).unwrap()
                };
                let (mut dense, mut sparse) = (make(), make());
                let peak = dense.lambda_max().unwrap();
                let grid = [2., 1.5, 0.8, 0.2, 0.05].map(|r| peak * r);
                for (i, &l) in grid.iter().enumerate() {
                    let old = dense.solve(l).unwrap();
                    let fit = sparse.solve_ahead(l, grid.get(i + 1).copied()).unwrap();
                    let (logits, diag) = fit.validation(&held);
                    assert_eq!(logits, old.logits(&held));
                    assert_eq!(diag.nonzero, old.diagnostics().nonzero);
                    let (a, b) = (diag.certificate.unwrap(), old.certificate.unwrap());
                    assert_eq!(
                        (a.objective, a.kkt_max, a.dual_gap),
                        (b.objective, b.kkt_max, b.dual_gap)
                    );
                    assert_eq!(
                        (a.scans, a.expansions, a.sweeps),
                        (b.scans, b.expansions, b.sweeps)
                    );
                }
            }
        }
    }

    #[test]
    fn batched_ridge_validation_matches_scalar_paths_including_tails() -> Result<()> {
        let train = Mat::from_fn(23, 47, |i, j| {
            if j == 0 {
                1e-14
            } else {
                ((11 * i + 5 * j + i * j) as f64).sin() * 0.1
            }
        });
        let held = Mat::from_fn(5, 47, |i, j| ((3 * i + j) as f64).cos());
        let gram = sample_gram(&train);
        let labels: Vec<_> = (0..23).map(|i| i % 3 == 0).collect();
        let weights: Vec<_> = (0..23).map(|i| 0.2 + (i % 5) as f64).collect();
        let path = [10., 5., 2., 1., 0.5, 0.2, 0.1, 0.05, 0.02].map(|lambda| Penalty {
            lambda,
            scale: LambdaScale::Absolute,
            alpha: 0.,
            constraint: Constraint::None,
        });
        for method in [RidgeMethod::ProjectedCg, RidgeMethod::Cholesky] {
            let new = || KernelPath::new(&gram, &labels, &weights, 1., method);
            let mut reference = new();
            let expected = path
                .iter()
                .map(|p| -> Result<_> {
                    let fit = reference.solve(&train, p.lambda, CgAccuracy::Adaptive)?;
                    let beta = match fit.slopes {
                        RidgeSlopes::Dual(a) => train.transpose_mul(a),
                        RidgeSlopes::Primal(b) => b,
                    };
                    Ok((
                        add_intercept(held.mul(&beta), fit.intercept),
                        reported_nonzero(beta.into_iter()),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 9] {
                let mut i = 0;
                new().visit_dense(&train, &held, &path[..n], |logits, diag, resolved| {
                    assert_eq!(resolved.requested, path[i]);
                    assert_eq!(logits, expected[i].0);
                    assert_eq!(diag.nonzero, expected[i].1);
                    assert!(diag.certificate.is_none());
                    i += 1;
                    Ok(())
                })?;
                assert_eq!(i, n);
            }
        }
        Ok(())
    }

    #[test]
    fn validation_keeps_slopes_below_the_reporting_threshold() {
        let fit = SparseModel {
            method: crate::sparse::SparseMethod::ProxNewton,
            coefficients: vec![(1, 1e-13), (3, -0.5)],
            intercept: 0.25,
            steps: 0,
            gradient: 0.,
            certificate: Default::default(),
        };
        let held = Mat::from_fn(2, 4, |i, j| f64::from(j == 2 * i + 1));
        let (z, diag) = fit.validation(&held);
        assert_eq!(diag.nonzero, 1);
        assert_eq!(z, [0.25 + 1e-13, -0.25]);
    }

    #[test]
    fn ridge_reuses_only_matching_coordinates_and_retries_failed_starts() {
        let labels = [false, true, false, true, false, true];
        let weights = [1., 0.7, 1., 1., 0.2, 0.4];
        for p in [2, 12] {
            let x = Mat::from_fn(6, p, |i, j| ((3 * i + 7 * j) as f64).cos());
            let problem = RidgeProblem::new(&x, &labels, &weights).unwrap();
            let mut start = RidgeStart::default();
            for l in [10., 1., 0.1, 0.01] {
                let warm = problem.solve_from(l, &mut start).unwrap();
                let cold = problem.solve(l).unwrap();
                assert!(warm.gradient < 1e-10);
                assert!((warm.intercept - cold.intercept).abs() < 1e-8);
                assert!(
                    warm.beta
                        .iter()
                        .zip(&cold.beta)
                        .all(|(a, b)| (a - b).abs() < 1e-8)
                );
                let point = start.as_ref().unwrap();
                let design = problem.gram.as_deref().unwrap_or(&x);
                assert_eq!(point.z, design.mul(&point.a));
                let same = problem.solve_from(l, &mut start).unwrap();
                assert_eq!(same.steps, 0);
            }
            start.as_mut().unwrap().b = f64::INFINITY;
            let retry = problem.solve_from(0.001, &mut start).unwrap();
            let independent = problem.solve(0.001).unwrap();
            assert_eq!(retry.beta, independent.beta);
            assert_eq!(retry.intercept, independent.intercept);
        }
    }
}
