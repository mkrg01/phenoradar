//! Solve a Gram Newton correction in the subspace orthogonal to the
//! unpenalized intercept. The enclosing solver still checks stationarity.
use crate::{
    config::RidgeMethod,
    matrix::{Design, dot},
};
use faer::Mat;

const AUTO_MIN_SAMPLES: usize = 256;
const MAX_ITERATIONS: usize = 64;

#[derive(Clone, Copy)]
pub(crate) enum CgAccuracy {
    Fixed,
    Adaptive,
}

impl CgAccuracy {
    // Squared relative CG tolerance. During tuning use a forcing term
    // based on the projected residual normalized by the curvature scale.
    // This only changes Newton directions, never the stationarity test.
    fn relative_squared(self, residual2: f64, curvature: f64) -> f64 {
        match self {
            Self::Fixed => 1e-20,
            Self::Adaptive => (residual2 / curvature).sqrt().clamp(1e-20, 1e-2),
        }
    }
}

#[test]
fn tuning_tightens_the_cg_tolerance_at_small_residuals() {
    let adaptive = CgAccuracy::Adaptive;
    assert_eq!(adaptive.relative_squared(4., 4.), 1e-2);
    assert!((adaptive.relative_squared(4e-18, 4.) - 1e-9).abs() < 1e-20);
    assert_eq!(adaptive.relative_squared(0., 4.), 1e-20);
    assert_eq!(CgAccuracy::Fixed.relative_squared(4., 4.), 1e-20);
}

impl RidgeMethod {
    pub(super) fn use_cg(self, rows: usize) -> bool {
        match self {
            Self::Auto => rows >= AUTO_MIN_SAMPLES,
            Self::Cholesky => false,
            Self::ProjectedCg => true,
        }
    }
}

// S = diag(s), da = S u. For H = S K S + λI the Newton equations are
// H u + s db = S⁻¹(r - λa), sᵀu = -sum(a). Start on the constraint,
// project each product, then recover db from the discarded component.
pub(super) fn step(
    gram: &Mat<f64>,
    a: &[f64],
    s: &[f64],
    r: &[f64],
    lambda: f64,
    accuracy: CgAccuracy,
    grouped: bool,
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let n = a.len();
    let denominator = dot(s, s);
    if !denominator.is_finite() || denominator <= 0. {
        return None;
    }
    let project = |v: &mut [f64]| {
        let component = dot(v, s) / denominator;
        for (x, &weight) in v.iter_mut().zip(s) {
            *x -= component * weight;
        }
        component
    };
    let multiply = |v: &[f64], out: &mut [f64]| {
        gram_product(gram, v, s, out, grouped);
        for i in 0..n {
            out[i] = out[i] * s[i] + lambda * v[i];
        }
    };
    let rhs: Vec<_> = (0..n).map(|i| (r[i] - lambda * a[i]) / s[i]).collect();
    let sum = a.iter().sum::<f64>();
    let mut u: Vec<_> = s.iter().map(|x| -sum * x / denominator).collect();
    let mut residual = vec![0.; n];
    multiply(&u, &mut residual);
    for i in 0..n {
        residual[i] = rhs[i] - residual[i];
    }
    project(&mut residual);
    let mut direction = residual.clone();
    let mut norm2 = dot(&residual, &residual);
    let relative2 = accuracy.relative_squared(norm2, denominator);
    let target = norm2 * relative2;
    let mut product = vec![0.; n];
    for _ in 0..MAX_ITERATIONS {
        if norm2 <= target {
            break;
        }
        multiply(&direction, &mut product);
        project(&mut product);
        let curvature = dot(&direction, &product);
        if !curvature.is_finite() || curvature <= 0. {
            return None;
        }
        let alpha = norm2 / curvature;
        for i in 0..n {
            u[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        let next = dot(&residual, &residual);
        let beta = next / norm2;
        for i in 0..n {
            direction[i] = residual[i] + beta * direction[i];
        }
        norm2 = next;
    }
    if !norm2.is_finite() || norm2 > target {
        return None;
    }

    // Correct constraint drift and verify the original system independently
    // of the CG recurrence. Reject unreliable steps before line search.
    let drift = (dot(&u, s) + sum) / denominator;
    for i in 0..n {
        u[i] -= s[i] * drift;
    }
    // Reuse the unscaled product from the independent check in the line search.
    let da: Vec<_> = u.iter().zip(s).map(|(x, w)| x * w).collect();
    let dz = gram.mul(&da);
    for i in 0..n {
        product[i] = rhs[i] - (dz[i] * s[i] + lambda * u[i]);
    }
    let db = project(&mut product);
    let error2 = dot(&product, &product);
    let rhs2 = dot(&rhs, &rhs);
    if !db.is_finite()
        || !error2.is_finite()
        || !rhs2.is_finite()
        || error2 > (4. * relative2).max(1e-14) * rhs2
    {
        return None;
    }
    Some((db, da, dz))
}

// Accumulate G diag(s) v in column order, including the last partial group.
fn gram_product(gram: &Mat<f64>, v: &[f64], s: &[f64], out: &mut [f64], grouped: bool) {
    out.fill(0.);
    let mut j = 0;
    if grouped {
        while j + 4 <= v.len() {
            let [a, b, c, d] = std::array::from_fn(|k| gram.col_as_slice(j + k));
            let [h, i, k, l] = std::array::from_fn(|t| v[j + t] * s[j + t]);
            for q in 0..out.len() {
                out[q] += a[q] * h;
                out[q] += b[q] * i;
                out[q] += c[q] * k;
                out[q] += d[q] * l;
            }
            j += 4;
        }
    }
    for index in j..v.len() {
        let factor = v[index] * s[index];
        for (dest, &k) in out.iter_mut().zip(gram.col_as_slice(index)) {
            *dest += factor * k;
        }
    }
}

#[test]
fn grouped_products_preserve_column_order() {
    for n in 1..=17 {
        let g = Mat::from_fn(n, n, |i, j| ((i + 2 * j) as f64).sin());
        let s: Vec<_> = (1..=n).map(|i| 1. / i as f64).collect();
        let v: Vec<_> = s.iter().copied().rev().collect();
        let mut expected = vec![0.; n];
        let mut got = vec![0.; n];
        gram_product(&g, &v, &s, &mut expected, false);
        gram_product(&g, &v, &s, &mut got, true);
        assert_eq!(expected, got);
    }
}
