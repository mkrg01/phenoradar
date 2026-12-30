//! Dual feasibility and weighted entropy for binary logistic regression.

pub(crate) const ABSOLUTE_GAP: f64 = 1e-11;
pub(crate) const RELATIVE_GAP: f64 = 1e-8;

// Compensate the sums used for the intercept and the dual lower bound.
pub(crate) fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0., 0.);
    for x in values {
        let y = x - correction;
        let next = total + y;
        correction = (next - total) - y;
        total = next;
    }
    total
}

// Return an upper bound on the L1 change in the residual.
pub(crate) fn balance(r: &[f64], out: &mut [f64]) -> f64 {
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

pub(crate) fn dual_entropy(balanced: &[f64], weights: &[f64], scale: f64) -> f64 {
    sum(balanced.iter().zip(weights).map(|(&v, &w)| {
        let u = (v.abs() * scale / w).min(1.);
        if u > 0. && u < 1. {
            -w * (u * u.ln() + (1. - u) * (-u).ln_1p())
        } else {
            0.
        }
    }))
}
