//! Operations shared by dense expression matrices and packed amino-acid columns.
use faer::Mat;

pub trait Design {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn mul(&self, beta: &[f64]) -> Vec<f64>;
    fn transpose_mul(&self, r: &[f64]) -> Vec<f64>;
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The same accumulation order for dense and sparse expression slopes.
pub(crate) fn mul_columns(x: &Mat<f64>, slopes: impl Iterator<Item = (usize, f64)>) -> Vec<f64> {
    let mut z = vec![0.; x.nrows()];
    for (j, b) in slopes {
        if b == 0. {
            continue;
        }
        for (v, &value) in z.iter_mut().zip(x.col_as_slice(j)) {
            *v += value * b;
        }
    }
    z
}

impl Design for Mat<f64> {
    fn rows(&self) -> usize {
        self.nrows()
    }
    fn cols(&self) -> usize {
        self.ncols()
    }
    fn mul(&self, beta: &[f64]) -> Vec<f64> {
        assert_eq!(self.ncols(), beta.len());
        mul_columns(self, beta.iter().copied().enumerate())
    }
    fn transpose_mul(&self, r: &[f64]) -> Vec<f64> {
        (0..self.ncols())
            .map(|j| dot(self.col_as_slice(j), r))
            .collect()
    }
}

/// State belongs to one solver path. Different alpha paths never share bounds.
#[derive(Default, Clone)]
pub(crate) struct ScanHistory {
    pub previous: Vec<f64>,
    pub bounds: Vec<Vec<f64>>,
}

#[doc(hidden)]
pub struct GradientScan<'a> {
    pub(crate) r: &'a [f64],
    pub(crate) dual: &'a [f64],
    pub(crate) cutoff: f64,
    // The serial candidate collector can raise this between packed
    // LASSO batches. Parallel workers only see a copy of the value.
    pub(crate) lasso_cutoff: Option<&'a std::cell::Cell<f64>>,
    pub(crate) working: &'a [usize],
    pub(crate) history: &'a mut ScanHistory,
}

#[derive(Clone, Copy)]
pub(crate) struct ResidualChange {
    factor: f64,
    radius: f64,
    slack: f64,
}

impl ResidualChange {
    // For either current vector v, |x'v| <= |c| |x'old| + ||x||_W ||v-c old||_{W^-1}.
    // Choose c by weighted least squares. The same bound must cover the
    // gradient and the balanced dual vector used by the certificate.
    pub fn new(old: &mut Vec<f64>, r: &[f64], dual: &[f64], w: &[f64]) -> Self {
        old.resize(r.len(), 0.);
        let inner = |x: &[f64]| {
            old.iter()
                .zip(x)
                .zip(w)
                .map(|((&a, &b), &weight)| a * b / weight)
                .sum::<f64>()
        };
        let denom = inner(old);
        let c = if denom > 0. { inner(r) / denom } else { 0. };
        let distance = |x: &[f64]| {
            old.iter()
                .zip(x)
                .zip(w)
                .map(|((&a, &b), &weight)| (b - c * a).powi(2) / weight)
                .sum::<f64>()
                .sqrt()
        };
        let (a, b) = (distance(r), distance(dual));
        old.copy_from_slice(r);
        let radius = if a.is_finite() && b.is_finite() {
            a.max(b)
        } else {
            f64::INFINITY
        };
        Self {
            factor: c.abs(),
            radius,
            slack: 128. * f64::EPSILON * (r.len() + 1) as f64,
        }
    }

    pub fn upper(self, previous: f64, norm: f64, entry_bound: f64) -> f64 {
        let bound = self.factor * previous + norm * self.radius;
        // Round conservatively. Only a strict comparison permits skipping.
        bound + self.slack * (bound + (1. + self.factor) * entry_bound)
    }
}

/// Dense matrices lend columns directly. A packed design can decode only
/// working columns and override the full scan to avoid dense conversion.
pub trait ColumnDesign: Design {
    /// Repeated values within a decoded column can be stored as sparse differences.
    const COMPACT_DUAL: bool = false;
    /// Try a safeguarded CG correction on the current LASSO face.
    const LASSO_CG: bool = false;
    /// Reuse one output tile across four columns in projected Ridge CG.
    const GROUP_GRAM_COLUMNS: bool = false;
    /// Dense expression columns benefit from low-rank dual CG preconditioning.
    const PRECONDITION_CG: bool = false;
    /// Rescale the dual warm start between decreasing Elastic Net penalties.
    const SCALE_DUAL_START: bool = false;

    fn column(&self, j: usize) -> std::borrow::Cow<'_, [f64]>;

    // Stream strictly increasing original indices, reporting omitted zero columns.
    fn visit_active(&self, r: &[f64], u: &[f64], emit: impl FnMut(usize, f64, f64)) -> usize {
        self.visit_correlations(r, u, emit);
        0
    }
    #[doc(hidden)]
    fn visit_screened(&self, scan: GradientScan<'_>, emit: impl FnMut(usize, f64, f64)) -> usize {
        self.visit_active(scan.r, scan.dual, emit)
    }
    // Small dense designs can reuse the last scan at a lambda transition.
    // Wide designs stream both correlations into the certificate instead.
    fn cache_correlations(&self) -> bool {
        false
    }

    fn correlations(&self, r: &[f64], dual: &[f64], g: &mut [f64], h: &mut [f64]) {
        self.visit_correlations(r, dual, |j, a, b| {
            g[j] = a;
            h[j] = b;
        });
    }

    /// Emit each column exactly once in increasing index order. A design
    /// can accumulate both dot products without materializing its columns.
    fn visit_correlations(&self, r: &[f64], dual: &[f64], mut emit: impl FnMut(usize, f64, f64)) {
        for j in 0..self.cols() {
            let x = self.column(j);
            let (a, b) = paired_dot(&x, r, dual);
            emit(j, a, b);
        }
    }
}
impl ColumnDesign for Mat<f64> {
    const LASSO_CG: bool = true;
    const GROUP_GRAM_COLUMNS: bool = true;
    const PRECONDITION_CG: bool = true;
    const SCALE_DUAL_START: bool = true;

    fn cache_correlations(&self) -> bool {
        true
    }
    fn column(&self, j: usize) -> std::borrow::Cow<'_, [f64]> {
        std::borrow::Cow::Borrowed(self.col_as_slice(j))
    }
}

// Independent accumulators permit SIMD without enabling fast-math or
// changing the accumulation order used by ridge.
pub(crate) fn paired_dot(x: &[f64], r: &[f64], v: &[f64]) -> (f64, f64) {
    assert_eq!(x.len(), r.len());
    assert_eq!(x.len(), v.len());
    let (xx, xt) = x.as_chunks::<8>();
    let (rr, rt) = r.as_chunks::<8>();
    let (vv, vt) = v.as_chunks::<8>();
    let mut a = [0.; 8];
    let mut b = [0.; 8];
    for ((col, r), v) in xx.iter().zip(rr).zip(vv) {
        for i in 0..8 {
            a[i] += col[i] * r[i];
            b[i] += col[i] * v[i];
        }
    }
    for i in 0..xt.len() {
        a[i] += xt[i] * rt[i];
        b[i] += xt[i] * vt[i];
    }
    (a.iter().sum(), b.iter().sum())
}

/// Population SD using the same weights as the fitted logistic loss.
pub(crate) fn weighted_sd(column: &[f64], weights: &[f64], sum: f64) -> f64 {
    debug_assert_eq!(column.len(), weights.len());
    // Shift first to preserve exact zeros for constant columns.
    let mean = column
        .iter()
        .zip(weights)
        .map(|(&x, &w)| w * (x - column[0]))
        .sum::<f64>()
        / sum;
    (column
        .iter()
        .zip(weights)
        .map(|(&x, &w)| w * ((x - column[0]) - mean).powi(2))
        .sum::<f64>()
        / sum)
        .sqrt()
}
