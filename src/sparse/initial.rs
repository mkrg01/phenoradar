//! Intercept-only screening shared by sparse paths on one packed design.
use super::{
    Certificate, ColumnDesign, Constraint, GradientScan, KKT_TOL, Penalty, ScanHistory,
    SparseModel, SparsePath, dual_entropy, trim,
};
use anyhow::{Result, ensure};

pub(super) const WIDE_CAP: usize = 8192;
const SMALL_CAP: usize = 32;
// Affects screening batches only. All candidates still need a global certificate.
const WIDE_DESIGN_COLUMNS: usize = 100_000;

pub(crate) struct InitialScan {
    pub constraint: Constraint,
    pub peak: f64,
    dual_peak: f64,
    truncated: bool,
    strongest: Vec<(usize, f64)>,
    history: ScanHistory,
}

impl<D: ColumnDesign> SparsePath<'_, D> {
    pub(super) fn initial_cap(&self) -> usize {
        if self.adaptive {
            // Allow larger batches for ridge-like penalties and for paths
            // with many nonzeros. This controls additions, not final support.
            let prior = self.state.beta.iter().filter(|&&b| b != 0.).count();
            let base = (self.x.rows() as f64 * (1. - self.alpha) / self.alpha).ceil() as usize;
            return base.max(2 * prior).clamp(SMALL_CAP, WIDE_CAP);
        }
        if self.cached.is_none() && self.x.cols() >= WIDE_DESIGN_COLUMNS && self.alpha < 1. {
            WIDE_CAP
        } else {
            SMALL_CAP
        }
    }

    /// Keep only the largest signed correlations and one extra boundary
    /// value. The peak is on the summed-loss scale, before dividing by alpha.
    pub(crate) fn initial_scan(mut self) -> Result<InitialScan> {
        ensure!(
            self.previous.is_infinite() && self.cached.is_none(),
            "expected a fresh streamed path"
        );
        let cap = if self.x.cols() >= WIDE_DESIGN_COLUMNS {
            WIDE_CAP
        } else {
            SMALL_CAP
        } + 1;
        let mut strongest = Vec::with_capacity((2 * cap).min(self.x.cols()));
        let mut floor = 0.;
        let mut dual_peak = 0_f64;
        let mut last = None;
        let mut seen = 0;
        let mut valid = true;
        let pen = Penalty {
            l1: 0.,
            l2: 0.,
            constraint: self.constraint,
        };
        let omitted = self.x.visit_screened(
            GradientScan {
                lasso_cutoff: None,
                r: &self.state.residual,
                dual: &self.balanced,
                cutoff: 0.,
                working: &[],
                history: &mut self.history,
            },
            |j, g, h| {
                valid &= j < self.x.cols()
                    && last.is_none_or(|k| k < j)
                    && g.is_finite()
                    && h.is_finite();
                last = Some(j);
                seen += 1;
                dual_peak = dual_peak.max(pen.correlation(h));
                let score = pen.correlation(g);
                // Equal scores arriving later have larger column indices.
                if score > floor {
                    strongest.push((j, score));
                    if strongest.len() == 2 * cap {
                        trim(&mut strongest, cap);
                        floor = strongest.iter().map(|v| v.1).fold(f64::INFINITY, f64::min);
                    }
                }
            },
        );
        trim(&mut strongest, cap);
        strongest.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let peak = strongest.first().map_or(0., |v| v.1 * self.mass);
        ensure!(
            valid && seen + omitted == self.x.cols() && peak.is_finite(),
            "invalid initial gradient scan"
        );
        Ok(InitialScan {
            constraint: self.constraint,
            peak,
            dual_peak,
            truncated: strongest.len() == cap,
            strongest,
            history: self.history,
        })
    }

    /// At the exact ratio endpoint, the global scan for lambda_max already
    /// covers every column at this intercept. Leave the path fresh so the
    /// first smaller penalty can use the same initial working set as usual.
    pub(crate) fn null_at_max(&self, scan: &InitialScan, lambda: f64) -> Option<SparseModel> {
        debug_assert!(self.previous.is_infinite() && self.cached.is_none());
        debug_assert_eq!(scan.constraint, self.constraint);
        let l = lambda / self.mass;
        let cut = l * self.alpha;
        if lambda != scan.peak / self.alpha
            || !cut.is_normal()
            || (self.alpha < 1. && l * (1. - self.alpha) == 0.)
        {
            return None;
        }
        // Rounding in the conversion back to the normalized penalty can
        // leave small violations. Fall back if an omitted tie could contribute.
        let mut max = self.state.intercept_grad.abs();
        let mut total = max;
        for &(_, score) in &scan.strongest {
            if score <= cut {
                break;
            }
            max = max.max(score - cut);
            total += score - cut;
        }
        if max > KKT_TOL || (scan.truncated && scan.strongest.last().is_some_and(|v| v.1 > cut)) {
            return None;
        }
        // Scaling the balanced dual into the L1 constraint makes the
        // conjugate penalty zero for both LASSO and Elastic Net.
        let scale = cut / scan.dual_peak.max(cut);
        let gap = self.state.loss - dual_entropy(&self.balanced, &self.state.w, scale);
        if !(-1e-12..=self.options.gap_limit(self.state.loss)).contains(&gap) {
            return None;
        }
        Some(SparseModel {
            method: self.initial_method(),
            intercept: self.state.intercept,
            coefficients: Vec::new(),
            steps: 0,
            gradient: max * self.mass,
            certificate: Certificate {
                objective: self.state.loss * self.mass,
                weight_sum: self.mass,
                dual_gap: gap.max(0.),
                kkt_max: max,
                kkt_sum: total,
                scans: 1,
                ..Certificate::default()
            },
        })
    }

    /// Seed the restricted solve. Later fits still require a global certificate.
    pub(crate) fn start_from(&mut self, scan: &InitialScan, lambda: f64) {
        debug_assert!(self.previous.is_infinite() && self.cached.is_none());
        debug_assert_eq!(scan.constraint, self.constraint);
        let cut = lambda / self.mass * self.alpha;
        let top = &scan.strongest;
        if top.first().is_none_or(|v| v.1 - cut <= KKT_TOL) {
            return;
        }
        let cap = self.initial_cap();
        // Small streamed designs retain only SMALL_CAP + 1 scores.
        // A wider tuning batch may need candidates beyond that prefix.
        if scan.truncated && top.len() <= cap && top.last().is_some_and(|v| v.1 > cut) {
            return;
        }
        // Subtraction can turn distinct correlations into ties. A boundary
        // tie needs the global index tie-break from an ordinary scan.
        if top.len() > cap && top[cap].1 > cut && top[cap - 1].1 - cut == top[cap].1 - cut {
            return;
        }
        let add = top
            .iter()
            .take(cap)
            .take_while(|v| v.1 > cut)
            .map(|v| (v.0, v.1 - cut))
            .collect();
        self.pending = Some((cut, add));
        self.history.clone_from(&scan.history);
        self.stats.scans += 1;
    }
}

impl InitialScan {
    pub(crate) fn bytes(&self) -> usize {
        use crate::selection::cache::allocation;
        allocation(&self.strongest)
            + allocation(&self.history.previous)
            + allocation(&self.history.bounds)
            + self.history.bounds.iter().map(allocation).sum::<usize>()
    }
}
