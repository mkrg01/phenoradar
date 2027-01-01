//! Shared path driver for candidate scoring, refits and explicit grids.
use super::DesignRef;
use super::{
    AminoDesign, Condition, Gram, KernelFit, KernelPath, LambdaScale, SolverOptions, SparsePath,
    Training,
};
use crate::{
    config::Regularization,
    matrix::Design,
    selection::continuation::Link,
    solver::CgAccuracy,
    sparse::{InitialScan, SparseModel},
};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::time::{Duration, Instant};

pub(super) struct Point {
    pub ai: usize,
    pub li: usize,
    pub lambda: f64,
    pub maximum: Option<f64>,
    pub elapsed: Duration,
    pub setup: Option<f64>,
}

pub(super) enum Solution<'a> {
    Ridge(KernelFit<'a>, &'a faer::Mat<f64>),
    Sparse(SparseModel, Vec<f64>),
}

/// Owned by a single training split and weighting. Different constraints
/// have different signed peaks and candidate rankings.
#[derive(Default)]
pub(super) struct Shared {
    pub gram: Option<Gram>,
    pub initial: Option<InitialScan>,
}

pub(super) struct Grid<'a, 'd> {
    x: DesignRef<'d>,
    data: &'a Training<'a>,
    arm: &'a Condition,
    options: SolverOptions,
    pub(super) order: Vec<usize>,
    pub(super) alpha_indices: Vec<usize>,
    peak: Option<f64>,
    initial: Option<&'a InitialScan>,
}

impl<'a, 'd: 'a> Grid<'a, 'd> {
    pub fn new(
        x: DesignRef<'d>,
        data: &'a Training<'a>,
        arm: &'a Condition,
        options: SolverOptions,
        initial: &'a mut Option<InitialScan>,
    ) -> Result<Self> {
        let scale = arm.lambda_scale;
        let mut grid = Self {
            x,
            data,
            arm,
            options,
            order: arm.lambda_order(),
            alpha_indices: (0..arm.alphas().len()).collect(),
            peak: None,
            initial: None,
        };
        if let Some(&alpha) = arm.alphas().iter().find(|&&a| a > 0.) {
            let matches = initial
                .as_ref()
                .is_some_and(|v| v.constraint == arm.coefficient_constraint);
            if !matches && (scale == LambdaScale::Ratio || arm.alphas().len() > 1) {
                *initial = Some(grid.path(alpha)?.initial_scan()?);
            }
            grid.initial = initial
                .as_ref()
                .filter(|v| v.constraint == arm.coefficient_constraint);
            if scale == LambdaScale::Ratio {
                grid.peak = grid.initial.map(|v| v.peak);
            }
        }
        Ok(grid)
    }

    pub(super) fn seeded(&self) -> bool {
        self.initial.is_some()
    }

    fn path(&self, alpha: f64) -> Result<SparsePath<'a, AminoDesign<'a>>> {
        SparsePath::new(
            (self.x)()?,
            &self.data.labels,
            &self.data.weights,
            alpha,
            self.arm.coefficient_constraint,
            self.options.sparse,
        )
    }

    pub fn visit(
        &self,
        gram: &mut Option<Gram>,
        tuning: Option<Link<'_, '_>>,
        mut emit: impl FnMut(Point, Solution<'_>) -> Result<()>,
    ) -> Result<()> {
        // Direct grids can mix Ridge with sparse paths in any order.
        // Selection already groups candidates by solver and lambda range.
        for indices in self
            .alpha_indices
            .chunk_by(|&i, &j| self.arm.kind(i) == self.arm.kind(j))
        {
            self.visit_group(indices, gram, tuning, &mut emit)?;
        }
        Ok(())
    }

    fn visit_group(
        &self,
        indices: &[usize],
        gram: &mut Option<Gram>,
        tuning: Option<Link<'_, '_>>,
        emit: &mut impl FnMut(Point, Solution<'_>) -> Result<()>,
    ) -> Result<()> {
        let report = tuning.is_none();
        if self.arm.kind(indices[0]) == Regularization::Ridge {
            let mut setup = None;
            if gram.is_none() {
                let start = Instant::now();
                *gram = Some((self.x)()?.gram_with_common(
                    &self.data.held_out,
                    None,
                    tuning.as_ref().map(Link::budget),
                )?);
                setup = Some(start.elapsed().as_secs_f64());
            }
            let accuracy = if tuning.is_some() {
                CgAccuracy::Adaptive
            } else {
                CgAccuracy::Fixed
            };
            let k = gram.as_ref().unwrap();
            let mut path = KernelPath::new(
                &k.train,
                &self.data.labels,
                &self.data.weights,
                k.entry_bound,
                self.options.ridge,
            );
            for &li in &self.order {
                let lambda = self.arm.lambdas()[li];
                let start = Instant::now();
                let m = path
                    .solve_with(self.x, lambda, accuracy)
                    .with_context(|| format!("ridge lambda={lambda}"))?;
                let point = Point {
                    ai: indices[0],
                    li,
                    lambda,
                    maximum: None,
                    elapsed: start.elapsed(),
                    setup: setup.take(),
                };
                emit(point, Solution::Ridge(m, &k.validation))?;
            }
            return Ok(());
        }

        // Each path owns decoded working columns. Cap concurrency independently
        // of grid length. Large explicit reports stream one model at a time.
        let mut width = rayon::current_num_threads().min(3);
        if report {
            let x = (self.x)()?;
            let bytes = x
                .cols()
                .saturating_mul(size_of::<(usize, f64)>())
                .saturating_add(x.rows() * size_of::<f64>())
                .saturating_mul(self.order.len());
            width = width.min(((256 << 20) / bytes.max(1)).max(1));
        }
        for batch in indices.chunks(width) {
            if let &[ai] = batch {
                self.sparse(ai, tuning, |point, m, z| {
                    emit(point, Solution::Sparse(m, z))
                })?;
            } else {
                let paths: Vec<_> = batch
                    .par_iter()
                    .map(|&ai| {
                        let mut fits = Vec::with_capacity(self.order.len());
                        self.sparse(ai, tuning, |point, m, z| {
                            fits.push((point, m, z));
                            Ok(())
                        })?;
                        Ok(fits)
                    })
                    .collect::<Result<_>>()?;
                for (point, m, z) in paths.into_iter().flatten() {
                    emit(point, Solution::Sparse(m, z))?;
                }
            }
        }
        Ok(())
    }

    fn sparse(
        &self,
        ai: usize,
        tuning: Option<Link<'_, '_>>,
        mut emit: impl FnMut(Point, SparseModel, Vec<f64>) -> Result<()>,
    ) -> Result<()> {
        let alpha = self.arm.alphas()[ai];
        let maximum = self.peak.map(|v| v / alpha);
        let mut path = self.path(alpha)?;
        let penalty = |&li: &usize| {
            self.arm
                .penalty(alpha, self.arm.lambdas()[li])
                .actual(maximum)
        };
        let mut seed = self.initial;
        let link = tuning.map(|t| t.at_alpha(ai));
        if let Some(t) = link
            && t.prepare(&mut path)?
        {
            seed = None;
        }
        for (i, &li) in self.order.iter().enumerate() {
            let lambda = penalty(&li)?;
            let start = Instant::now();
            let model = if let Some(initial) = seed
                && maximum.is_some()
                && self.arm.lambdas()[li] == 1.
                && let Some(model) = path.null_at_max(initial, lambda)
            {
                model
            } else {
                if let Some(initial) = seed.take() {
                    path.start_from(initial, lambda);
                }
                path.solve_ahead(lambda, self.order.get(i + 1).map(penalty).transpose()?)
                    .with_context(|| format!("alpha={alpha}, lambda={lambda}"))?
            };
            let point = Point {
                ai,
                li,
                lambda,
                maximum,
                elapsed: start.elapsed(),
                setup: None,
            };
            if i + 1 == self.order.len()
                && let Some(t) = link
            {
                t.save(&model)?;
            }
            let training = if tuning.is_none() {
                path.training_logits().to_vec()
            } else {
                Vec::new()
            };
            emit(point, model, training)?;
        }
        Ok(())
    }
}
