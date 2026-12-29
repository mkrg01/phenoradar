//! Certified endpoints for descending Elastic Net tuning paths. One store
//! belongs to exactly one training set, including its eligibility mask.
use super::{
    cache::{Budget, Saved, allocation},
    search::{Batch, Request, lookahead},
};
use crate::{
    config::{Condition, LambdaSearch, Regularization, Selection},
    matrix::ColumnDesign,
    sparse::{SparseModel, SparsePath},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    sync::{Arc, Mutex},
};
use tempfile::{NamedTempFile, TempPath};

// Different initial grids can eventually request the same extension values.
// Include their lineage in the path registry so they don't share iterates.
// Coalesce duplicate conditions, independent of their display names.
pub(crate) fn chain<W: PartialEq>(
    req: Request,
    arms: &[Condition<W>],
    opt: &Selection,
) -> Option<Request> {
    let a = &arms[req.arm];
    if a.kind(req.ai) != Regularization::ElasticNet
        || opt.lambda_search != LambdaSearch::Auto
        || req.step > 0
        || a.lambdas().len() < 2
        || opt.max_lambda_extensions == 0
    {
        return None;
    }
    let arm = arms[..req.arm]
        .iter()
        .position(|b| {
            b.regularization == a.regularization
                && b.feature_weighting == a.feature_weighting
                && b.training_subset_col == a.training_subset_col
                && b.coefficient_constraint == a.coefficient_constraint
                && b.lambda_scale == a.lambda_scale
                && b.alphas() == a.alphas()
                && b.lambda.intervals_per_decade() == a.lambda.intervals_per_decade()
                && b.lambdas() == a.lambdas()
        })
        .unwrap_or(req.arm);
    Some(Request { arm, ..req })
}

type Slopes = Vec<(usize, f64)>;

enum Endpoint<'b> {
    Memory(Saved<'b, (f64, Slopes)>),
    // Keep the same floating-point path even when cache_mib is zero.
    // Close the file between rounds and unlink it on consume or drop.
    Disk(f64, usize, TempPath),
}
impl<'b> Endpoint<'b> {
    fn new(budget: &'b Budget, model: &SparseModel) -> Result<Self> {
        let b = model.intercept;
        let slopes = &model.coefficients;
        let bytes = allocation(slopes);
        if bytes <= budget.available()
            && let Some(saved) = budget.save((b, slopes.clone()), bytes)
        {
            return Ok(Self::Memory(saved));
        }
        let mut tmp = NamedTempFile::new().context("create temporary Elastic Net checkpoint")?;
        let mut out = BufWriter::new(&mut tmp);
        for &(j, v) in slopes {
            out.write_all(&j.to_ne_bytes())?;
            out.write_all(&v.to_ne_bytes())?;
        }
        out.flush()?;
        drop(out);
        Ok(Self::Disk(b, slopes.len(), tmp.into_temp_path()))
    }

    fn resume(&self, path: &mut SparsePath<'_, impl ColumnDesign>) -> Result<()> {
        match self {
            Self::Memory(saved) => path.resume(saved.value.0, &saved.value.1),
            Self::Disk(b, n, file) => {
                let mut input = BufReader::new(File::open(file)?);
                let mut slopes = Vec::with_capacity(*n);
                for _ in 0..*n {
                    let mut j = [0; size_of::<usize>()];
                    let mut v = [0; size_of::<f64>()];
                    input.read_exact(&mut j)?;
                    input.read_exact(&mut v)?;
                    slopes.push((usize::from_ne_bytes(j), f64::from_ne_bytes(v)));
                }
                path.resume(*b, &slopes)
            }
        }
    }
}

pub(crate) struct Checkpoints<'b> {
    budget: &'b Budget,
    next: Mutex<BTreeMap<Request, Arc<Endpoint<'b>>>>,
}
impl<'b> Checkpoints<'b> {
    pub fn new(budget: &'b Budget) -> Self {
        Self {
            budget,
            next: Mutex::default(),
        }
    }
    /// The fold owner calls this once per round, outside parallel alpha solves.
    /// Preserve both in-memory and on-disk endpoints until the whole batch
    /// succeeds. Retry just the requested paths on any speculative error.
    pub fn evaluate<W, T>(
        &self,
        batch: &Batch,
        arms: &[Condition<W>],
        opt: &Selection,
        mut score: impl FnMut(&Batch) -> Result<T>,
    ) -> Result<T> {
        if let Some(combined) = lookahead(batch, arms, opt) {
            let before = self.next.lock().unwrap().clone();
            if let Ok(scores) = score(&combined) {
                return Ok(scores);
            }
            *self.next.lock().unwrap() = before;
        }
        score(batch)
    }

    pub fn link(&self, request: Option<Request>, limit: usize) -> Link<'_, 'b> {
        Link {
            store: self,
            limit,
            request,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Link<'a, 'b> {
    store: &'a Checkpoints<'b>,
    limit: usize,
    request: Option<Request>,
}
impl Link<'_, '_> {
    pub(crate) fn budget(&self) -> &Budget {
        self.store.budget
    }

    pub fn at_alpha(mut self, ai: usize) -> Self {
        if let Some(req) = &mut self.request {
            req.ai = ai;
        }
        self
    }

    pub fn prepare(self, path: &mut SparsePath<'_, impl ColumnDesign>) -> Result<bool> {
        path.tune();
        let Some(req) = self.request.filter(|r| r.step < 0) else {
            return Ok(false);
        };
        let endpoint = self
            .store
            .next
            .lock()
            .unwrap()
            .remove(&req)
            .context("missing previous Elastic Net tuning endpoint")?;
        endpoint.resume(path)?;
        Ok(true)
    }

    pub fn save(self, model: &SparseModel) -> Result<()> {
        if let Some(mut next) = self.request
            && (next.step.unsigned_abs() as usize) < self.limit
        {
            next.step -= 1;
            let endpoint = Endpoint::new(self.store.budget, model)?;
            let old = self
                .store
                .next
                .lock()
                .unwrap()
                .insert(next, Arc::new(endpoint));
            ensure!(old.is_none(), "duplicate Elastic Net tuning endpoint");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Constraint;
    use faer::Mat;

    #[test]
    fn extensions_consume_the_right_endpoint_in_memory_or_on_disk() -> Result<()> {
        let x = Mat::from_fn(6, 3, |i, j| {
            if i / 2 == j {
                (i % 2) as f64 * 2. - 1.
            } else {
                0.
            }
        });
        let make = || {
            SparsePath::new(
                &x,
                &[false, true, false, true, false, true],
                &[1., 2., 2., 3., 3., 4.],
                0.5,
                Constraint::None,
                Default::default(),
            )
        };
        let run = |bytes| -> Result<_> {
            let budget = Budget::new(bytes);
            let store = Checkpoints::new(&budget);
            let at = |step| {
                store.link(
                    Some(Request {
                        arm: 3,
                        ai: 0,
                        step,
                    }),
                    1,
                )
            };
            let mut first = make()?;
            assert!(!at(0).prepare(&mut first)?);
            let m = first.solve_sparse(0.5)?;
            assert!(!m.coefficients.is_empty());
            at(0).save(&m)?;
            let tmp = {
                let held = store.next.lock().unwrap();
                match held.values().next().unwrap().as_ref() {
                    Endpoint::Memory(_) => {
                        assert!(budget.available() < bytes);
                        None
                    }
                    Endpoint::Disk(_, _, p) => {
                        assert_eq!(bytes, 0);
                        assert!(p.exists());
                        Some(p.to_path_buf())
                    }
                }
            };
            assert!(at(-1).at_alpha(1).prepare(&mut make()?).is_err());
            let mut continued = make()?;
            assert!(at(-1).prepare(&mut continued)?);
            assert_eq!(first.training_logits(), continued.training_logits());
            assert_eq!(budget.available(), bytes);
            assert!(tmp.is_none_or(|p| !p.exists()));
            let fit = continued.solve_sparse(0.25)?;
            assert!(fit.certificate.kkt_max <= 1e-9 && fit.certificate.dual_gap <= 1e-11);
            at(-1).save(&fit)?;
            assert!(store.next.lock().unwrap().is_empty());
            Ok((fit.intercept, fit.coefficients))
        };
        assert_eq!(run(4096)?, run(0)?);
        Ok(())
    }

    #[test]
    fn failed_lookahead_restores_consumed_endpoints_and_propagates_required_errors() -> Result<()> {
        use crate::config::{Alpha, Lambda};
        let arms: [Condition; 1] = [Condition {
            name: "joint".into(),
            feature_weighting: Default::default(),
            lambda_scale: Default::default(),
            training_subset_col: None,
            regularization: Regularization::ElasticNet,
            alpha: Some(Alpha::Fixed(0.5)),
            coefficient_constraint: Constraint::None,
            lambda: Lambda::Grid(vec![1., 0.5]),
        }];
        let opt = Selection::default();
        let req = |step| Request {
            arm: 0,
            ai: 0,
            step,
        };
        let batch = Batch::from([(req(-1), vec![0.25, 0.1, 0.05])]);
        let x = Mat::from_fn(4, 1, |i, _| if i % 2 == 0 { -1. } else { 1. });
        let make = || {
            SparsePath::new(
                &x,
                &[false, true, false, true],
                &[1.; 4],
                0.5,
                Constraint::None,
                Default::default(),
            )
        };
        for bytes in [0, 4096] {
            let budget = Budget::new(bytes);
            let store = Checkpoints::new(&budget);
            let link = |step| store.link(Some(req(step)), 3);
            let mut first = make()?;
            let base = first.solve_sparse(0.5)?;
            link(0).save(&base)?;
            let mut attempts = 0;
            store.evaluate(&batch, &arms, &opt, |requests| {
                attempts += 1;
                let mut path = make()?;
                assert!(link(-1).prepare(&mut path)?);
                assert_eq!(path.training_logits(), first.training_logits());
                link(-1).save(&path.solve_sparse(0.05)?)?;
                if requests.contains_key(&req(-2)) {
                    let mut ahead = make()?;
                    assert!(link(-2).prepare(&mut ahead)?);
                    link(-2).save(&ahead.solve_sparse(0.005)?)?;
                    anyhow::bail!("speculative failure")
                }
                Ok(())
            })?;
            assert_eq!(attempts, 2);
            assert_eq!(
                store
                    .next
                    .lock()
                    .unwrap()
                    .keys()
                    .copied()
                    .collect::<Vec<_>>(),
                [req(-2)]
            );
            assert!(link(-2).prepare(&mut make()?)?);
            assert_eq!(budget.available(), bytes);
            let err = store
                .evaluate(&batch, &arms, &opt, |requests| -> Result<()> {
                    anyhow::bail!("required path failed with {} requests", requests.len())
                })
                .unwrap_err();
            assert_eq!(err.to_string(), "required path failed with 1 requests");
        }
        Ok(())
    }
}
