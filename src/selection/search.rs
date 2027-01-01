//! Per-outer-fit search. A request identifies one descending solver path on
//! one training set. Only its scores can be shared with another outer fit.
use super::{Candidate, choose};
use crate::{
    config::{Condition, Lambda, LambdaScale, LambdaSearch, Penalty, Rule, Selection},
    metrics::mean_se,
};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub(crate) struct Request {
    pub arm: usize,
    // Negative for a new decade below the initial grid, positive above.
    pub step: i32,
    pub ai: usize,
}
pub(crate) type Batch = BTreeMap<Request, Vec<f64>>;

// Group equal ranges so the packed design can solve several alphas in parallel.
pub(crate) struct Block<W> {
    pub arm: Condition<W>,
    pub requests: Vec<Request>,
}
pub(crate) fn blocks<W: Clone>(batch: &Batch, arms: &[Condition<W>]) -> Vec<Block<W>> {
    let mut out = Vec::<Block<W>>::new();
    for (&req, values) in batch {
        if let Some(b) = out.last_mut()
            && b.requests[0].arm == req.arm
            && b.requests[0].step == req.step
            // A block shares one solver, validation projection and
            // continuation policy. Keep the caller's alpha order.
            && b.arm.kind(b.requests[0].ai) == b.arm.kind(req.ai)
        {
            debug_assert_eq!(values, b.arm.lambdas());
            b.requests.push(req);
        } else {
            let mut arm = arms[req.arm].clone();
            arm.lambda = Lambda::Grid(values.clone());
            out.push(Block {
                arm,
                requests: vec![req],
            });
        }
    }
    // Each descending continuation consumes the preceding endpoint.
    out.sort_by_key(|b| (b.requests[0].arm, b.requests[0].step.unsigned_abs()));
    out
}

// Anchor each requested decade to the original grid to avoid cumulative drift.
fn extension<W>(arm: &Condition<W>, step: i32, lower: bool) -> Option<Vec<f64>> {
    let intervals = arm.lambda.intervals_per_decade();
    let m = i32::from(intervals);
    let start = step.abs() * m;
    let original = arm.lambdas().iter().copied();
    let (edge, first) = if lower {
        (original.reduce(f64::min)?, -start - 1)
    } else {
        (original.reduce(f64::max)?, start + m)
    };
    let next: Vec<_> = (0..m)
        .map(|i| Lambda::point(edge, first - i, intervals))
        .collect();
    next.iter()
        .all(|v| v.is_normal() && *v > 0.)
        .then_some(next)
}

pub(crate) struct Point {
    pub request: Request,
    pub li: usize,
    pub penalty: Penalty,
    pub score: Candidate,
}

struct Branch {
    request: Request,
    pending: Vec<f64>,
    points: Vec<Point>,
    status: &'static str,
}
pub(crate) struct Search {
    branches: Vec<Branch>,
    auto: bool,
}

impl Search {
    pub fn new<W>(arm: usize, a: &Condition<W>, opt: &Selection) -> Self {
        let auto = opt.lambda_search == LambdaSearch::Auto && a.lambdas().len() > 1;
        let mut initial = a.lambdas().to_vec();
        if auto && a.lambda_scale == LambdaScale::Ratio && !initial.contains(&1.) {
            initial.push(1.);
        }
        let branches = (0..a.alphas().len())
            .map(|ai| Branch {
                request: Request { arm, step: 0, ai },
                pending: initial.clone(),
                points: vec![],
                status: "fixed",
            })
            .collect();
        Self { branches, auto }
    }

    pub fn request(&self, batch: &mut Batch) {
        for b in &self.branches {
            if !b.pending.is_empty() {
                batch.entry(b.request).or_insert_with(|| b.pending.clone());
            }
        }
    }

    /// Decide independently at each alpha using only this outer fit's inner
    /// folds. Apply one_se only once, after every branch has stopped.
    pub fn advance<W>(
        &mut self,
        a: &Condition<W>,
        opt: &Selection,
        intercept_only: impl Fn(Request, usize) -> bool,
        mut scores: impl FnMut(Request, usize) -> Vec<f64>,
    ) -> Result<()> {
        for b in &mut self.branches {
            if b.pending.is_empty() {
                continue;
            }
            let req = b.request;
            let alpha = a.alphas()[req.ai];
            for (li, lambda) in b.pending.drain(..).enumerate() {
                let values = scores(req, li);
                ensure!(
                    !values.is_empty(),
                    "no scored inner folds for {}, alpha={alpha}, lambda={lambda}",
                    a.name
                );
                let (mean, se) = mean_se(&values);
                ensure!(mean.is_finite(), "nonfinite inner score for {}", a.name);
                b.points.push(Point {
                    request: req,
                    li,
                    penalty: a.penalty(alpha, lambda),
                    score: Candidate {
                        lambda,
                        mean,
                        se,
                        n: values.len(),
                    },
                });
            }
            if !self.auto {
                continue;
            }
            let candidates: Vec<_> = b.points.iter().map(|p| p.score).collect();
            let best = candidates[choose(&candidates, opt.selection_metric, Rule::Best)?];
            let tied = candidates.iter().filter(|c| c.mean == best.mean).count() > 1;
            // An absolute grid entirely above the zero-slope threshold
            // has only compared the intercept to itself. Keep looking down.
            let all_null = tied
                && alpha > 0.
                && a.lambda_scale == LambdaScale::Absolute
                && b.points.iter().all(|p| intercept_only(p.request, p.li));
            let lower = all_null || candidates.iter().all(|c| c.lambda >= best.lambda);
            let upper = candidates.iter().all(|c| c.lambda <= best.lambda);
            b.status = if !lower && !upper {
                "interior"
            } else if tied && !all_null {
                "tie"
            } else if upper && a.lambda_scale == LambdaScale::Ratio {
                "lambda_max"
            } else if req.step.unsigned_abs() as usize >= opt.max_lambda_extensions {
                if lower { "lower_limit" } else { "upper_limit" }
            } else if let Some(next) = extension(a, req.step, lower) {
                b.request.step += if lower { -1 } else { 1 };
                b.pending = next;
                continue;
            } else {
                "numeric_limit"
            };
        }
        Ok(())
    }

    pub fn finish(
        &self,
        opt: &Selection,
        name: &str,
        fit: &str,
    ) -> Result<(Vec<(&Point, &'static str)>, usize)> {
        let mut points = vec![];
        let mut limits = BTreeMap::new();
        for b in &self.branches {
            debug_assert!(b.pending.is_empty());
            if b.status.ends_with("_limit") {
                limits
                    .entry((b.status, b.request.step.unsigned_abs()))
                    .or_insert_with(Vec::new)
                    .push(b.points[0].penalty.alpha.to_string());
            }
            points.extend(b.points.iter().map(|p| (p, b.status)));
        }
        for ((status, steps), alphas) in limits {
            crate::workflow::warning!(
                "Warning: condition {name}, {fit}, lambda search reached {status} after {steps} extensions (alpha={})",
                alphas.join(", ")
            );
        }
        let candidates: Vec<_> = points.iter().map(|(p, _)| p.score).collect();
        let best = choose(&candidates, opt.selection_metric, opt.selection_rule)?;
        // Check the final choice (including one_se) on its own alpha path.
        // Explicit lists may be unsorted. A single lambda has no search boundary.
        let (selected, status) = points[best];
        let penalty = selected.penalty;
        let path = &self.branches[selected.request.ai].points;
        if path.len() > 1 {
            let lower = path.iter().all(|p| p.penalty.lambda >= penalty.lambda);
            let upper = path.iter().all(|p| p.penalty.lambda <= penalty.lambda);
            let edge = if lower && status != "lower_limit" {
                Some("lower")
            } else if upper && status != "upper_limit" {
                Some("upper")
            } else {
                None
            };
            if let Some(edge) = edge {
                crate::workflow::warning!(
                    "Warning: condition {name}, {fit}, selected lambda at the {edge} boundary ({}={:e}, alpha={})",
                    if penalty.scale == LambdaScale::Ratio {
                        "lambda ratio"
                    } else {
                        "lambda"
                    },
                    penalty.lambda,
                    penalty.alpha
                );
            }
        }
        Ok((points, best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Alpha, Metric, Regularization};

    fn automatic() -> Selection {
        Selection {
            lambda_search: LambdaSearch::Auto,
            ..Selection::default()
        }
    }

    fn condition(scale: LambdaScale) -> Condition {
        Condition {
            name: "test".into(),
            feature_weighting: Default::default(),
            lambda_scale: scale,
            training_subset_col: None,
            lambda: Lambda::Grid(vec![0.01, 0.1]),
            regularization: Regularization::ElasticNet,
            alpha: Some(Alpha::Grid(vec![0.1, 0.9])),
            coefficient_constraint: Default::default(),
        }
    }

    fn check_grid(values: &[f64], n: usize, m: usize) {
        assert_eq!(values.len(), n);
        for pair in values.windows(2) {
            let step = pair[0].log10() - pair[1].log10();
            assert!((step - 1. / m as f64).abs() < 1e-12, "{pair:?}");
        }
    }

    #[test]
    fn log_grid_preserves_density_across_extensions_and_replay() -> Result<()> {
        for m in [2, 3, 5, 10] {
            let mut a = condition(LambdaScale::Absolute);
            a.lambda = serde_saphyr::from_str(&format!(
                "{{min: 0.01, max: 1, intervals_per_decade: {m}}}"
            ))?;
            let yaml = serde_saphyr::to_string(&a.lambda)?;
            assert!(!yaml.contains("values"));
            let replay: Lambda = serde_saphyr::from_str(&yaml)?;
            assert!(replay == a.lambda);
            let initial = a.lambdas();
            assert_eq!((initial[0], initial[2 * m]), (1., 0.01));
            check_grid(initial, 2 * m + 1, m);
            let opt = Selection {
                max_lambda_extensions: 2,
                ..automatic()
            };
            let mut search = Search::new(0, &a, &opt);
            for _ in 0..3 {
                let mut batch = Batch::new();
                search.request(&mut batch);
                search.advance(
                    &a,
                    &opt,
                    |_, _| false,
                    |r, j| {
                        let v = batch[&r][j];
                        vec![if r.ai == 0 { v } else { -v }]
                    },
                )?;
            }
            let (points, _) = search.finish(&opt, "m", "test")?;
            for ai in 0..2 {
                let mut path: Vec<_> = points
                    .iter()
                    .filter(|(p, _)| p.request.ai == ai)
                    .map(|(p, _)| p.penalty.lambda)
                    .collect();
                path.sort_by(|x, y| y.total_cmp(x));
                check_grid(&path, 4 * m + 1, m);
                assert_eq!(
                    (path[0], path[4 * m]),
                    if ai == 0 { (1., 0.0001) } else { (100., 0.01) }
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_log_grid_specs() {
        for grid in [
            "min: 0, max: 1, intervals_per_decade: 3",
            "min: 1, max: 1, intervals_per_decade: 3",
            "min: 2, max: 1, intervals_per_decade: 3",
            "min: 0.7, max: 1, intervals_per_decade: 3",
            "min: 0.01, max: 1, intervals_per_decade: 0",
            "min: 0.01, max: 1, intervals_per_decade: 2.5",
            "min: 0.01, max: 1, intervals_per_decade: 3, typo: 1",
        ] {
            assert!(
                serde_saphyr::from_str::<Lambda>(&format!("{{{grid}}}")).is_err(),
                "{grid}"
            );
        }
    }

    #[test]
    fn separate_alpha_searches_can_reverse_the_initial_winner() -> Result<()> {
        let a = condition(LambdaScale::Ratio);
        let opt = automatic();
        let mut s = Search::new(3, &a, &opt);
        let mut batch = Batch::new();
        s.request(&mut batch);
        assert_eq!(batch.len(), 2);
        assert!(batch.values().all(|grid| grid == &[0.01, 0.1, 1.]));
        s.advance(
            &a,
            &opt,
            |_, _| false,
            |req, j| vec![[[0.4, 0.5, 0.7], [0.35, 0.34, 0.7]][req.ai][j]],
        )?;
        batch.clear();
        s.request(&mut batch);
        assert_eq!(batch.len(), 1);
        let lower = &batch[&Request {
            arm: 3,
            ai: 0,
            step: -1,
        }];
        check_grid(lower, 3, 3);
        assert_eq!(lower[2], 0.001);
        s.advance(&a, &opt, |_, _| false, |_, j| vec![[0.33, 0.31, 0.32][j]])?;
        let (points, best) = s.finish(&opt, "test", "1")?;
        assert_eq!(points.len(), 9);
        assert_eq!(points[best].0.penalty, a.penalty(0.1, lower[1]));
        assert!(points.iter().all(|(_, status)| *status == "interior"));
        Ok(())
    }

    #[test]
    fn absolute_paths_expand_either_way_and_report_limits() -> Result<()> {
        let a = condition(LambdaScale::Absolute);
        let opt = Selection {
            selection_metric: Metric::Mcc,
            max_lambda_extensions: 1,
            ..automatic()
        };
        let mut s = Search::new(0, &a, &opt);
        s.advance(
            &a,
            &opt,
            |_, _| false,
            |r, j| vec![if r.ai == j { 0.4 } else { 0.1 }],
        )?;
        let mut batch = Batch::new();
        s.request(&mut batch);
        assert_eq!(batch.len(), 2);
        let upper = &batch[&Request {
            arm: 0,
            ai: 1,
            step: 1,
        }];
        check_grid(upper, 3, 3);
        assert_eq!(upper[0], 1.);
        s.advance(
            &a,
            &opt,
            |_, _| false,
            |r, j| {
                vec![if r.ai == 0 {
                    [0.5, 0.6, 0.7][j]
                } else {
                    [0.9, 0.8, 0.7][j]
                }]
            },
        )?;
        let (points, best) = s.finish(&opt, "test", "1")?;
        assert_eq!(points[best].0.penalty.lambda, 1.);
        assert!(points[..5].iter().all(|(_, st)| *st == "lower_limit"));
        assert!(points[5..].iter().all(|(_, st)| *st == "upper_limit"));
        Ok(())
    }

    #[test]
    fn extend_by_best_mean_before_one_se_and_stop_on_flat_scores() -> Result<()> {
        let a = condition(LambdaScale::Ratio);
        let opt = Selection {
            selection_rule: Rule::OneSe,
            ..automatic()
        };
        let mut s = Search::new(0, &a, &opt);
        s.advance(
            &a,
            &opt,
            |_, _| false,
            |r, j| {
                if r.ai == 0 {
                    let m = [0.3, 0.32, 0.7][j];
                    vec![m - 0.1, m + 0.1]
                } else {
                    vec![0.5; 2]
                }
            },
        )?;
        s.advance(
            &a,
            &opt,
            |_, _| false,
            |r, j| {
                assert_eq!(r.ai, 0);
                let m = [0.25, 0.26, 0.27][j];
                vec![m - 0.1, m + 0.1]
            },
        )?;
        let (points, best) = s.finish(&opt, "test", "1")?;
        assert_eq!(points.len(), 9);
        assert_eq!(points[best].0.penalty, a.penalty(0.1, 0.1));
        assert_eq!(points.last().unwrap().1, "tie");
        Ok(())
    }

    #[test]
    fn only_an_unexplored_sparse_path_can_extend_through_a_tie() -> Result<()> {
        let mut a = condition(LambdaScale::Absolute);
        a.alpha = Some(Alpha::Grid(vec![0., 0.5, 1.]));
        let opt = Selection {
            max_lambda_extensions: 2,
            ..automatic()
        };
        let mut s = Search::new(0, &a, &opt);
        // Ridge is excluded. The middle alpha has one active fit despite a tie.
        let null = |r: Request, li| r.ai != 1 || li != 0;
        for _ in 0..3 {
            s.advance(&a, &opt, null, |_, _| vec![0.5; 2])?;
        }
        let (points, _) = s.finish(&opt, "test", "1")?;
        assert_eq!(points.len(), 3 * 2 + 2 * 3);
        assert!(points.iter().all(|(p, status)| if p.request.ai == 2 {
            *status == "lower_limit" && p.request.step <= 0
        } else {
            *status == "tie" && p.request.step == 0
        }));
        let ratio = condition(LambdaScale::Ratio);
        let mut s = Search::new(0, &ratio, &opt);
        s.advance(&ratio, &opt, |_, _| true, |_, _| vec![0.5; 2])?;
        let mut batch = Batch::new();
        s.request(&mut batch);
        assert!(batch.is_empty());
        Ok(())
    }

    #[test]
    fn consecutive_decades_use_the_same_values_as_a_decimal_grid() -> Result<()> {
        let mut a = condition(LambdaScale::Ratio);
        a.alpha = Some(Alpha::Fixed(0.5));
        let opt = Selection {
            max_lambda_extensions: 5,
            ..automatic()
        };
        let mut s = Search::new(0, &a, &opt);
        for _ in 0..=opt.max_lambda_extensions {
            let mut batch = Batch::new();
            s.request(&mut batch);
            s.advance(&a, &opt, |_, _| false, |r, j| vec![batch[&r][j]])?;
        }
        let (points, best) = s.finish(&opt, "test", "1")?;
        assert_eq!(points.len(), 18);
        assert_eq!(points[best].0.penalty.lambda, 1e-7);
        assert_eq!(points[best].1, "lower_limit");
        Ok(())
    }

    #[test]
    fn fixed_scalar_ratio_ceiling_and_overflow_do_not_extend() -> Result<()> {
        for (scale, mode, grid, status) in [
            (
                LambdaScale::Ratio,
                LambdaSearch::Fixed,
                Lambda::Grid(vec![0.2, 0.4]),
                "fixed",
            ),
            (
                LambdaScale::Ratio,
                LambdaSearch::Auto,
                Lambda::Fixed(0.3),
                "fixed",
            ),
            (
                LambdaScale::Ratio,
                LambdaSearch::Auto,
                Lambda::Grid(vec![0.2, 1.]),
                "lambda_max",
            ),
            (
                LambdaScale::Absolute,
                LambdaSearch::Auto,
                Lambda::Grid(vec![1., f64::MAX]),
                "numeric_limit",
            ),
        ] {
            let mut a = condition(scale);
            a.lambda = grid;
            let opt = Selection {
                lambda_search: mode,
                ..Default::default()
            };
            let mut s = Search::new(0, &a, &opt);
            s.advance(&a, &opt, |_, _| false, |_, j| vec![1. - j as f64])?;
            let (points, _) = s.finish(&opt, "test", "1")?;
            assert_eq!(points.len(), a.lambdas().len() * 2);
            assert!(points.iter().all(|(_, st)| *st == status));
        }
        Ok(())
    }

    #[test]
    fn each_alpha_requests_only_its_next_needed_decade() -> Result<()> {
        let a = condition(LambdaScale::Ratio);
        let arms = std::slice::from_ref(&a);
        let opt = automatic();
        let mut search = Search::new(0, &a, &opt);
        let mut batch = Batch::new();
        search.request(&mut batch);
        assert!(batch.keys().all(|r| r.step == 0));
        search.advance(&a, &opt, |_, _| false, |_, j| vec![j as f64])?;
        batch.clear();
        search.request(&mut batch);
        assert_eq!(batch.len(), 2);
        assert!(batch.keys().all(|r| r.step == -1));
        assert_eq!(blocks(&batch, arms).len(), 1);
        // Only the second alpha still has its minimum at the lower edge.
        search.advance(
            &a,
            &opt,
            |_, _| false,
            |r, j| {
                vec![if r.ai == 0 {
                    [-1., -2., -1.][j]
                } else {
                    -(j as f64) - 1.
                }]
            },
        )?;
        batch.clear();
        search.request(&mut batch);
        assert_eq!(batch.len(), 1);
        let (&r, grid) = batch.first_key_value().unwrap();
        assert_eq!(r.ai, 1);
        assert_eq!(r.step, -2);
        check_grid(grid, 3, 3);
        assert_eq!(grid[2], 0.0001);
        search.advance(&a, &opt, |_, _| false, |_, j| vec![[-4., -5., -4.][j]])?;
        let (points, _) = search.finish(&opt, "test", "1")?;
        assert_eq!(points.len(), 15);
        assert!(
            !points
                .iter()
                .any(|(p, _)| p.request.ai == 0 && p.request.step == -2)
        );
        Ok(())
    }
}
