use faer::Mat;
use phenoradar::{
    config::{Constraint, ElasticNetMethod, SparseOptions},
    matrix::Design,
    sparse::{SparseMethod, SparsePath},
};

fn proximal() -> SparseOptions {
    SparseOptions {
        elastic_net: ElasticNetMethod::ProxNewton,
        ..Default::default()
    }
}

fn dual() -> SparseOptions {
    SparseOptions {
        elastic_net: ElasticNetMethod::DualNewton,
        ..Default::default()
    }
}

#[test]
fn dual_newton_checks_the_whole_path_and_preserves_sign_constraints() {
    let (n, p) = (57, 108);
    let x = Mat::<f64>::from_fn(n, p, |i, j| {
        (((i + 3) * (j + 11)) as f64 * 1.431).sin() + 0.25
    });
    let y: Vec<_> = (0..n).map(|i| i % 3 == 1 || i % 10 == 1).collect();
    let w: Vec<_> = (0..n).map(|i| 1. / (1 + i % 5) as f64).collect();
    for alpha in [0.05, 0.5, 0.95] {
        for sign in [
            Constraint::None,
            Constraint::Nonnegative,
            Constraint::Nonpositive,
        ] {
            let path = |opts| SparsePath::new(&x, &y, &w, alpha, sign, opts).unwrap();
            let mut a = path(proximal());
            let mut d = path(dual());
            let peak = a.lambda_max().unwrap();
            let grid = [1., 0.5, 0.1, 0.01].map(|r| r * peak);
            for (i, &l) in grid.iter().enumerate() {
                let reference = a.solve(l).unwrap();
                let fit = d.solve_ahead(l, grid.get(i + 1).copied()).unwrap();
                assert_eq!(fit.method, SparseMethod::DualNewton);
                let c = fit.certificate;
                assert!(c.dual_gap <= 1e-11 && c.kkt_max <= 1e-9);
                assert!((reference.certificate.unwrap().objective - c.objective).abs() < 1e-9);
                for &(_, b) in &fit.coefficients {
                    assert!(sign != Constraint::Nonnegative || b > 0.);
                    assert!(sign != Constraint::Nonpositive || b < 0.);
                }
                for (z, &other) in reference.logits(&x).iter().zip(d.training_logits()) {
                    assert!((z - other).abs() < 1e-5);
                }
            }
        }
    }
}

#[test]
fn vanishing_l2_falls_back_without_resetting_the_iteration_budget() {
    // Here the dual threshold difference is quantized at the scale of L2.
    // Primal updates can still represent the optimal slope log(3).
    let x = Mat::from_fn(2, 1, |i, _| 2. * i as f64 - 1.);
    let alpha = 1. - f64::EPSILON;
    let make = |a, opts| {
        SparsePath::new(&x, &[false, true], &[1., 1.], a, Constraint::None, opts).unwrap()
    };
    let fit = make(alpha, dual()).solve(0.5).unwrap();
    assert_eq!(fit.method, "dual_newton_fallback");
    let cert = fit.certificate.unwrap();
    assert!(cert.kkt_max <= 1e-9 && cert.dual_gap <= 1e-11);
    assert!((fit.beta[0] - 3f64.ln()).abs() < 1e-8);
    let baseline = make(alpha, proximal()).solve(0.5).unwrap();
    let budget = cert.sweeps - 1;
    assert!(baseline.certificate.unwrap().sweeps <= budget);
    let mut limited = make(
        alpha,
        SparseOptions {
            maxit: budget,
            ..dual()
        },
    );
    assert!(limited.solve(0.5).is_err());
    let lasso = make(1., dual()).solve(0.5).unwrap();
    assert_eq!(lasso.method, "prox_newton");
}

#[test]
fn equal_correlated_slopes_have_an_analytic_solution_with_a_free_intercept() {
    let m = 48;
    let n = 16;
    let y: Vec<_> = (0..n).map(|i| i % 2 == 1).collect();
    let w: Vec<_> = (0..n).map(|i| 1. + (i / 2 % 3) as f64).collect();
    for (sign, constraint) in [
        (1., Constraint::None),
        (1., Constraint::Nonnegative),
        (-1., Constraint::Nonpositive),
    ] {
        let x = Mat::<f64>::from_fn(n, m, |i, _| sign * (if y[i] { 1.4 } else { -0.6 }));
        let alpha = 0.98;
        // With symmetric class weight, sum of slopes (up to sign) = log(3)
        // gives Pr(correct) = 0.75. L2 forces equal slopes across duplicates.
        let beta = 3f64.ln() / m as f64;
        let lambda = w.iter().sum::<f64>() * 0.25 / (alpha + (1. - alpha) * beta);
        let opts = SparseOptions {
            thresh: 1e-13,
            maxit: 1000,
            ..proximal()
        };
        let mut path = SparsePath::new(&x, &y, &w, alpha, constraint, opts).unwrap();
        let m0 = path.solve(3. * lambda).unwrap();
        assert!(m0.beta.iter().all(|v| *v == 0.));
        let model = path.solve(lambda).unwrap();
        let c = model.certificate.unwrap();
        assert!(c.kkt_max <= 1e-9 && c.dual_gap <= opts.thresh);
        assert!((model.intercept + 0.4 * 3f64.ln()).abs() < 1e-7);
        assert!(model.beta.iter().all(|v| (*v - sign * beta).abs() < 1e-6));
    }
}

#[test]
fn nearly_collinear_paths_meet_global_kkt_in_both_sign_constraints() {
    let (n, p) = (57, 108);
    let x = Mat::<f64>::from_fn(n, p, |i, j| {
        let k = j % 9;
        let offset = (i * 71 + 13 * j) as f64;
        (((i + 2) * (k + 5)) as f64 * 0.171).sin() + offset.sin() * 0.001 + 0.25
    });
    let y: Vec<_> = (0..n).map(|i| i % 3 == 1 || i % 10 == 1).collect();
    let w: Vec<_> = (0..n).map(|i| 1. / (1 + i % 5) as f64).collect();
    let mass = w.iter().sum::<f64>();
    for alpha in [0.05, 0.5, 0.95] {
        for dir in [
            Constraint::None,
            Constraint::Nonnegative,
            Constraint::Nonpositive,
        ] {
            let mut path = SparsePath::new(&x, &y, &w, alpha, dir, proximal()).unwrap();
            for l in [1., 0.1, 0.01, 0.001] {
                let m = path.solve(l).unwrap();
                let pred = m.predict(&x);
                let r: Vec<_> = (0..n).map(|i| w[i] * (pred[i] - f64::from(y[i]))).collect();
                let mut err = r.iter().sum::<f64>().abs();
                for (&b, &g) in m.beta.iter().zip(&x.transpose_mul(&r)) {
                    assert!(dir != Constraint::Nonnegative || b >= 0.);
                    assert!(dir != Constraint::Nonpositive || b <= 0.);
                    let excess = if b != 0. {
                        (g + l * ((1. - alpha) * b + alpha * b.signum())).abs()
                    } else {
                        let dual = match dir {
                            Constraint::None => g.abs(),
                            Constraint::Nonpositive => g,
                            Constraint::Nonnegative => -g,
                        };
                        (dual - l * alpha).max(0.)
                    };
                    err = err.max(excess);
                }
                let c = m.certificate.unwrap();
                assert!((err / mass - c.kkt_max).abs() < 1e-12);
                assert!(err / mass <= 1e-9 && c.dual_gap <= 1e-11);
            }
        }
    }
}

#[test]
fn wide_dual_path_is_identical_across_thread_counts() {
    let (n, p) = (262, 8200);
    let y: Vec<_> = (0..n).map(|i| i % 2 == 1).collect();
    let w = vec![1.; n];
    // Similar predictive columns keep the entire working set active.
    let x = Mat::from_fn(n, p, |i, j| {
        let offset = ((i / 2 * 17 + j * 11) % 53) as f64 * 1e-5;
        if y[i] { 0.02 + offset } else { -0.02 - offset }
    });
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut path = SparsePath::new(&x, &y, &w, 0.1, Constraint::None, dual()).unwrap();
                let lambda = 0.5 * path.lambda_max().unwrap();
                let fit = path.solve_ahead(lambda, None).unwrap();
                assert_eq!(fit.method, SparseMethod::DualNewton);
                assert_eq!(fit.coefficients.len(), p);
                let c = fit.certificate;
                assert!(c.dual_gap <= 1e-11 && c.kkt_max <= 1e-9);
                (
                    fit.coefficients,
                    c.dual_gap,
                    c.kkt_max,
                    path.training_logits().to_vec(),
                )
            })
    };
    let serial = run(1);
    let parallel = run(4);
    assert_eq!(serial, parallel);
}
