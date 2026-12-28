use faer::Mat;
use phenoradar::{
    config::{Constraint, SparseOptions},
    matrix::Design,
    sparse::SparsePath,
};

const DEFAULT: SparseOptions = SparseOptions {
    elastic_net: phenoradar::config::ElasticNetMethod::ProxNewton,
    thresh: 1e-11,
    maxit: 2_000_000,
};

#[test]
fn analytic_solution_weight_scaling_and_sign_constraints() {
    let y = [false, true];
    let beta = 3f64.ln();
    for alpha in [0.01, 0.5, 1.] {
        // At log(3), the loss gradient is -1/2 for rows [-1, 1].
        let lambda = 0.5 / (alpha + (1. - alpha) * beta);
        for dir in [
            Constraint::None,
            Constraint::Nonnegative,
            Constraint::Nonpositive,
        ] {
            for sign in [1., -1.] {
                let x = Mat::from_fn(2, 1, |i, _| sign * (2. * i as f64 - 1.));
                let blocked = matches!(
                    (dir, sign),
                    (Constraint::Nonnegative, -1.) | (Constraint::Nonpositive, 1.)
                );
                for k in [1., 13.] {
                    let mut path = SparsePath::new(&x, &y, &[k, k], alpha, dir, DEFAULT).unwrap();
                    let null = path.solve(2. * k / alpha).unwrap();
                    assert_eq!(null.beta, [0.]);
                    assert_eq!(null.predict(&x), [0.5; 2]);
                    let model = path.solve(k * lambda).unwrap();
                    let cert = model.certificate.unwrap();
                    assert!(cert.kkt_max <= 1e-9 && cert.dual_gap <= 1e-11);
                    let expected = if blocked { 0. } else { sign * beta };
                    assert!((model.beta[0] - expected).abs() < 1e-8);
                    assert!(model.intercept.abs() < 1e-12);
                    let b = expected.abs();
                    let obj = k
                        * (2. * (-b).exp().ln_1p()
                            + lambda * (alpha * b + 0.5 * (1. - alpha) * b * b));
                    assert!((cert.objective - obj).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn full_gradient_is_small_outside_initial_working_set() {
    let n = 80;
    let p = 190;
    let x = Mat::from_fn(n, p, |i, j| (((i + 3) * (j + 11)) as f64 * 1.431).sin());
    let y: Vec<_> = (0..n).map(|i| i % 3 == 1 || i % 7 == 2).collect();
    let w: Vec<_> = (0..n).map(|i| 1. / (1 + i % 5) as f64).collect();
    for alpha in [0.2, 1.] {
        let mut path = SparsePath::new(&x, &y, &w, alpha, Constraint::None, DEFAULT).unwrap();
        for lambda in [1., 0.1, 0.01] {
            let m = path.solve(lambda).unwrap();
            let cert = m.certificate.unwrap();
            assert!(cert.dual_gap <= DEFAULT.thresh && cert.kkt_max <= 1e-9);
            let r: Vec<_> = m
                .predict(&x)
                .iter()
                .zip(&y)
                .zip(&w)
                .map(|((&p, &v), &w)| w * (p - f64::from(v)))
                .collect();
            let mut kkt = r.iter().sum::<f64>().abs();
            for (&g, &b) in x.transpose_mul(&r).iter().zip(&m.beta) {
                kkt = kkt.max(if b == 0. {
                    (g.abs() - lambda * alpha).max(0.)
                } else {
                    (g + lambda * ((1. - alpha) * b + alpha * b.signum())).abs()
                });
            }
            assert!((kkt / w.iter().sum::<f64>() - cert.kkt_max).abs() < 1e-13);
            if lambda == 0.01 {
                assert!(cert.expansions >= 2 && cert.working_set > 32);
            }
        }
    }
}

#[test]
fn tied_features_receive_equal_elastic_net_coefficients() {
    let x = Mat::from_fn(6, 2, |i, _| if i < 3 { -1. } else { 1. });
    let y = [false, false, false, true, true, true];
    let w = [1.; 6];
    // At small L2, a tiny objective gap can still allow unequal slopes.
    // Averaging two identical predictors would lower the normalized
    // objective by l2 * (b1 - b2)^2 / 4 without changing the predictions.
    let lambda = 0.0001;
    let alpha = 0.99;
    for thresh in [DEFAULT.thresh, 1e-16] {
        let mut path = SparsePath::new(
            &x,
            &y,
            &w,
            alpha,
            Constraint::None,
            SparseOptions { thresh, ..DEFAULT },
        )
        .unwrap();
        let m = path.solve(lambda).unwrap();
        let gap = m.certificate.unwrap().dual_gap;
        let diff = (m.beta[0] - m.beta[1]).abs();
        assert!(m.beta.iter().all(|&v| v > 0.));
        assert!(gap <= thresh);
        assert!(lambda * (1. - alpha) * diff * diff / 24. <= gap + 1e-18);
        if thresh < DEFAULT.thresh {
            assert!(diff < 1e-5);
        }
    }
}

#[test]
fn intercept_only_and_invalid_inputs() {
    let x = Mat::<f64>::zeros(3, 0);
    let m = SparsePath::new(
        &x,
        &[false, true, true],
        &[2., 1., 5.],
        1.,
        Constraint::None,
        DEFAULT,
    )
    .unwrap()
    .solve(0.1)
    .unwrap();
    assert!((m.intercept - 3f64.ln()).abs() < 1e-12);
    let y = [false, true];
    let x = Mat::from_fn(2, 1, |i, _| 2. * i as f64 - 1.);
    let make = |alpha, weights: &[f64], opts| {
        SparsePath::new(&x, &y, weights, alpha, Constraint::None, opts)
    };
    for a in [0., -1., 1.1, f64::NAN] {
        assert!(make(a, &[1.; 2], DEFAULT).is_err());
    }
    for w in [[0., 1.], [-1., 2.], [1., f64::NAN]] {
        assert!(make(1., &w, DEFAULT).is_err());
    }
    let mut path = make(1., &[1.; 2], DEFAULT).unwrap();
    assert!(path.solve(0.).is_err());
    assert!(path.solve(0.1).is_ok());
    assert!(path.solve(0.2).is_err());
    let mut path = make(
        1.,
        &[1.; 2],
        SparseOptions {
            maxit: 1,
            ..DEFAULT
        },
    )
    .unwrap();
    assert!(path.solve(0.1).is_err());
    let bad = Mat::from_fn(2, 1, |_, _| f64::NAN);
    assert!(SparsePath::new(&bad, &y, &[1.; 2], 1., Constraint::None, DEFAULT).is_err());
}
