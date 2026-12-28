use faer::Mat;
use phenoradar::{matrix::Design, solver::ridge};

#[test]
fn both_spaces_solve_the_same_summed_loss() {
    // With rows -1 and +1 and equal unit weights, beta=ln(3) solves
    // lambda * beta = 2 / (1 + exp(beta)).
    let lambda = 0.5 / 3f64.ln();
    for p in [1, 2, 300] {
        let x = Mat::from_fn(2, p, |i, j| if j == 0 { 2. * i as f64 - 1. } else { 0. });
        let m = ridge(&x, &[false, true], &[1., 1.], lambda).unwrap();
        assert_eq!(m.method, if p == 1 { "primal" } else { "gram" });
        assert!(m.intercept.abs() < 1e-10);
        assert!((m.beta[0] - 3f64.ln()).abs() < 1e-9);
        assert!((m.predict(&x)[1] - 0.75).abs() < 1e-10);
        assert!(m.gradient < 1e-10);
        let m2 = ridge(&x, &[false, true], &[4., 4.], 4. * lambda).unwrap();
        assert!((m2.beta[0] - m.beta[0]).abs() < 1e-9);
    }
}

#[test]
fn an_unpenalized_intercept_handles_zero_columns() {
    let x = Mat::<f64>::zeros(3, 0);
    let m = ridge(&x, &[false, true, true], &[2., 1., 5.], 0.01).unwrap();
    assert!((m.intercept - 3f64.ln()).abs() < 1e-9);
    assert!(m.beta.is_empty());
}

#[test]
fn repeated_rows_and_weak_penalty_have_small_original_gradient() {
    let x = Mat::from_fn(18, 90, |i, j| (((i / 3 + 1) * (j + 3)) as f64).sin());
    let y: Vec<_> = (0..18).map(|i| matches!(i % 6, 2 | 3 | 5)).collect();
    let lambda = 1e-8;
    let fit = ridge(&x, &y, &[1.; 18], lambda).unwrap();
    let r: Vec<_> = fit
        .predict(&x)
        .iter()
        .zip(&y)
        .map(|(p, &t)| p - f64::from(t))
        .collect();
    assert!(r.iter().sum::<f64>().abs() < 1e-8);
    for (g, b) in x.transpose_mul(&r).iter().zip(&fit.beta) {
        assert!((g + lambda * b).abs() < 1e-8);
    }
}

#[test]
fn rejects_invalid_data() {
    let x = Mat::<f64>::zeros(2, 1);
    for l in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(ridge(&x, &[false, true], &[1., 1.], l).is_err());
    }
    assert!(ridge(&x, &[false, false], &[1., 1.], 1.).is_err());
    assert!(ridge(&x, &[false, true], &[0., 1.], 1.).is_err());
    assert!(ridge(&x, &[false, true], &[1.], 1.).is_err());
}

// A small packed binary design checks the column contract without materializing
// its dense encoding for predictions or a gradient scan.
struct Bits {
    cols: Vec<u64>,
    n: usize,
}
impl Design for Bits {
    fn rows(&self) -> usize {
        self.n
    }
    fn cols(&self) -> usize {
        self.cols.len()
    }
    fn mul(&self, b: &[f64]) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                self.cols
                    .iter()
                    .zip(b)
                    .filter(|(m, _)| (**m >> i) & 1 == 1)
                    .map(|(_, v)| v)
                    .sum()
            })
            .collect()
    }
    fn transpose_mul(&self, r: &[f64]) -> Vec<f64> {
        self.cols
            .iter()
            .map(|m| {
                r.iter()
                    .enumerate()
                    .filter(|(i, _)| (m >> i) & 1 == 1)
                    .map(|(_, v)| v)
                    .sum()
            })
            .collect()
    }
}

#[test]
fn packed_prediction_and_gradient_match_dense() {
    let bits = Bits {
        cols: vec![1, 3, 4, 6, 7],
        n: 3,
    };
    let x = Mat::from_fn(bits.rows(), bits.cols(), |i, j| {
        ((bits.cols[j] >> i) & 1) as f64
    });
    let m = ridge(&x, &[false, true, true], &[1., 0.5, 0.5], 0.01).unwrap();
    assert_eq!(m.predict(&x), m.predict(&bits));
    assert_eq!(
        bits.transpose_mul(&[1., 2., 3.]),
        x.transpose_mul(&[1., 2., 3.])
    );
}

impl phenoradar::matrix::ColumnDesign for Bits {
    fn column(&self, j: usize) -> std::borrow::Cow<'_, [f64]> {
        std::borrow::Cow::Owned(
            (0..self.n)
                .map(|i| ((self.cols[j] >> i) & 1) as f64)
                .collect(),
        )
    }
}

#[test]
fn sparse_solver_accepts_packed_columns_without_a_dense_training_matrix() {
    use phenoradar::{config::Constraint, sparse::SparsePath};
    let bits = Bits {
        cols: vec![1, 3, 4, 6, 7],
        n: 3,
    };
    let x = Mat::from_fn(bits.rows(), bits.cols(), |i, j| {
        ((bits.cols[j] >> i) & 1) as f64
    });
    let y = [false, true, true];
    let w = [1., 0.5, 0.5];
    for a in [1., 0.25] {
        let mut packed =
            SparsePath::new(&bits, &y, &w, a, Constraint::None, Default::default()).unwrap();
        let mut dense =
            SparsePath::new(&x, &y, &w, a, Constraint::None, Default::default()).unwrap();
        for lambda in [0.5, 0.1, 0.01] {
            let m = packed.solve(lambda).unwrap();
            let r = dense.solve(lambda).unwrap();
            assert_eq!(m.beta, r.beta);
            assert_eq!(m.predict(&bits), r.predict(&x));
        }
    }
}

#[test]
fn auto_switches_at_the_training_size_and_forced_solvers_agree() {
    use phenoradar::{config::RidgeMethod, solver::RidgeProblem};
    for n in [255, 256] {
        let x = Mat::from_fn(n, n, |i, j| {
            if j == 0 {
                (i % 3) as f64 - 1.
            } else if i == j {
                0.5
            } else {
                0.
            }
        });
        let y: Vec<_> = (0..n).map(|i| i % 5 <= 1).collect();
        let w: Vec<_> = (0..n).map(|i| 0.7 + (i % 3) as f64 * 0.1).collect();
        let fit = |method| {
            RidgeProblem::with_method(&x, &y, &w, method)
                .unwrap()
                .solve(1.0)
                .unwrap()
        };
        let direct = fit(RidgeMethod::Cholesky);
        let cg = fit(RidgeMethod::ProjectedCg);
        let auto = ridge(&x, &y, &w, 1.).unwrap();
        assert_eq!(direct.method, "gram");
        assert_eq!(cg.method, "gram_projected_cg");
        let expected = if n < 256 { &direct } else { &cg };
        assert_eq!(auto.method, expected.method);
        assert_eq!(auto.beta, expected.beta);
        assert_eq!(auto.intercept, expected.intercept);
        assert!(cg.gradient < 1e-10);
        assert!((cg.intercept - direct.intercept).abs() < 1e-10);
        for (a, b) in cg.beta.iter().zip(&direct.beta) {
            assert!((a - b).abs() < 1e-10);
        }
    }
}
