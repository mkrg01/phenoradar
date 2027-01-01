use faer::Mat;
use phenoradar::{
    amino::{Store, design::AminoDesign, fit, transform::SiteFilter},
    config::Constraint,
    matrix::{ColumnDesign, Design},
    sparse::SparsePath,
};
use std::{borrow::Cow, cell::Cell, fs, path::Path};
use tempfile::{TempDir, tempdir};

const BASE: &str = "output_compression: none
output: {residue_tables: all}
dataset:
  metadata: {path: meta.tsv, sample_id_col: id, trait_state_col: state, split_group_col: group}
  amino_acid: {alignment_dir: og, aggregation: aa_frequency}
threads: 2
preprocess: {site_filter: {min_sample_fraction: 0.75}}
";
const HOLDOUT: &str =
    "split: {strategy: fixed_holdout, training_group_ids: [B, A], validation_group_ids: [C]}";
const MODELS: &str = "conditions:
  - {feature_weighting: none, name: sparse, regularization: lasso, lambda: [0.05, 20]}
  - {feature_weighting: none, name: subset, training_subset_col: pair, regularization: elastic_net, alpha: [0.2, 0.8], lambda: 0.2, coefficient_constraint: nonpositive}
";
const META: &str = "id\tstate\tgroup\tpair
other\tNA\tC\tp
a\t0\tA\tp
b\t1\tA\tp
c\t0\tB\tp
d\t1\tB\tNA
e\t1\tC\tNA
f\t0\tC\tNA
g\t1\tC\tp
";
fn fixture() -> TempDir {
    let d = tempdir().unwrap();
    let p = d.path();
    fs::create_dir(p.join("og")).unwrap();
    fs::write(p.join("meta.tsv"), META).unwrap();
    fs::write(p.join("og/OG1.fa"),
        ">other\nTTT\n>a_1\nAAC\n>a_2\nCAC\n>b\nCAC\n>c\nA-C\n>d\nCGC\n>e_1\nATT\n>e_2\nTTT\n>f\nTTT\n>g\nC--").unwrap();
    fs::write(p.join("og/OG2.fa"), ">a\n-\n>b\n-\n>c\n-\n>d\n-\n>g\nC").unwrap();
    fs::write(p.join("og/OG3.fa"), ">a\nK\n>b\nL\n>c\nM\n>d\nK").unwrap();
    fs::write(
        p.join("data.yml"),
        BASE.replace("output: {residue_tables: all}\n", ""),
    )
    .unwrap();
    d
}

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-11, "{x} vs {y}");
}
fn check_slice(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (&x, &y) in x.iter().zip(y) {
        close(x, y);
    }
}

#[test]
fn packed_scans_match_independent_centering_and_sparse_projection() {
    let d = fixture();
    let store = Store::open(&d.path().join("data.yml")).unwrap();
    let x = AminoDesign::build(
        &store,
        &[vec![3, 4], vec![2, 1]],
        SiteFilter {
            min_sample_fraction: 0.75,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(x.sample_rows(), [3, 4, 2, 1]);
    assert_eq!((x.site_count(), x.cols()), (3, 7));
    let columns = [
        [0.625, -0.375, -0.375, 0.125],
        [-0.625, 0.375, 0.375, -0.125],
        [0., -2. / 3., 1. / 3., 1. / 3.],
        [0., 2. / 3., -1. / 3., -1. / 3.],
        [-0.5, 0.5, -0.5, 0.5],
        [-0.25, -0.25, 0.75, -0.25],
        [0.75, -0.25, -0.25, -0.25],
    ];
    let dense = Mat::from_fn(4, 7, |i, j| columns[j][i]);
    for (j, col) in columns.iter().enumerate() {
        check_slice(&x.column(j), col);
    }
    let f = x.feature(0);
    assert_eq!(
        (f.orthogroup, f.position, f.residue, f.mean),
        ("OG1", 1, 'A', 0.375)
    );
    assert_eq!(x.feature(3).position, 2);
    assert_eq!(x.feature(4).orthogroup, "OG3");
    let (r, u) = ([0.13, -0.2, 0.7, 0.8], [0.3, 0.8, 0.2, -0.1]);
    let b = [0.3, 0.4, -0.7, 1., 0.5, 0.123, 0.];
    check_slice(&x.mul(&b), &dense.mul(&b));
    check_slice(&x.transpose_mul(&r), &dense.transpose_mul(&r));
    let scan = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut g = vec![0.; 7];
                let mut h = vec![0.; 7];
                x.correlations(&r, &u, &mut g, &mut h);
                (g, h)
            })
    };
    let (g, h) = scan(1);
    check_slice(&g, &dense.transpose_mul(&r));
    check_slice(&h, &dense.transpose_mul(&u));
    assert_eq!((g, h), scan(3));
    // A/T is half known, T novel, C known with zero slope, no call neutral.
    check_slice(
        &x.logits(&[5, 6, 7, 0], 1., &[(0, 2.)]).unwrap(),
        &[1.625, 1., 0.25, 1.],
    );
    assert!(x.logits(&[2, 2], 1., &[]).is_err());
    assert!(x.logits(&[8], 1., &[]).is_err());
    assert!(x.logits(&[5], 1., &[(7, 0.)]).is_err());
    let labels = [false, true, true, false];
    let weights = [1., 0.5, 1., 0.5];
    for alpha in [1., 0.5] {
        for sign in [
            Constraint::None,
            Constraint::Nonnegative,
            Constraint::Nonpositive,
        ] {
            let mut packed =
                SparsePath::new(&x, &labels, &weights, alpha, sign, Default::default()).unwrap();
            let mut reference =
                SparsePath::new(&dense, &labels, &weights, alpha, sign, Default::default())
                    .unwrap();
            for lambda in [20., 0.1, 0.02] {
                let m = packed.solve_sparse(lambda).unwrap();
                let r = reference.solve(lambda).unwrap();
                check_slice(packed.training_logits(), &r.logits(&dense));
                check_slice(
                    packed.training_logits(),
                    &x.logits(x.sample_rows(), m.intercept, &m.coefficients)
                        .unwrap(),
                );
                close(m.certificate.objective, r.certificate.unwrap().objective);
                assert!(m.certificate.kkt_max <= 1e-9 && m.certificate.dual_gap <= 1e-11);
                assert_eq!(m.coefficients.is_empty(), lambda == 20.);
            }
        }
    }
}

fn table(out: &Path, name: &str) -> Vec<csv::StringRecord> {
    csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(out.join(format!("amino_acid_{name}.tsv")))
        .unwrap()
        .records()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn fixed_holdout_is_training_only_and_reports_every_path_point() {
    let d = fixture();
    let p = d.path();
    let file = p.join("fit.yml");
    let out = p.join("run");
    fs::write(&file, format!("{BASE}{HOLDOUT}\n{MODELS}")).unwrap();
    fit(&file, &out).unwrap();
    let rows = table(&out, "models");
    assert_eq!(rows.len(), 4);
    assert_eq!(
        (&rows[0][4], &rows[0][12], &rows[0][18]),
        ("20.0", "0", "0")
    );
    assert_eq!((&rows[1][6], &rows[1][7], &rows[1][10]), ("4", "3", "7"));
    assert_eq!((&rows[2][6], &rows[2][7], &rows[2][8]), ("3", "3", "3.0"));
    let coef = table(&out, "coefficients");
    assert!(
        coef.iter()
            .all(|r| r[0].parse::<usize>().unwrap() < 3 || r[5].parse::<f64>().unwrap() <= 0.)
    );
    let predictions = table(&out, "predictions");
    assert_eq!(predictions.len(), 26);
    assert_eq!(
        predictions.iter().filter(|r| &r[1] == "validation").count(),
        12
    );
    assert!(predictions.iter().all(|r| &r[2] != "other"));
    fs::write(
        p.join("meta.tsv"),
        META.replace("e\t1", "e\t0").replace("f\t0", "f\t1"),
    )
    .unwrap();
    fs::write(
        p.join("og/OG1.fa"),
        ">a_1\nAAC\n>a_2\nCAC\n>b\nCAC\n>c\nA-C\n>d\nCGC\n>e\nCCC\n>g\nGMK",
    )
    .unwrap();
    fit(&file, &p.join("change")).unwrap();
    assert_eq!(coef, table(&p.join("change"), "coefficients"));
    let training = |rows: Vec<csv::StringRecord>| {
        rows.into_iter()
            .filter(|r| &r[1] == "training")
            .collect::<Vec<_>>()
    };
    assert_eq!(
        training(predictions),
        training(table(&p.join("change"), "predictions"))
    );
    assert!(fit(&file, &out).is_err());
}

#[test]
fn direct_grid_dispatches_each_alpha_in_input_order() {
    let d = fixture();
    let p = d.path();
    let file = p.join("fit.yml");
    let out = p.join("grid");
    fs::write(&file, format!("{BASE}conditions:\n  - {{name: joint, regularization: elastic_net, alpha: [1, 0, 0.5], lambda: 0.2}}\n")).unwrap();
    fit(&file, &out).unwrap();
    let models = table(&out, "models");
    let names: Vec<_> = models.iter().map(|r| &r[2]).collect();
    assert_eq!(names, ["lasso", "ridge", "elastic_net"]);
}

#[test]
fn fit_without_split_and_bad_inputs() {
    let d = fixture();
    let p = d.path();
    let file = p.join("fit.yml");
    fs::write(&file, format!("{BASE}{MODELS}")).unwrap();
    fit(&file, &p.join("all")).unwrap();
    let models = table(&p.join("all"), "models");
    assert_eq!(
        (&models[0][6], &models[0][7], &models[0][8]),
        ("7", "0", "6.0")
    );
    for (i, extra) in [
        MODELS.replace("lasso", "ridge, coefficient_constraint: nonnegative"),
        MODELS.replace("0.2, 0.8", "0.2, 1.01"),
        MODELS.replace("0.2, 0.8", "0.2, 0"), // sign constraint with Ridge
        MODELS.replace("0.05, 20", "20, 20"),
        format!("{MODELS}split: {{strategy: logo}}"),
        format!("{MODELS}sparse_solver: {{maxit: 0}}"),
        format!("{MODELS}sparse_solver: {{relative_thresh: -1}}"),
        format!("{MODELS}{HOLDOUT}").replace("[C]", "[A]"),
        format!("{MODELS}{HOLDOUT}").replace("[C]", "[Z]"),
        format!("{MODELS}write_site_means: true"),
    ]
    .iter()
    .enumerate()
    {
        fs::write(&file, format!("{BASE}{extra}")).unwrap();
        assert!(fit(&file, &p.join(format!("bad{i}"))).is_err(), "{extra}");
    }
}

struct Wide {
    reads: Cell<usize>,
    incomplete: bool,
    repeated: bool,
}
impl Wide {
    fn signal(&self, j: usize) -> f64 {
        if self.repeated && j < 10_000 {
            0.01
        } else if !self.repeated && j == 93_123 {
            1.
        } else {
            0.
        }
    }
}
impl Design for Wide {
    fn rows(&self) -> usize {
        4
    }
    fn cols(&self) -> usize {
        100_000
    }
    fn mul(&self, _: &[f64]) -> Vec<f64> {
        unreachable!()
    }
    fn transpose_mul(&self, _: &[f64]) -> Vec<f64> {
        unreachable!()
    }
}
impl ColumnDesign for Wide {
    fn column(&self, j: usize) -> Cow<'_, [f64]> {
        let a = self.signal(j);
        assert_ne!(a, 0.);
        self.reads.set(self.reads.get() + 1);
        Cow::Owned(vec![-a, a, -a, a])
    }
    fn visit_correlations(&self, r: &[f64], u: &[f64], mut emit: impl FnMut(usize, f64, f64)) {
        let dot = |v: &[f64]| v[1] + v[3] - v[0] - v[2];
        for j in 0..self.cols() - usize::from(self.incomplete) {
            let a = self.signal(j);
            if a != 0. {
                emit(j, a * dot(r), a * dot(u));
            } else {
                emit(j, 0., 0.);
            }
        }
    }
}
#[test]
fn streamed_path_decodes_working_columns_once_and_requires_complete_scan() {
    for incomplete in [false, true] {
        let x = Wide {
            reads: Cell::new(0),
            incomplete,
            repeated: false,
        };
        let mut path = SparsePath::new(
            &x,
            &[false, true, false, true],
            &[1.; 4],
            0.5,
            Constraint::None,
            Default::default(),
        )
        .unwrap();
        if incomplete {
            assert!(path.solve_sparse(20.).is_err());
            continue;
        }
        assert!(path.solve_sparse(20.).unwrap().coefficients.is_empty());
        assert_eq!(x.reads.get(), 0);
        for lambda in [0.3, 0.1, 0.04] {
            let m = path.solve_sparse(lambda).unwrap();
            assert_eq!(m.certificate.working_set, 1);
            assert_eq!(m.coefficients[0].0, 93_123);
            assert_eq!(x.reads.get(), 1);
        }
    }
}

#[test]
fn elastic_net_fits_repeated_residue_patterns_within_sweep_budget() {
    let d = tempdir().unwrap();
    let p = d.path();
    fs::create_dir(p.join("og")).unwrap();
    fs::write(p.join("meta.tsv"), "id\tstate\tgroup\na\t0\tA\nb\t1\tA\n").unwrap();
    let sites = 24;
    fs::write(
        p.join("og/X.fa"),
        format!(">a\n{}\n>b\n{}", "A".repeat(sites), "C".repeat(sites)),
    )
    .unwrap();
    // Each RMS-scaled site has opposite columns ±0.5/R. Choose the
    // penalty so the symmetric solution has logits ±log(3).
    let rms = (0.5 * sites as f64).sqrt();
    let beta = 3f64.ln() * rms / sites as f64;
    let lambda = (0.25 / rms) / (0.98 + 0.02 * beta);
    let cfg = p.join("fit.yml");
    fs::write(
        &cfg,
        format!(
            "{BASE}sparse_solver: {{maxit: 1000, thresh: 1e-13}}
conditions:
  - {{feature_weighting: none, name: tied, regularization: elastic_net, alpha: 0.98, lambda: {lambda}}}
"
        ),
    )
    .unwrap();
    let out = p.join("fit");
    fit(&cfg, &out).unwrap();
    let coefficients = table(&out, "coefficients");
    assert_eq!(coefficients.len(), 2 * sites);
    for r in coefficients {
        let expected = if &r[3] == "A" { -beta } else { beta };
        assert!((r[5].parse::<f64>().unwrap() - expected).abs() < 1e-6);
    }
    let preds = table(&out, "predictions");
    assert_eq!(preds.len(), 2);
    for r in preds {
        let expected = if &r[2] == "a" { 0.25 } else { 0.75 };
        assert!((r[6].parse::<f64>().unwrap() - expected).abs() < 1e-7);
    }
}

// Independent training matrix. Sample a mixes two sequences, sample c
// has a gap at the second position, and e carries a partly novel mixture.
fn dense_reference() -> Mat<f64> {
    let rows = [
        [0.125, -0.125, 1. / 3., -1. / 3., 0.5, -0.25, -0.25],
        [-0.375, 0.375, 1. / 3., -1. / 3., -0.5, 0.75, -0.25],
        [0.625, -0.625, 0., 0., -0.5, -0.25, 0.75],
        [-0.375, 0.375, -2. / 3., 2. / 3., 0.5, -0.25, -0.25],
    ];
    Mat::from_fn(4, 7, |i, j| rows[i][j])
}

#[test]
fn gram_matches_dense_with_partial_novel_residues_and_threads() {
    let d = fixture();
    let store = Store::open(&d.path().join("data.yml")).unwrap();
    let x = AminoDesign::build(
        &store,
        &[vec![1, 2, 3], vec![4]],
        SiteFilter {
            min_sample_fraction: 0.75,
            ..Default::default()
        },
    )
    .unwrap();
    let dense = dense_reference();
    let expected = &dense * dense.transpose();
    let v = Mat::from_fn(3, 7, |i, j| {
        if j < 2 {
            [0.3125, 0., -0.375][i] * [1., -1.][j]
        } else {
            0.
        }
    });
    let cross = &v * dense.transpose();
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| x.gram(&[5, 6, 7]).unwrap())
    };
    let a = run(1);
    let b = run(4);
    assert_eq!(a.train, b.train);
    assert_eq!(a.validation, b.validation);
    for j in 0..4 {
        check_slice(a.train.col_as_slice(j), expected.col_as_slice(j));
        check_slice(a.validation.col_as_slice(j), cross.col_as_slice(j));
    }
    assert_eq!(x.gram(&[]).unwrap().train, a.train);
    assert!(x.gram(&[5, 5]).is_err());
    assert!(x.gram(&[8]).is_err());
}

fn read_tsv(out: &Path, name: &str) -> Vec<csv::StringRecord> {
    csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(out.join(name))
        .unwrap()
        .records()
        .map(Result::unwrap)
        .collect()
}

const ALL: &str = "conditions:
  - {feature_weighting: none, name: Ridge, regularization: ridge, lambda: [0.004, 0.2, 0.000001]}
  - {feature_weighting: none, name: Lasso, regularization: lasso, lambda: [0.04, 100]}
  - {feature_weighting: none, name: ElasticNet, regularization: elastic_net, lambda: 0.04, alpha: 0.5}
  - {feature_weighting: none, name: default, lambda: 0.1}
";

// Compute the fold-wide RMS independently from the centered dense rows.
fn normalize_training(x: &mut Mat<f64>, weights: &[f64]) -> f64 {
    let energy = (0..x.nrows())
        .map(|i| weights[i] * (0..x.ncols()).map(|j| x[(i, j)].powi(2)).sum::<f64>())
        .sum::<f64>();
    let scale = (weights.iter().sum::<f64>() / energy).sqrt();
    for j in 0..x.ncols() {
        for v in x.col_as_slice_mut(j) {
            *v *= scale;
        }
    }
    scale
}

#[test]
fn all_families_report_weighted_contributions_and_ridge_matches_dense() {
    let d = fixture();
    let p = d.path();
    let out = p.join("fits");
    fs::write(p.join("meta.tsv"), META.replace("c\t0\tB", "c\t0\tA")).unwrap();
    let file = p.join("fit.yml");
    fs::write(&file, format!("{BASE}{HOLDOUT}\n{ALL}")).unwrap();
    fit(&file, &out).unwrap();
    let models = table(&out, "models");
    assert_eq!(models.len(), 7);
    assert_eq!(models.iter().filter(|r| !r[24].is_empty()).count(), 1);
    let predictions = table(&out, "predictions");
    let coef = table(&out, "coefficients");
    let effects = read_tsv(&out, "residue_effects.tsv");
    let sites = read_tsv(&out, "site_importance.tsv");
    let ogs = read_tsv(&out, "orthogroup_importance.tsv");
    assert_eq!((effects.len(), sites.len(), ogs.len()), (49, 21, 14));
    let mut x = dense_reference();
    let w = [0.5, 1., 0.5, 1.];
    let scale = normalize_training(&mut x, &w);
    let sd = |z: &[f64]| {
        let mean = z.iter().zip(w).map(|(v, t)| v * t).sum::<f64>() / 3.;
        (z.iter()
            .zip(w)
            .map(|(v, t)| t * (v - mean).powi(2))
            .sum::<f64>()
            / 3.)
            .sqrt()
    };
    for m in &models {
        let id = &m[0];
        let rows = effects.iter().filter(|r| &r[0] == id).collect::<Vec<_>>();
        let beta = rows
            .iter()
            .map(|r| r[5].parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(beta.len(), 7);
        let nonzero = coef.iter().filter(|r| &r[0] == id).collect::<Vec<_>>();
        // Tiny slopes are kept for exact replay but excluded from reported counts.
        assert_eq!(
            beta.iter().filter(|b| b.abs() > 1e-12).count(),
            m[12].parse::<usize>().unwrap()
        );
        let gap = m[15].parse::<f64>().unwrap();
        let relative = m[31].parse::<f64>().unwrap();
        assert!((0.0..=1e-11).contains(&gap) && (0.0..=1e-8).contains(&relative));
        close(
            relative,
            gap / (m[14].parse::<f64>().unwrap() / m[8].parse::<f64>().unwrap()),
        );
        for (r, &b) in rows.iter().zip(&beta) {
            let saved = nonzero
                .iter()
                .find(|s| s[1] == r[1] && s[2] == r[2] && s[3] == r[3]);
            assert_eq!(b, saved.map_or(0., |s| s[5].parse::<f64>().unwrap()));
        }
        let intercept = m[13].parse::<f64>().unwrap();
        let train = x.mul(&beta);
        let validation = [
            0.3125 * scale * (beta[0] - beta[1]),
            0.,
            -0.375 * scale * (beta[0] - beta[1]),
        ];
        for pred in predictions.iter().filter(|r| &r[0] == id) {
            let i = "abcdefg".find(&pred[2]).unwrap();
            let z = if i < 4 { train[i] } else { validation[i - 4] };
            assert!((pred[5].parse::<f64>().unwrap() - intercept - z).abs() < 1e-9);
        }
        if &m[2] == "ridge" {
            assert!(m[25].parse::<f64>().unwrap() <= 1e-10);
            let l = m[4].parse::<f64>().unwrap();
            let y = [false, true, false, true];
            let reference = phenoradar::solver::ridge(&x, &y, &w, l).unwrap();
            let tol = if l < 1e-5 { 2e-4 } else { 1e-8 };
            assert!((intercept - reference.intercept).abs() < tol);
            assert!(
                beta.iter()
                    .zip(&reference.beta)
                    .all(|(u, v)| (u - v).abs() < tol)
            );
            let obj = train
                .iter()
                .zip(w)
                .zip(y)
                .map(|((&v, t), label)| {
                    t * ((if label { -1. } else { 1. }) * (v + intercept))
                        .exp()
                        .ln_1p()
                })
                .sum::<f64>()
                + 0.5 * l * beta.iter().map(|v| v * v).sum::<f64>();
            close(obj, m[14].parse().unwrap());
        }
        let score = |cols: std::ops::Range<usize>| {
            sd(&(0..4)
                .map(|i| cols.clone().map(|j| x[(i, j)] * beta[j]).sum::<f64>())
                .collect::<Vec<_>>())
        };
        let site_values = [score(0..2), score(2..4), score(4..7)];
        let og_values = [score(0..4), score(4..7)];
        for cols in [0..2, 2..4, 4..7] {
            let mu = cols
                .clone()
                .map(|j| beta[j] * rows[j][4].parse::<f64>().unwrap())
                .sum::<f64>();
            for j in cols {
                close(rows[j][7].parse().unwrap(), scale);
                close(rows[j][6].parse().unwrap(), (beta[j] - mu) * scale);
            }
        }
        for (table, values) in [
            (&sites, site_values.as_slice()),
            (&ogs, og_values.as_slice()),
        ] {
            let sum = values.iter().sum::<f64>();
            let mut cum = 0.;
            let mut prev = f64::INFINITY;
            for (rank, r) in table.iter().filter(|s| &s[0] == id).enumerate() {
                let ix = if &r[2] == "OG3" {
                    values.len() - 1
                } else if values.len() == 2 {
                    0
                } else {
                    r[3].parse::<usize>().unwrap() - 1
                };
                let raw = values[ix];
                let share = if sum > 0. { raw / sum } else { 0. };
                cum += share;
                assert_eq!(r[1].parse::<usize>().unwrap(), rank + 1);
                assert!(prev + 1e-12 >= raw);
                prev = raw;
                close(raw, r[4].parse().unwrap());
                close(share, r[5].parse().unwrap());
                close(cum, r[6].parse().unwrap());
            }
        }
    }
    // Validation sequence and label changes must not enter any fit statistic.
    fs::write(
        p.join("og/OG1.fa"),
        ">a_1\nAAC\n>a_2\nCAC\n>b\nCAC\n>c\nA-C\n>d\nCGC\n>e\nCCC\n>f\nAAA\n>g\nGMK",
    )
    .unwrap();
    fs::write(
        p.join("meta.tsv"),
        META.replace("c\t0\tB", "c\t0\tA").replace("e\t1", "e\t0"),
    )
    .unwrap();
    let next = p.join("perturb");
    fit(&file, &next).unwrap();
    for name in [
        "site_importance.tsv",
        "orthogroup_importance.tsv",
        "residue_effects.tsv",
        "amino_acid_coefficients.tsv",
    ] {
        assert_eq!(
            fs::read(out.join(name)).unwrap(),
            fs::read(next.join(name)).unwrap()
        );
    }
}

#[test]
fn intercept_only_retains_headers_without_inventing_features() {
    let d = tempdir().unwrap();
    let p = d.path();
    fs::create_dir(p.join("og")).unwrap();
    fs::write(
        p.join("meta.tsv"),
        "id\tstate\tgroup\na\t0\tA\nb\t1\tA\nc\t1\tB\n",
    )
    .unwrap();
    fs::write(p.join("og/OG.fa"), ">a\nAC\n>b\nAC\n>c\nAC\n").unwrap();
    let f = p.join("fit.yml");
    fs::write(&f, format!("{BASE}{ALL}")).unwrap();
    let out = p.join("fits");
    fit(&f, &out).unwrap();
    for name in [
        "site_importance.tsv",
        "orthogroup_importance.tsv",
        "residue_effects.tsv",
        "amino_acid_coefficients.tsv",
    ] {
        assert!(read_tsv(&out, name).is_empty());
        assert!(
            fs::read_to_string(out.join(name))
                .unwrap()
                .starts_with("model_id\t")
        );
    }
    let preds = table(&out, "predictions");
    assert_eq!(preds.len(), 21);
    for r in preds {
        assert!((r[6].parse::<f64>().unwrap() - 2. / 3.).abs() < 1e-10);
    }
}

#[test]
fn identical_profiles_with_discordant_labels_at_weak_penalty() {
    let d = tempdir().unwrap();
    let p = d.path();
    fs::create_dir(p.join("og")).unwrap();
    fs::write(p.join("meta.tsv"),"id\tstate\tgroup\na\t0\tA\nb\t1\tA\nc\t0\tB\nd\t0\tB\ne\t1\tB\nf\t1\tA\ng\t0\tC\nh\t1\tC\n").unwrap();
    fs::write(
        p.join("og/OG.fa"),
        ">a\nACD\n>b\nACD\n>c\nCCD\n>d\nCCE\n>e\nCCE\n>f\nACD\n>g\nCCE\n>h\nCCE\n",
    )
    .unwrap();
    let f = p.join("fit.yml");
    fs::write(
        &f,
        format!("{BASE}conditions:\n  - {{feature_weighting: none, name: ridge, regularization: ridge, lambda: [0.1, 0.000001, 0.00000001]}}\n"),
    )
    .unwrap();
    let out = p.join("fits");
    fit(&f, &out).unwrap();
    let models = table(&out, "models");
    assert_eq!(models.len(), 3);
    let all = table(&out, "predictions");
    let coef = table(&out, "coefficients");
    let mut x = Mat::from_fn(8, 4, |i, j| {
        let a = if matches!(i, 0 | 1 | 5) { 1. } else { 0. };
        let d = if matches!(i, 0 | 1 | 2 | 5) { 1. } else { 0. };
        [a - 0.375, 0.375 - a, d - 0.5, 0.5 - d][j]
    });
    normalize_training(&mut x, &[1., 0.5, 0.5, 0.5, 1., 0.5, 1., 1.]);
    for m in &models {
        assert!(m[25].parse::<f64>().unwrap() < 1e-10);
        let b = coef
            .iter()
            .filter(|r| r[0] == m[0])
            .map(|r| r[5].parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        let z = x.mul(&b);
        let bias = m[13].parse::<f64>().unwrap();
        let l = m[4].parse::<f64>().unwrap();
        let mut g = vec![0.; 8];
        for r in all.iter().filter(|r| r[0] == m[0]) {
            let i = "abcdefgh".find(&r[2]).unwrap();
            assert!((r[5].parse::<f64>().unwrap() - z[i] - bias).abs() < 1e-8);
            let wt = if matches!(i, 1 | 2 | 3 | 5) { 0.5 } else { 1. };
            g[i] = wt * (1. / (1. + (-z[i] - bias).exp()) - r[4].parse::<f64>().unwrap());
        }
        assert!(g.iter().sum::<f64>().abs() < 1e-9);
        assert!(
            x.transpose_mul(&g)
                .iter()
                .zip(b)
                .all(|(v, u)| (v + l * u).abs() < 1e-9)
        );
    }
}

fn paired_fixture() -> TempDir {
    let d = fixture();
    fs::write(
        d.path().join("og/OG3.fa"),
        ">a\nK\n>b\nL\n>c\nK\n>d\nL\n>e\nK\n>f\nL\n>g\nK",
    )
    .unwrap();
    d
}

#[test]
fn site_cross_design_matches_hand_computed_columns_gram_and_sparse_fits() {
    use phenoradar::amino::design::Weighting::*;
    let d = paired_fixture();
    let store = Store::open(&d.path().join("data.yml")).unwrap();
    let filter = SiteFilter {
        min_sample_fraction: 0.75,
        ..Default::default()
    };
    let mut x = AminoDesign::build(&store, &[vec![1, 2], vec![3, 4]], filter).unwrap();
    let y = [false, true, false, true];
    let w = [1.; 4];
    let raw = [
        [0.125, -0.375, 0.625, -0.375],
        [1. / 3., 1. / 3., 0., -2. / 3.],
        [0.5, -0.5, 0.5, -0.5],
    ];
    let valid = [[0.3125, 0., -0.375], [0., 0., 0.], [0.5, -0.5, 0.5]];
    // OG1 position 2 has only one usable group, so its cross weight is zero.
    for (kind, u) in [(SiteCross, [1., 0., 2.]), (None, [1., 1., 1.])] {
        x.set_weighting(kind, &y, &w).unwrap();
        let denom: f64 = u[0] * 0.34375 + u[1] / 3. + u[2] * 0.5;
        let scales = u.map(|v| (v / denom).sqrt());
        let factor = |j: usize| scales[j / 2] * [1., -1.][j % 2];
        let dense = Mat::from_fn(4, 6, |i, j| raw[j / 2][i] * factor(j));
        let v = Mat::from_fn(3, 6, |i, j| valid[j / 2][i] * factor(j));
        let gram = x.gram(&[5, 6, 7]).unwrap();
        let train = &dense * dense.transpose();
        let test = &v * dense.transpose();
        for j in 0..6 {
            close(x.feature(j).scale, scales[j / 2]);
            check_slice(&x.column(j), dense.col_as_slice(j));
        }
        for j in 0..4 {
            check_slice(gram.train.col_as_slice(j), train.col_as_slice(j));
            check_slice(gram.validation.col_as_slice(j), test.col_as_slice(j));
        }
        for alpha in [1., 0.5] {
            let mut path =
                SparsePath::new(&x, &y, &w, alpha, Constraint::None, Default::default()).unwrap();
            let mut reference =
                SparsePath::new(&dense, &y, &w, alpha, Constraint::None, Default::default())
                    .unwrap();
            let peak = path.lambda_max().unwrap();
            close(peak, reference.lambda_max().unwrap());
            for ratio in [1., 0.2, 0.05] {
                let a = path.solve_sparse(peak * ratio).unwrap();
                let b = reference.solve(peak * ratio).unwrap();
                assert_eq!(a.coefficients.is_empty(), ratio == 1.);
                close(a.certificate.objective, b.certificate.unwrap().objective);
                check_slice(
                    &x.logits(&[5, 6, 7], a.intercept, &a.coefficients).unwrap(),
                    &b.logits(&v),
                );
            }
            assert!(path.lambda_max().is_err());
        }
    }
    let mut one = AminoDesign::build(&store, &[vec![1, 2]], filter).unwrap();
    one.set_weighting(SiteCross, &y[..2], &w[..2]).unwrap();
    close(
        one.feature(0).scale,
        (0.5_f64 / (0.5 * 0.125 + 2. * 0.5)).sqrt(),
    );
    assert!(one.set_weighting(SiteCross, &y, &w).is_err());
    // A single paired group in the entire training set still supplies a contrast.
    x.set_weighting(SiteCross, &[false, true, false, false], &w)
        .unwrap();
    close(
        x.feature(0).scale,
        (0.5_f64 / (0.5 * 0.34375 + 2. * 0.5)).sqrt(),
    );
    assert!(
        x.set_weighting(SiteCross, &[false, false, true, true], &w)
            .is_err()
    );
    x.set_weighting(SiteCross, &[true, false, false, true], &w)
        .unwrap();
    assert!((0..6).all(|j| x.feature(j).scale == 0.));
    let gram = x.gram(&[5, 6, 7]).unwrap();
    assert_eq!(gram.train, Mat::<f64>::zeros(4, 4));
    assert_eq!(gram.validation, Mat::<f64>::zeros(3, 4));
}

#[test]
fn weighted_fits_export_reproducible_effects_and_training_only_ratios() {
    let d = paired_fixture();
    let p = d.path();
    let file = p.join("fit.yml");
    let out = p.join("fit");
    let mut yaml = format!("{BASE}{HOLDOUT}\nconditions:\n");
    for method in ["site_cross", "none"] {
        for (name, settings) in [
            ("ridge", "lambda: 0.2"),
            ("lasso", "lambda_scale: ratio, lambda: [0.2, 1]"),
            (
                "elastic_net",
                "alpha: [0.2, 0.5, 0.9], lambda_scale: ratio, lambda: [0.2, 1]",
            ),
        ] {
            yaml.push_str(&format!("  - {{name: {method}_{name}, regularization: {name}, feature_weighting: {method}, {settings}}}\n"));
        }
    }
    fs::write(&file, yaml).unwrap();
    fit(&file, &out).unwrap();
    let models = table(&out, "models");
    assert_eq!(models.len(), 18);
    let predictions = table(&out, "predictions");
    let effects = read_tsv(&out, "residue_effects.tsv");
    let sites = read_tsv(&out, "site_importance.tsv");
    let coefs = table(&out, "coefficients");
    for m in &models {
        let id = &m[0];
        let weighted = m[1].starts_with("site_cross_");
        assert_eq!(&m[27], if weighted { "site_cross" } else { "none" });
        let r: Vec<_> = effects.iter().filter(|r| &r[0] == id).collect();
        let f = |j: usize, c: usize| r[j][c].parse::<f64>().unwrap();
        if &m[2] == "ridge" {
            assert!(m[28].is_empty() && m[29].is_empty() && !m[24].is_empty());
        } else {
            let ratio = m[29].parse::<f64>().unwrap();
            let alpha = m[3].parse::<f64>().unwrap();
            let max = m[28].parse::<f64>().unwrap();
            close(max, f(4, 7) / alpha);
            close(m[4].parse().unwrap(), max * ratio);
            assert_eq!(&m[12] == "0", ratio == 1.);
        }
        for c in coefs.iter().filter(|r| &r[0] == id) {
            let j = r
                .iter()
                .position(|v| v[1] == c[1] && v[2] == c[2] && v[3] == c[3])
                .unwrap();
            close(f(j, 7), c[6].parse().unwrap());
        }
        let plain_scale = 1. / (0.34375_f64 + 1. / 3. + 0.5).sqrt();
        close(f(2, 7), if weighted { 0. } else { plain_scale });
        let second = (f(2, 5) - f(3, 5)) * f(2, 7);
        let b = (f(0, 5) - f(1, 5)) * f(0, 7);
        let a = (f(4, 5) - f(5, 5)) * f(4, 7);
        close(f(0, 6), 0.625 * b);
        close(f(4, 6), 0.5 * a);
        let intercept = m[13].parse::<f64>().unwrap();
        for pred in predictions
            .iter()
            .filter(|r| &r[0] == id && &r[1] == "validation")
        {
            let delta = match &pred[2] {
                "e" => 0.3125 * b + 0.5 * a,
                "f" => -0.5 * a,
                "g" => -0.375 * b + 0.5 * a,
                _ => panic!(),
            };
            close(pred[5].parse().unwrap(), intercept + delta);
        }
        for s in sites.iter().filter(|r| &r[0] == id) {
            let expected = match (&s[2], &s[3]) {
                ("OG1", "1") => b.abs() * 0.171875_f64.sqrt(),
                ("OG1", "2") => second.abs() / 6_f64.sqrt(),
                ("OG3", "1") => a.abs() * 0.5,
                _ => panic!(),
            };
            close(s[4].parse().unwrap(), expected);
        }
    }
    fs::write(p.join("meta.tsv"), META.replace("e\t1", "e\t0")).unwrap();
    fs::write(
        p.join("og/OG3.fa"),
        ">a\nK\n>b\nL\n>c\nK\n>d\nL\n>e\nM\n>f\nM\n>g\nM",
    )
    .unwrap();
    let next = p.join("changed");
    fit(&file, &next).unwrap();
    assert_eq!(effects, read_tsv(&next, "residue_effects.tsv"));
    for (a, b) in models.iter().zip(table(&next, "models")) {
        assert_eq!(a[28], b[28]);
    }
}

#[test]
fn lambda_max_respects_sign_and_bad_condition_settings_are_rejected() {
    let x = Mat::from_fn(2, 1, |i, _| i as f64);
    for (sign, expected) in [
        (Constraint::None, 3.),
        (Constraint::Nonnegative, 3.),
        (Constraint::Nonpositive, 0.),
    ] {
        let path = SparsePath::new(
            &x,
            &[false, true],
            &[1., 3.],
            0.25,
            sign,
            Default::default(),
        )
        .unwrap();
        close(path.lambda_max().unwrap(), expected);
    }
    let d = fixture();
    let p = d.path();
    let file = p.join("invalid.yml");
    // Both paired blocks have zero contrast in OG1 and conflicting directions in OG3.
    fs::write(p.join("og/OG1.fa"), ">a\nA\n>b\nA\n>c\nC\n>d\nC\n").unwrap();
    for (i, settings) in [
        "regularization: ridge, lambda_scale: ratio, lambda: 0.5",
        "regularization: lasso, lambda_scale: ratio, lambda: 1.1",
        "regularization: lasso, lambda_scale: relative, lambda: 0.5",
        "regularization: lasso, feature_weighting: unknown, lambda: 0.5",
        "regularization: lasso, feature_weighing: site_cross, lambda: 0.5",
        "regularization: lasso, feature_weighting: site_cross, lambda_scale: ratio, lambda: 0.5",
    ]
    .iter()
    .enumerate()
    {
        fs::write(
            &file,
            format!("{BASE}{HOLDOUT}\nconditions:\n  - {{name: bad, {settings}}}\n"),
        )
        .unwrap();
        let err = fit(&file, &p.join(format!("out{i}"))).unwrap_err();
        if i == 5 {
            assert!(format!("{err:#}").contains("lambda_max is zero"));
        }
    }
}

#[test]
fn wide_elastic_net_certifies_a_saturated_working_set() {
    use phenoradar::config::{ElasticNetMethod, SparseOptions};
    for elastic_net in [ElasticNetMethod::ProxNewton, ElasticNetMethod::DualNewton] {
        let x = Wide {
            reads: Cell::new(0),
            incomplete: false,
            repeated: true,
        };
        let mut path = SparsePath::new(
            &x,
            &[false, true, false, true],
            &[1.; 4],
            0.5,
            Constraint::None,
            SparseOptions {
                elastic_net,
                ..Default::default()
            },
        )
        .unwrap();
        let peak = path.lambda_max().unwrap();
        close(peak, 0.04);
        let expected = 3_f64.ln();
        // At ±log(3) each active gradient is -0.01. The 10,000
        // identical columns have equal slopes and unit row norm.
        let lambda = 0.01 / (0.5 + 0.5 * expected / 100.);
        let model = path.solve_sparse(lambda).unwrap();
        if elastic_net == ElasticNetMethod::DualNewton {
            assert_eq!(model.method, phenoradar::sparse::SparseMethod::DualNewton);
        }
        assert_eq!(model.coefficients.len(), 10_000);
        assert_eq!(x.reads.get(), 10_000);
        assert!(model.certificate.dual_gap <= 1e-11 && model.certificate.kkt_max <= 1e-9);
        for (&z, sign) in path.training_logits().iter().zip([-1., 1., -1., 1.]) {
            assert!((z - sign * expected).abs() < 1e-8);
        }
    }
}

const SELECT_GRID:&str="conditions:
  - {name: Ridge, regularization: ridge, feature_weighting: site_cross, lambda: [0.1, 1]}
  - {name: Elastic, regularization: elastic_net, feature_weighting: site_cross, alpha: [0.2, 0.9], lambda_scale: ratio, lambda: [0.1, 0.5]}
  - {name: Lasso, regularization: lasso, feature_weighting: site_cross, lambda_scale: ratio, lambda: [0.1, 0.5]}
";
const SELECT_OPT: &str =
    "model_selection: {lambda_search: auto, inner_cv_strategy: logo, selection_metric: log_loss}\n";
const FIXED_OPT: &str = "model_selection: {lambda_search: fixed, inner_cv_strategy: logo, selection_metric: log_loss}\n";

#[test]
fn packed_dual_newton_selects_ratio_paths_and_only_changes_elastic_net() {
    let d = subset_fixture();
    let p = d.path();
    let file = p.join("nested.yml");
    let yaml = format!("{BASE}split: {{strategy: logo}}\n{FIXED_OPT}{SELECT_GRID}");
    for method in ["prox_newton", "dual_newton"] {
        fs::write(
            &file,
            format!("{yaml}sparse_solver: {{elastic_net: {method}}}\n"),
        )
        .unwrap();
        let out = p.join(method);
        fit(&file, &out).unwrap();
        let models = table(&out, "models");
        assert_eq!(models.len(), 9);
        for m in models {
            match &m[2] {
                "elastic_net" if method == "dual_newton" => assert_eq!(&m[26], "dual_newton"),
                "lasso" | "elastic_net" => assert_eq!(&m[26], "prox_newton"),
                "ridge" => assert_eq!(&m[26], "gram"),
                _ => unreachable!(),
            }
        }
    }
    for (file, field) in [("inner_scores.tsv", 10), ("amino_acid_predictions.tsv", 6)] {
        let a = read_tsv(&p.join("prox_newton"), file);
        let b = read_tsv(&p.join("dual_newton"), file);
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            let delta = x[field].parse::<f64>().unwrap() - y[field].parse::<f64>().unwrap();
            assert!(delta.abs() < 1e-6);
        }
    }
    fs::write(
        &file,
        format!("{yaml}sparse_solver: {{elastic_net: bad}}\n"),
    )
    .unwrap();
    assert!(fit(&file, &p.join("bad")).is_err());
}

#[test]
fn parallel_alpha_batches_preserve_grid_and_selection_order() {
    let d = subset_fixture();
    let p = d.path();
    let grid = SELECT_GRID.replace("[0.2, 0.9]", "[0.2, 0.9, 0.3, 0.7]");
    let file = p.join("grid.yml");
    for (label, opt) in [("grid", ""), ("selected", SELECT_OPT)] {
        let mut reference = None;
        for threads in [1, 4] {
            let base = BASE.replace("threads: 2", &format!("threads: {threads}"));
            fs::write(&file, format!("{base}{opt}{grid}")).unwrap();
            let out = p.join(format!("{label}-{threads}"));
            fit(&file, &out).unwrap();
            let mut names = vec![
                "amino_acid_predictions",
                "amino_acid_coefficients",
                "residue_effects",
                "site_importance",
                "orthogroup_importance",
            ];
            if !opt.is_empty() {
                names.extend(["inner_scores", "selection"]);
            }
            let tables: Vec<_> = names
                .iter()
                .map(|s| read_tsv(&out, &format!("{s}.tsv")))
                .collect();
            if threads == 4 {
                fs::write(
                    &file,
                    format!("{base}{opt}{grid}").replace("output_compression: none\n", ""),
                )
                .unwrap();
                let compressed = p.join(format!("{label}-zstd"));
                fit(&file, &compressed).unwrap();
                for s in names {
                    let file = fs::File::open(compressed.join(format!("{s}.tsv.zst"))).unwrap();
                    assert_eq!(
                        zstd::stream::decode_all(file).unwrap(),
                        fs::read(out.join(format!("{s}.tsv"))).unwrap()
                    );
                }
            }
            if let Some(expected) = &reference {
                assert_eq!(expected, &tables);
            } else {
                reference = Some(tables);
            }
        }
    }
}

#[test]
fn selected_only_uses_inner_scores_but_writes_outer_and_final_effects() {
    let d = paired_fixture();
    let p = d.path();
    fs::write(
        p.join("og/OG3.fa"),
        ">a\nK\n>b\nL\n>c\nK\n>d\nL\n>e\nL\n>f\nK\n>g\nL",
    )
    .unwrap();
    let file = p.join("selection.yml");
    for (tag, split, n, inner) in [("cv", "split: {strategy: logo}", 3, 2), ("final", "", 1, 3)] {
        let out = p.join(tag);
        fs::write(&file, format!("{BASE}{split}\n{FIXED_OPT}{SELECT_GRID}")).unwrap();
        fit(&file, &out).unwrap();
        let scores = read_tsv(&out, "inner_scores.tsv");
        let summary = read_tsv(&out, "selection.tsv");
        let models = table(&out, "models");
        let preds = table(&out, "predictions");
        let effects = read_tsv(&out, "residue_effects.tsv");
        assert_eq!(scores.len(), n * inner * 8);
        assert_eq!(summary.len(), n * 8);
        assert_eq!(models.len(), n * 3);
        assert_eq!(
            effects.len(),
            models
                .iter()
                .map(|m| m[10].parse::<usize>().unwrap())
                .sum::<usize>()
        );
        for m in &models {
            let chosen = summary
                .iter()
                .filter(|r| r[0] == m[1] && r[1] == m[30] && &r[11] == "true")
                .collect::<Vec<_>>();
            assert_eq!(chosen.len(), 1);
            let r = chosen[0];
            assert_eq!(m[3], r[5]);
            assert_eq!(if &r[6] == "ratio" { &m[29] } else { &m[4] }, &r[7]);
            let scored = scores
                .iter()
                .filter(|s| s[0] == r[0] && s[1] == r[1] && s[6] == r[5] && s[7] == r[7])
                .collect::<Vec<_>>();
            assert_eq!(scored.len(), inner);
            close(
                scored
                    .iter()
                    .map(|s| s[10].parse::<f64>().unwrap())
                    .sum::<f64>()
                    / inner as f64,
                r[8].parse().unwrap(),
            );
            for v in summary.iter().filter(|s| s[0] == r[0] && s[1] == r[1]) {
                assert!(v[8].parse::<f64>().unwrap() >= r[8].parse::<f64>().unwrap());
            }
            let validation = preds
                .iter()
                .filter(|v| v[0] == m[0] && &v[1] == "validation")
                .collect::<Vec<_>>();
            assert_eq!(validation.is_empty(), tag == "final");
            for v in validation {
                for s in &scored {
                    assert!(
                        !s[3]
                            .split_whitespace()
                            .chain(s[4].split_whitespace())
                            .any(|g| g == &v[3])
                    );
                }
            }
            for name in ["site_importance.tsv", "orthogroup_importance.tsv"] {
                assert!(read_tsv(&out, name).iter().any(|s| s[0] == m[0]));
            }
        }
    }
}

#[test]
fn selection_ignores_outer_labels_and_matches_direct_selected_fits() {
    let d = paired_fixture();
    let p = d.path();
    let file = p.join("selection.yml");
    let out = p.join("selected");
    fs::write(&file, format!("{BASE}{HOLDOUT}\n{SELECT_OPT}{SELECT_GRID}")).unwrap();
    fit(&file, &out).unwrap();
    let mut direct = format!("{BASE}{HOLDOUT}\nconditions:\n");
    for m in table(&out, "models") {
        let tail = if &m[1] == "Elastic" {
            format!(", alpha: {}", &m[3])
        } else {
            String::new()
        };
        direct += &format!(
            "  - {{name: {}, regularization: {}, feature_weighting: site_cross, lambda: {}{tail}}}\n",
            &m[1], &m[2], &m[4]
        );
    }
    let fixed = p.join("fixed");
    fs::write(&file, direct).unwrap();
    fit(&file, &fixed).unwrap();
    for name in [
        "residue_effects.tsv",
        "site_importance.tsv",
        "orthogroup_importance.tsv",
        "amino_acid_predictions.tsv",
        "amino_acid_coefficients.tsv",
    ] {
        assert_eq!(read_tsv(&out, name), read_tsv(&fixed, name));
    }
    fs::write(&file, format!("{BASE}{HOLDOUT}\n{SELECT_OPT}{SELECT_GRID}")).unwrap();
    fs::write(p.join("meta.tsv"), META.replace("e\t1", "e\t0")).unwrap();
    fs::write(
        p.join("og/OG3.fa"),
        ">a\nK\n>b\nL\n>c\nK\n>d\nL\n>e\nM\n>f\nM\n>g\nM",
    )
    .unwrap();
    let next = p.join("changed");
    fit(&file, &next).unwrap();
    for name in [
        "selection.tsv",
        "inner_scores.tsv",
        "site_importance.tsv",
        "orthogroup_importance.tsv",
    ] {
        assert_eq!(read_tsv(&out, name), read_tsv(&next, name));
    }
}

#[test]
fn insufficient_groups_skip_search_and_use_the_requested_ratio() {
    let d = paired_fixture();
    let p = d.path();
    let file = p.join("one.yml");
    let out = p.join("one");
    let yaml = format!(
        "{BASE}split: {{strategy: fixed_holdout, training_group_ids: [A], validation_group_ids: [B]}}\nmodel_selection: {{insufficient_groups_lambda: 0.25, insufficient_groups_alpha: 0.7}}\n{SELECT_GRID}"
    );
    fs::write(&file, &yaml).unwrap();
    fit(&file, &out).unwrap();
    let m = table(&out, "models");
    assert_eq!(m.len(), 3);
    close(m[0][4].parse().unwrap(), 0.25);
    assert_eq!(&m[1][6], "2");
    assert_eq!(&m[1][26], "dual_newton");
    close(m[1][3].parse().unwrap(), 0.7);
    close(m[1][29].parse().unwrap(), 0.25);
    assert!(read_tsv(&out, "inner_scores.tsv").is_empty());
    assert!(
        read_tsv(&out, "selection.tsv")
            .iter()
            .all(|r| &r[3] == "insufficient_groups")
    );
    fs::write(&file, yaml.replace("lambda: 0.25", "lambda: 1.5")).unwrap();
    assert!(fit(&file, &p.join("invalid")).is_err());
}

#[test]
fn compact_lookahead_preserves_sparse_paths_and_batched_validation() {
    use phenoradar::amino::design::Weighting;
    let d = paired_fixture();
    let store = Store::open(&d.path().join("data.yml")).unwrap();
    let mut x = AminoDesign::build(
        &store,
        &[vec![1, 2], vec![3, 4]],
        SiteFilter {
            min_sample_fraction: 0.75,
            ..Default::default()
        },
    )
    .unwrap();
    let y = [false, true, false, true];
    let w = [1.; 4];
    x.set_weighting(Weighting::SiteCross, &y, &w).unwrap();
    for alpha in [0.1, 0.9, 1.] {
        for dir in [
            Constraint::None,
            Constraint::Nonpositive,
            Constraint::Nonnegative,
        ] {
            let make = || SparsePath::new(&x, &y, &w, alpha, dir, Default::default()).unwrap();
            let mut reference = make();
            let mut trial = make();
            let peak = reference.lambda_max().unwrap();
            let path = [1., 0.8, 0.25, 0.1, 0.05, 0.01].map(|v| peak * v);
            let mut fits = vec![];
            for (i, &lambda) in path.iter().enumerate() {
                let m = trial.solve_ahead(lambda, path.get(i + 1).copied()).unwrap();
                let old = reference.solve_sparse(lambda).unwrap();
                assert_eq!(m.coefficients, old.coefficients);
                assert_eq!(m.intercept, old.intercept);
                assert_eq!(m.certificate.objective, old.certificate.objective);
                assert!(m.certificate.scans <= old.certificate.scans);
                fits.push((m.intercept, m.coefficients));
            }
            let z = x.logits_batch(&[5, 6, 7], &fits).unwrap();
            for (f, values) in fits.iter().zip(z) {
                assert_eq!(values, x.logits(&[5, 6, 7], f.0, &f.1).unwrap());
            }
        }
    }
}

fn subset_fixture() -> TempDir {
    let d = paired_fixture();
    let p = d.path();
    fs::write(
        p.join("meta.tsv"),
        META.replace("d\t1\tB\tNA", "d\t1\tB\tp")
            .replace("f\t0\tC\tNA", "f\t0\tC\tp"),
    )
    .unwrap();
    fs::write(
        p.join("og/OG3.fa"),
        ">a\nK\n>b\nL\n>c\nK\n>d\nL\n>e\nL\n>f\nK\n>g\nL",
    )
    .unwrap();
    d
}

#[test]
fn reused_inner_fits_match_independent_outer_holdouts_for_each_training_subset() {
    let d = subset_fixture();
    let p = d.path();
    let cfg = format!(
        "{BASE}{SELECT_OPT}{SELECT_GRID}  - {{name: pairs, training_subset_col: pair, regularization: elastic_net, feature_weighting: site_cross, alpha: [0.2, 0.9], lambda_scale: ratio, lambda: [0.1, 0.5]}}\n"
    );
    let file = p.join("tune.yml");
    let out = p.join("outer");
    fs::write(&file, format!("{cfg}split: {{strategy: logo}}")).unwrap();
    fit(&file, &out).unwrap();
    for (i, hold) in ["A", "B", "C"].iter().enumerate() {
        let train = ["A", "B", "C"]
            .into_iter()
            .filter(|g| g != hold)
            .collect::<Vec<_>>()
            .join(", ");
        fs::write(&file,format!("{cfg}split: {{strategy: fixed_holdout, training_group_ids: [{train}], validation_group_ids: [{hold}]}}")).unwrap();
        let single = p.join(hold);
        fit(&file, &single).unwrap();
        for name in ["inner_scores.tsv", "selection.tsv"] {
            let rows = |dir: &Path, fold: usize| {
                read_tsv(dir, name)
                    .into_iter()
                    .filter(|r| r[1].parse::<usize>().unwrap() == fold)
                    .map(|r| {
                        r.iter()
                            .enumerate()
                            .filter(|(j, _)| *j != 1)
                            .map(|(_, s)| s.to_string())
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let reference = rows(&single, 1);
            assert!(!reference.is_empty());
            assert_eq!(rows(&out, i + 1), reference);
        }
    }
}

#[test]
fn input_views_preserve_all_outer_samples_and_only_eligible_inner_pairs() {
    let d = subset_fixture();
    let p = d.path();
    let config = format!(
        "{BASE}split: {{strategy: logo}}\n{FIXED_OPT}{SELECT_GRID}  - {{name: fixed, training_subset_col: pair, regularization: ridge, lambda: 1}}\n  - {{name: pairs, training_subset_col: pair, regularization: lasso, feature_weighting: site_cross, lambda_scale: ratio, lambda: [0.1, 0.5]}}\n"
    );
    let file = p.join("tune.yml");
    let reference = p.join("ram");
    for (tag, settings) in [
        ("ram", ""),
        ("disk", "input_cache_mib: 0\n"),
        ("temporary", "cache: {enabled: false}\ninput_cache_mib: 0\n"),
        (
            "temporary_ram",
            "cache: {enabled: false}\ninput_cache_mib: 1\n",
        ),
    ] {
        let out = p.join(tag);
        fs::write(&file, format!("{config}{settings}")).unwrap();
        fit(&file, &out).unwrap();
        let scores = read_tsv(&out, "inner_scores.tsv");
        let pairs: Vec<_> = scores.iter().filter(|s| &s[0] == "pairs").collect();
        assert_eq!(pairs.len(), 12);
        assert!(pairs.iter().all(|s| &s[5] == "2"));
        let predictions = table(&out, "predictions");
        let models = table(&out, "models");
        let mut held = 0;
        for m in models.iter().filter(|m| matches!(&m[1], "fixed" | "pairs")) {
            assert_eq!(&m[6], "4");
            for pred in predictions.iter().filter(|r| r[0] == m[0] && &r[2] == "e") {
                assert_eq!(&pred[1], "validation");
                held += 1;
            }
        }
        assert_eq!(held, 2);
        if tag != "ram" {
            for name in [
                "inner_scores.tsv",
                "selection.tsv",
                "amino_acid_coefficients.tsv",
                "amino_acid_predictions.tsv",
                "residue_effects.tsv",
                "site_importance.tsv",
                "orthogroup_importance.tsv",
            ] {
                assert_eq!(read_tsv(&out, name), read_tsv(&reference, name), "{name}");
            }
        }
    }
    fs::write(&file, format!("{config}input_cache_mib: -1")).unwrap();
    assert!(fit(&file, &p.join("invalid")).is_err());
    fs::write(&file, format!("{BASE}input_cache_mib: 0")).unwrap();
    assert!(Store::open(&file).is_err());
}

#[test]
fn packed_ridge_uses_the_configured_method_and_rejects_invalid_options() {
    let dir = fixture();
    let p = dir.path();
    let file = p.join("fit.yml");
    let yaml = format!(
        "{BASE}{HOLDOUT}\nconditions:\n  - {{name: ridge, regularization: ridge, lambda: [1, 0.1]}}\n"
    );
    let mut reference = None;
    for (key, expected) in [
        ("default", "gram"),
        ("auto", "gram"),
        ("cholesky", "gram"),
        ("projected_cg", "gram_projected_cg"),
    ] {
        let extra = if key == "default" {
            String::new()
        } else {
            format!("ridge_solver: {{method: {key}}}\n")
        };
        fs::write(&file, format!("{yaml}{extra}")).unwrap();
        let out = p.join(key);
        fit(&file, &out).unwrap();
        let models = table(&out, "models");
        assert_eq!(models.len(), 2);
        assert!(models.iter().all(|r| &r[26] == expected));
        let probs: Vec<f64> = table(&out, "predictions")
            .iter()
            .map(|r| r[6].parse().unwrap())
            .collect();
        check_slice(&probs, reference.get_or_insert_with(|| probs.clone()));
    }
    fs::write(&file, format!("{yaml}ridge_solver: {{method: bad}}\n")).unwrap();
    assert!(fit(&file, &p.join("bad")).is_err());
    fs::write(&file, format!("{BASE}ridge_solver: {{method: auto}}\n")).unwrap();
    assert!(Store::open(&file).is_err());
}

#[test]
fn shared_tuning_paths_match_independent_scores_and_keep_tie_order() {
    let d = subset_fixture();
    let p = d.path();
    let file = p.join("paths.yml");
    let arms = [
        "name: a, regularization: elastic_net, alpha: [0.2, 0.9], feature_weighting: site_cross, lambda_scale: ratio, lambda: [0.1, 0.5]",
        "name: b, regularization: elastic_net, alpha: [0.9, 0.5, 0.2, 0.7], feature_weighting: site_cross, lambda_scale: ratio, lambda: [0.5, 0.1]",
        "name: c, regularization: elastic_net, alpha: 0.2, feature_weighting: site_cross, lambda: [0.1, 0.5]",
        "name: d, regularization: elastic_net, alpha: 0.2, lambda_scale: ratio, lambda: [0.1, 0.5]",
        "name: e, regularization: ridge, lambda: [0.3, 1]",
        "name: f, regularization: ridge, lambda: [1, 0.3]",
        "name: g, regularization: lasso, lambda: [100, 200]",
        "name: h, regularization: lasso, lambda: [200, 100]",
    ];
    let run = |label: &str, options: &str, conditions: &[&str]| {
        let mut yaml = format!("{BASE}{options}split: {{strategy: logo}}\nconditions:\n");
        for arm in conditions {
            yaml.push_str(&format!("  - {{{arm}}}\n"));
        }
        fs::write(&file, yaml).unwrap();
        let out = p.join(label);
        fit(&file, &out).unwrap();
        out
    };
    let all = run("all", SELECT_OPT, &arms);
    let models = table(&all, "models");
    assert_eq!(models.len(), 3 * arms.len());
    // Both initial LASSO candidates give the same intercept. Automatic
    // search reaches a better model, while a fixed grid keeps input order.
    let fixed = table(&run("fixed", FIXED_OPT, &arms[6..]), "models");
    for (id, lambda) in [("g", 100.), ("h", 200.)] {
        let tuned: Vec<_> = models.iter().filter(|r| &r[1] == id).collect();
        assert_eq!(tuned.len(), 3);
        assert!(tuned.iter().all(|r| r[4].parse::<f64>().unwrap() < 100.));
        let chosen: Vec<_> = fixed
            .iter()
            .filter(|r| &r[1] == id)
            .map(|r| r[4].parse::<f64>().unwrap())
            .collect();
        assert_eq!(chosen, [lambda; 3]);
    }
    for (i, arm) in arms.iter().enumerate() {
        let one = run(&i.to_string(), SELECT_OPT, std::slice::from_ref(arm));
        for tab in ["inner_scores.tsv", "selection.tsv"] {
            let expected = read_tsv(&one, tab);
            let actual: Vec<_> = read_tsv(&all, tab)
                .into_iter()
                .filter(|r| r[0] == expected[0][0])
                .collect();
            assert_eq!(actual, expected, "{arm} {tab}");
        }
    }
}

#[test]
fn parallel_inner_folds_keep_reused_scores_extensions_and_outer_reports_in_order() {
    let d = subset_fixture();
    let p = d.path();
    let cfg = p.join("tune.yml");
    let grid = format!(
        "{SELECT_GRID}  - {{name: paired, training_subset_col: pair, regularization: ridge, feature_weighting: none, lambda: [200, 100]}}\n"
    );
    for search in ["auto", "fixed"] {
        let mut reference = None;
        for (threads, cache) in [(1, ", cache_mib: 0"), (8, ""), (4, ", cache_mib: 1")] {
            let base = BASE.replace("threads: 2", &format!("threads: {threads}"));
            let out = p.join(format!("{search}-{threads}"));
            fs::write(&cfg, format!(
                "{base}split: {{strategy: logo}}\nmodel_selection: {{lambda_search: {search}, max_lambda_extensions: 2{cache}}}\n{grid}"
            )).unwrap();
            fit(&cfg, &out).unwrap();
            let tables: Vec<_> = [
                "selection",
                "inner_scores",
                "prediction_cv",
                "amino_acid_predictions",
                "feature_importance_cv",
                "feature_stability",
            ]
            .iter()
            .map(|name| fs::read(out.join(format!("{name}.tsv"))).unwrap())
            .collect();
            let mut selection = csv::ReaderBuilder::new()
                .delimiter(b'\t')
                .from_reader(tables[0].as_slice());
            let step = selection
                .headers()
                .unwrap()
                .iter()
                .position(|v| v == "lambda_extension")
                .unwrap();
            assert_eq!(
                selection.records().any(|r| &r.unwrap()[step] != "0"),
                search == "auto"
            );
            if let Some(expected) = &reference {
                assert_eq!(&tables, expected);
            } else {
                reference = Some(tables);
            }
        }
    }
}
#[test]
fn repeated_block_summaries_preserve_separate_and_mixed_models() {
    let d = subset_fixture();
    let p = d.path();
    // Opposing contrasts in A and B cancel. C has a different residue and
    // must not influence either the score or the means when it is held out.
    fs::write(
        p.join("og/OG4.fa"),
        ">a\nA\n>b\nT\n>c\nT\n>d\nA\n>e\nC\n>f\nC\n>g\nC",
    )
    .unwrap();
    let file = p.join("fold.yml");
    let plain = SELECT_GRID.replace("site_cross", "none");
    let mixed =
        format!("{SELECT_GRID}  - {{name: unweighted, regularization: ridge, lambda: 1}}\n");
    for (tag, grid) in [
        ("weighted", SELECT_GRID),
        ("plain", &plain),
        ("mixed", &mixed),
    ] {
        let run = |cache| {
            let out = p.join(format!("{tag}-{cache}"));
            let config = format!(
                "{BASE}split: {{strategy: logo}}\n{FIXED_OPT}{grid}input_cache_mib: {cache}\n"
            );
            fs::write(&file, config).unwrap();
            fit(&file, &out).unwrap();
            out
        };
        let direct = run(0);
        let cached = run(1);
        for name in [
            "inner_scores.tsv",
            "selection.tsv",
            "amino_acid_coefficients.tsv",
            "amino_acid_predictions.tsv",
            "residue_effects.tsv",
            "site_importance.tsv",
            "orthogroup_importance.tsv",
        ] {
            assert_eq!(
                read_tsv(&direct, name),
                read_tsv(&cached, name),
                "{tag} {name}"
            );
        }
    }
}

#[test]
fn paired_decoding_preserves_fold_specific_elastic_net_outputs() {
    let d = subset_fixture();
    let p = d.path();
    // A and B have opposing contrasts. Some sites are retained by only
    // one fold, others have zero weight or mixtures in just one projection.
    fs::write(
        p.join("og/OG4.fa"),
        ">a\nA-C\n>b\nT-C\n>c\nTKA\n>d\nALA\n>e\nCK-\n>f\nCL-\n>g\nCK-",
    )
    .unwrap();
    let file = p.join("pair.yml");
    for (weight, search, input) in [
        ("site_cross", "auto", 1),
        ("none", "fixed", 1),
        ("site_cross", "fixed", 0),
    ] {
        let run = |cache| {
            let out = p.join(format!("{weight}-{search}-{input}-{cache}"));
            let base = BASE.replace("threads: 2", "threads: 1");
            fs::write(&file, format!(
                "{base}input_cache_mib: {input}
split: {{strategy: logo}}
model_selection: {{lambda_search: {search}, max_lambda_extensions: 2, cache_mib: {cache}}}
conditions:
  - {{name: test, regularization: elastic_net, feature_weighting: {weight}, alpha: [0.2, 0.9], lambda_scale: ratio, lambda: [0.5, 0.1]}}
"
            )).unwrap();
            let result = std::process::Command::new(env!("CARGO_BIN_EXE_phenoradar"))
                .args(["run", "--execution-stage", "cv_only"])
                .arg("-c")
                .arg(&file)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "{log}");
            assert_eq!(log.contains("shared input decoding"), cache != 0, "{log}");
            out.join("cv")
        };
        let single = run(0);
        let paired = run(1);
        for name in [
            "inner_scores",
            "selection",
            "amino_acid_predictions",
            "amino_acid_coefficients",
            "residue_effects",
            "site_importance",
            "orthogroup_importance",
            "prediction_cv",
        ] {
            let path = format!("{name}.tsv");
            assert_eq!(
                fs::read(single.join(&path)).unwrap(),
                fs::read(paired.join(path)).unwrap(),
                "{weight} {search} {input} {name}"
            );
        }
    }
}
