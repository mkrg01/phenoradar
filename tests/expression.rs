mod common;
use common::plain;
use phenoradar::{features, pipeline::Inputs, split};
use std::{fs, io::Write, path::Path};
use tempfile::{TempDir, tempdir};

fn fixture() -> TempDir {
    let root = tempdir().unwrap();
    for p in ["metadata.tsv", "tpm.tsv", "plan.tsv"] {
        fs::copy(Path::new("examples").join(p), root.path().join(p)).unwrap();
    }
    fs::write(
        root.path().join("expression.yml"),
        plain(include_str!("../examples/expression.yml")),
    )
    .unwrap();
    root
}
fn table(dir: &Path, name: &str) -> Vec<csv::StringRecord> {
    csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(dir.join(name))
        .unwrap()
        .records()
        .map(Result::unwrap)
        .collect()
}
fn load(dir: &TempDir) -> Inputs {
    Inputs::read(&dir.path().join("expression.yml")).unwrap()
}

#[test]
fn gzip_duplicates_explicit_zeros_and_missing_rows() {
    use flate2::{Compression, write::GzEncoder};
    let root = fixture();
    let config = root.path().join("expression.yml");
    let file = root.path().join("tpm.tsv");
    let mut zip = GzEncoder::new(
        fs::File::create(file.with_extension("tsv.gz")).unwrap(),
        Compression::default(),
    );
    zip.write_all(&fs::read(file).unwrap()).unwrap();
    zip.finish().unwrap();
    fs::write(
        &config,
        fs::read_to_string(&config)
            .unwrap()
            .replace("tpm.tsv", "tpm.tsv.gz"),
    )
    .unwrap();
    let inputs = load(&root);
    assert_eq!(inputs.data.recorded, [3, 3, 3, 3, 3, 3, 3, 2, 2, 2]);
    assert_eq!(inputs.data.columns[0][1], 9.);
    assert_eq!(inputs.data.columns[0][2], 0.);
    assert_eq!(inputs.data.columns[2][9], 0.);
}
#[test]
fn preprocessing_and_one_block_cross() {
    let root = fixture();
    let mut inputs = load(&root);
    let rows = split::group_rows(&inputs.samples, &inputs.folds).unwrap();
    let stats =
        features::summarize(&inputs.data, &inputs.samples, &rows, &inputs.folds, 2).unwrap();
    let tr = features::fit(
        &inputs.data,
        &stats,
        &["A".to_string()],
        &inputs.config.preprocess,
    )
    .unwrap();
    assert_eq!(tr.weights, [1., 1.]);
    assert_eq!(tr.transform.filtered, 3);
    assert_eq!(tr.transform.features.len(), 2);
    let q = 1e6 / 3.0_f64;
    assert_eq!(tr.transform.q, q);
    let d = (9. / q).ln_1p() - (2. / q).ln_1p();
    assert!((tr.transform.features[0].scale - d).abs() < 1e-14);
    assert!(!inputs.config.preprocess.clip_to_training_range);
    assert_eq!(tr.transform.apply(&inputs.data, &[7, 8])[(0, 0)], 0.);
    inputs.config.preprocess.clip_to_training_range = true;
    let clipped = features::fit(
        &inputs.data,
        &stats,
        &["A".to_string()],
        &inputs.config.preprocess,
    )
    .unwrap();
    assert_eq!(clipped.x, tr.x);
    assert_eq!(clipped.transform.apply(&inputs.data, &[7, 8]), tr.x);
}

#[test]
fn same_validation_species_and_no_label_leakage() {
    let root = fixture();
    let mut inputs = load(&root);
    let a = root.path().join("first");
    let b = root.path().join("second");
    inputs.run(&a).unwrap();
    assert!(inputs.run(&a).is_err());
    inputs.config.threads = 1;
    for s in &mut inputs.samples {
        if s.group == "C" {
            s.positive = !s.positive;
        }
    }
    inputs.run(&b).unwrap();
    let fit = table(&a, "fits.tsv");
    assert_eq!(fit, table(&b, "fits.tsv"));
    assert_eq!(
        fit.iter().map(|row| &row[3]).collect::<Vec<_>>(),
        ["7", "6", "4"]
    );
    let p = table(&a, "prediction_cv.tsv");
    assert_eq!(p.len(), 9);
    for (row, other) in p.iter().zip(table(&b, "prediction_cv.tsv")) {
        assert_eq!(&row[2], "C");
        assert_eq!(&row[3], &other[3]);
        assert_ne!(&row[4], &other[4]);
        assert_eq!(&row[5], &other[5]);
    }
}
#[test]
fn shared_training_keeps_validation_folds_separate() {
    let root = fixture();
    let config = root.path().join("expression.yml");
    let src = fs::read_to_string(&config).unwrap().replace(
        "strategy: fixed_holdout\n  training_group_ids: [A, B]\n  validation_group_ids: [C]",
        "strategy: plan\n  path: plan.tsv",
    );
    fs::write(config, src).unwrap();
    fs::write(
        root.path().join("plan.tsv"),
        "fold_id\ttraining_group_ids\tvalidation_group_ids\nx\tA\tB\ny\tA\tC\nz\tA\tB C\n",
    )
    .unwrap();
    let inputs = load(&root);
    let out = root.path().join("result");
    inputs.run(&out).unwrap();
    assert_eq!(table(&out, "fits.tsv").len(), 9);
    assert_eq!(
        table(&out, "timing.tsv")
            .iter()
            .filter(|r| &r[2] == "solve")
            .count(),
        3
    );
    assert_eq!(table(&out, "prediction_cv.tsv").len(), 42);
}
#[test]
fn invalid_input_does_not_silently_change_training() {
    let root = fixture();
    let cfg = root.path().join("expression.yml");
    let original = fs::read_to_string(&cfg).unwrap();
    for (before, after) in [
        ("[A, B]", "[A, C]"),
        ("[A, B]", "[A, A]"),
        ("[C]", "[D]"),
        ("lambda: 0.01", "lambda: -1"),
        ("threads: 2", "ignored: true"),
    ] {
        fs::write(&cfg, original.replace(before, after)).unwrap();
        assert!(Inputs::read(&cfg).is_err());
    }
    fs::write(&cfg, original).unwrap();
    let path = root.path().join("tpm.tsv");
    let original = fs::read_to_string(&path).unwrap();
    for value in ["-1", "NaN", "inf"] {
        fs::write(
            &path,
            original.replace("a0\tup\t2", &format!("a0\tup\t{value}")),
        )
        .unwrap();
        assert!(Inputs::read(&cfg).is_err());
    }
}

#[test]
fn cli_matches_python_reference_in_all_three_conditions() {
    // research/phylogenetic-contrast 4a58ae1, ContrastScaler + ContrastRidge.
    let expected = [
        0.009563972022641146,
        0.9838678419881125,
        0.856729641155248,
        0.017883184447529784,
        0.9853176117691086,
        0.8226935387996371,
        0.019861920933816574,
        0.9801380790661833,
        0.7073701461278635,
    ];
    let root = fixture();
    // The Python reference was fitted with training-range clipping enabled.
    let file = root.path().join("expression.yml");
    let yaml = fs::read_to_string(&file).unwrap().replace(
        "clip_to_training_range: false",
        "clip_to_training_range: true",
    );
    fs::write(&file, yaml).unwrap();
    assert!(load(&root).config.preprocess.clip_to_training_range);
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_phenoradar"))
        .current_dir(root.path())
        .args(["run", "-c", "expression.yml", "--out", "example"])
        .status()
        .unwrap();
    assert!(status.success());
    let rows = table(&root.path().join("example/cv"), "prediction_cv.tsv");
    assert_eq!(rows.len(), expected.len());
    for (r, prob) in rows.iter().zip(expected) {
        assert!((r[5].parse::<f64>().unwrap() - prob).abs() < 1e-10);
    }
}

#[test]
fn single_state_groups_contribute_to_loss_but_not_cross_weight() {
    let root = fixture();
    let mut inputs = load(&root);
    for sample in &mut inputs.samples {
        if sample.group == "B" {
            sample.positive = false;
        }
    }
    let rows = split::group_rows(&inputs.samples, &inputs.folds).unwrap();
    let stats =
        features::summarize(&inputs.data, &inputs.samples, &rows, &inputs.folds, 0).unwrap();
    let a = features::fit(
        &inputs.data,
        &stats,
        &["A".into()],
        &inputs.config.preprocess,
    )
    .unwrap();
    let ab = features::fit(
        &inputs.data,
        &stats,
        &["A".into(), "B".into()],
        &inputs.config.preprocess,
    )
    .unwrap();
    assert_eq!(ab.rows.len(), 7);
    assert_eq!(ab.weights.iter().sum::<f64>(), 3.);
    assert_eq!(
        a.transform.features[0].scale,
        ab.transform.features[0].scale
    );
    assert!(
        features::fit(
            &inputs.data,
            &stats,
            &["B".into()],
            &inputs.config.preprocess
        )
        .is_err()
    );
}

#[test]
fn two_group_cross_uses_the_product_of_contrasts() {
    let root = fixture();
    let mut inputs = load(&root);
    let rows = split::group_rows(&inputs.samples, &inputs.folds).unwrap();
    let stats =
        features::summarize(&inputs.data, &inputs.samples, &rows, &inputs.folds, 2).unwrap();
    inputs.config.preprocess.pseudocount = phenoradar::config::Pseudocount::Fixed(2.);
    let fit = features::fit(
        &inputs.data,
        &stats,
        &["A".into(), "B".into()],
        &inputs.config.preprocess,
    )
    .unwrap();
    let expected = ((11.0_f64 / 4.).ln() * (10.0_f64 / 3.).ln()).sqrt();
    assert!((fit.transform.features[0].scale - expected).abs() < 1e-14);
    assert_eq!(fit.transform.features.len(), 2);
    // Flipping one group's labels makes both products negative.
    for s in &mut inputs.samples {
        if s.group == "B" {
            s.positive = !s.positive;
        }
    }
    let stats =
        features::summarize(&inputs.data, &inputs.samples, &rows, &inputs.folds, 2).unwrap();
    let fit = features::fit(
        &inputs.data,
        &stats,
        &["A".into(), "B".into()],
        &inputs.config.preprocess,
    )
    .unwrap();
    assert_eq!(fit.x.ncols(), 0);
}

#[test]
fn expression_solver_config_controls_outer_and_final_fits() {
    use phenoradar::config::RidgeMethod;
    let root = fixture();
    let file = root.path().join("expression.yml");
    let original = fs::read_to_string(&file).unwrap();
    let explicit = original.replace("method: auto", "method: projected_cg");
    fs::write(&file, &explicit).unwrap();
    let inputs = load(&root);
    assert_eq!(inputs.config.ridge_solver.method, RidgeMethod::ProjectedCg);
    let out = root.path().join("cv");
    inputs.run(&out).unwrap();
    let final_out = root.path().join("final");
    Inputs::fit(&file, &final_out).unwrap();
    for (dir, report, col) in [(&out, "fits.tsv", 9), (&final_out, "fits_final.tsv", 10)] {
        let rows = table(dir, report);
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|r| &r[col] == "gram_projected_cg"));
    }
    for setting in ["method: unknown", "method: cg", "other: auto"] {
        fs::write(&file, original.replace("method: auto", setting)).unwrap();
        assert!(Inputs::read(&file).is_err());
    }
}

#[test]
fn weighting_changes_share_only_equal_sample_subsets() {
    let root = fixture();
    let config = root.path().join("expression.yml");
    let text = fs::read_to_string(&config).unwrap();
    let prefix = text.split_once("conditions:").unwrap().0;
    let arms = [
        "  - {name: Block, lambda: 0.1, feature_weighting: none}",
        "  - {name: Weighted, lambda: 0.1, feature_weighting: cross}",
        "  - {name: Representative, lambda: 0.1, training_subset_col: representative, feature_weighting: cross}",
        "  - {name: Pair, lambda: 0.1, training_subset_col: pair, feature_weighting: none}",
    ];
    let run = |list: &[&str], name: &str| {
        fs::write(
            &config,
            format!("{prefix}conditions:\n{}\n", list.join("\n")),
        )
        .unwrap();
        let dir = root.path().join(name);
        load(&root).run(&dir).unwrap();
        dir
    };
    let combined = run(&arms, "combined");
    for (i, arm) in arms.iter().enumerate() {
        let single = run(&[*arm], &format!("single{i}"));
        for f in ["fits.tsv", "prediction_cv.tsv"] {
            let expected = table(&single, f);
            let observed: Vec<_> = table(&combined, f)
                .into_iter()
                .filter(|r| r[0] == expected[0][0])
                .collect();
            assert_eq!(observed, expected);
        }
    }
}
