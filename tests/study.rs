mod common;
use common::plain;
use phenoradar::{
    config::{Lambda, Strategy},
    pipeline::Inputs,
    split::{self, Counts},
};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::Path,
};
use tempfile::{TempDir, tempdir};

const STUDY: &str = include_str!("../examples/study.yml");
const FIXED: &str = include_str!("../examples/expression.yml");

fn fixture(config: &str) -> TempDir {
    let root = tempdir().unwrap();
    for p in ["metadata.tsv", "tpm.tsv"] {
        fs::copy(Path::new("examples").join(p), root.path().join(p)).unwrap();
    }
    fs::write(root.path().join("config.yml"), plain(config)).unwrap();
    root
}

fn load(dir: &TempDir) -> Inputs {
    Inputs::read(&dir.path().join("config.yml")).unwrap()
}

fn table(dir: &Path, file: &str) -> Vec<csv::StringRecord> {
    csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(dir.join(file))
        .unwrap()
        .records()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn stratified_folds_match_seeded_reference() {
    // StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    let sizes: Counts = ('A'..='H')
        .map(|c| c.to_string())
        .zip([
            [5, 1],
            [2, 4],
            [1, 2],
            [3, 5],
            [2, 2],
            [1, 5],
            [5, 2],
            [3, 3],
        ])
        .collect();
    let folds = split::grouped(sizes.clone(), Strategy::StratifiedGroupKfold, 3, 42).unwrap();
    assert_eq!(
        folds
            .iter()
            .map(|f| f.validation.join(""))
            .collect::<Vec<_>>(),
        ["ABE", "DG", "CFH"]
    );
    for strategy in [Strategy::GroupKfold, Strategy::StratifiedGroupKfold] {
        assert!(split::grouped(sizes.clone(), strategy, 9, 42).is_err());
        let mut seen = BTreeSet::new();
        for f in split::grouped(sizes.clone(), strategy, 4, 42).unwrap() {
            assert_eq!(f.training.len() + f.validation.len(), 8);
            for g in f.validation {
                assert!(!f.training.contains(&g));
                assert!(seen.insert(g));
            }
        }
        assert_eq!(seen.len(), 8);
    }
}

#[test]
fn shared_study_has_nested_prefixes_and_replays_exactly() {
    let dir = fixture(STUDY);
    let mut inputs = load(&dir);
    assert_eq!(inputs.folds.len(), 18);
    assert_eq!(inputs.folds[0].training, ["B"]);
    assert_eq!(inputs.folds[6].training, ["C"]);
    for pair in inputs.folds.as_chunks::<2>().0 {
        assert_eq!(pair[0].validation, pair[1].validation);
        assert!(pair[1].training.contains(&pair[0].training[0]));
        assert!(!pair[1].training.contains(&pair[1].validation[0]));
    }
    let out = dir.path().join("study");
    inputs.run(&out).unwrap();
    let f = table(&out, "fits.tsv");
    assert_eq!(f.len(), 54);
    assert_eq!(f.iter().filter(|r| &r[5] == "0.01").count(), 27);
    let selections = table(&out, "selection.tsv");
    assert_eq!(
        selections
            .iter()
            .filter(|r| &r[3] == "insufficient_groups")
            .count(),
        9
    );
    assert_eq!(selections.iter().filter(|r| &r[9] == "true").count(), 18);
    let scores = table(&out, "inner_scores.tsv");
    assert_eq!(scores.len(), 54);
    let mut jobs = BTreeSet::new();
    for row in &scores {
        jobs.insert((&row[0], &row[3]));
        assert_ne!(&row[4], &row[5]);
        if &row[0] == "Pair one" {
            assert_eq!(&row[6], "2");
        }
    }
    assert_eq!(jobs.len(), 9);
    let predictions = table(&out, "prediction_cv.tsv");
    assert_eq!(predictions.len(), 180);
    for p in predictions.as_chunks::<60>().0 {
        for (a, b) in p.iter().zip(&predictions) {
            assert_eq!((&a[1], &a[2], &a[3]), (&b[1], &b[2], &b[3]));
        }
    }
    assert_eq!(table(&out, "study_summary.tsv").len(), 12);
    assert_eq!(table(&out, "pairwise_comparisons.tsv").len(), 18);
    inputs.config.threads = 1;
    let other = dir.path().join("serial");
    inputs.run(&other).unwrap();
    for f in fs::read_dir(&out).unwrap() {
        let f = f.unwrap();
        if f.file_name() != "timing.tsv" {
            assert_eq!(
                fs::read(f.path()).unwrap(),
                fs::read(other.join(f.file_name())).unwrap()
            );
        }
    }
    let cfg = STUDY
        .replace(
            "strategy: logo\n\n# Remove",
            "strategy: plan\n  path: study/plan.tsv\n\n# Remove",
        )
        .replace("training_group_counts: [1, 2]", "training_group_counts: []")
        .replace("repeats: 3", "repeats: 1");
    fs::write(dir.path().join("config.yml"), plain(&cfg)).unwrap();
    let replay = dir.path().join("replay");
    load(&dir).run(&replay).unwrap();
    for file in [
        "fits.tsv",
        "selection.tsv",
        "inner_scores.tsv",
        "prediction_cv.tsv",
    ] {
        assert_eq!(table(&out, file), table(&replay, file));
    }
}

#[test]
fn outer_label_and_expression_do_not_affect_inner_selection() {
    let grid = FIXED.replace("lambda: 0.01", "lambda: [0.001, 0.01, 0.1]");
    let dir = fixture(&grid);
    let first = dir.path().join("first");
    load(&dir).run(&first).unwrap();
    let meta = dir.path().join("metadata.tsv");
    let tpm = dir.path().join("tpm.tsv");
    fs::write(
        &meta,
        fs::read_to_string(&meta).unwrap().replace("c0\t0", "c0\t1"),
    )
    .unwrap();
    fs::write(
        &tpm,
        fs::read_to_string(&tpm)
            .unwrap()
            .replace("c0\tup\t0", "c0\tup\t10000"),
    )
    .unwrap();
    let second = dir.path().join("second");
    load(&dir).run(&second).unwrap();
    assert_ne!(
        table(&first, "prediction_cv.tsv"),
        table(&second, "prediction_cv.tsv")
    );
    for file in ["selection.tsv", "inner_scores.tsv", "fits.tsv"] {
        assert_eq!(table(&first, file), table(&second, file));
    }
    load(&dir).tune(&dir.path().join("tune")).unwrap();
    let tune = dir.path().join("tune");
    assert!(!tune.join("prediction_cv.tsv").exists());
    assert_eq!(
        table(&first, "selection.tsv"),
        table(&tune, "selection.tsv")
    );
    assert!(
        table(&tune, "inner_scores.tsv")
            .iter()
            .all(|r| !r[4].contains('C') && !r[5].contains('C'))
    );
}

#[test]
fn shared_pool_respects_each_grid_and_matches_independent_runs() {
    let cfg = FIXED
        .replace("    training_subset_col: pair\n", "")
        .replace("    training_subset_col: representative\n", "")
        .replace(
            "name: Pair all\n    lambda: 0.01",
            "name: Pair all\n    lambda: [0.001, 0.01]",
        )
        .replace(
            "name: Pair one\n    lambda: 0.01",
            "name: Pair one\n    lambda: [0.1, 0.01]",
        );
    let dir = fixture(&cfg);
    let combined = dir.path().join("combined");
    load(&dir).run(&combined).unwrap();
    assert_eq!(
        table(&combined, "timing.tsv")
            .iter()
            .filter(|r| &r[2] == "solve")
            .count(),
        1
    );
    for i in 0..3 {
        let mut inputs = load(&dir);
        let arm = inputs.config.conditions.remove(i);
        let name = arm.name.clone();
        inputs.config.conditions = vec![arm];
        let single = dir.path().join(&name);
        inputs.run(&single).unwrap();
        for f in [
            "prediction_cv.tsv",
            "selection.tsv",
            "inner_scores.tsv",
            "fits.tsv",
        ] {
            let expected = table(&combined, f)
                .into_iter()
                .filter(|r| r[0] == name)
                .collect::<Vec<_>>();
            assert_eq!(table(&single, f), expected);
        }
    }
}

#[test]
fn inner_log_loss_matches_independent_holdouts() {
    let dir = fixture(&FIXED.replace("lambda: 0.01", "lambda: [0.01, 0.1]"));
    let out = dir.path().join("grid");
    load(&dir).run(&out).unwrap();
    let rows = table(&out, "inner_scores.tsv");
    for (a, b) in [("A", "B"), ("B", "A")] {
        let mut x = load(&dir);
        x.config.conditions.truncate(1);
        x.folds[0].training = vec![a.into()];
        x.folds[0].validation = vec![b.into()];
        x.config.conditions[0].lambda = Lambda::Fixed(0.01);
        let ref_out = dir.path().join(a);
        x.run(&ref_out).unwrap();
        let cv = table(&ref_out, "metrics_cv.tsv");
        let row = rows
            .iter()
            .find(|r| &r[0] == "Block all" && &r[4] == a && &r[7] == "0.01")
            .unwrap();
        assert_eq!(&row[5], b);
        // The tuning path starts at 0.1. Its second point and the fixed
        // fit start from different iterates and share a stationarity tolerance.
        let warm = row[9].parse::<f64>().unwrap();
        let independent = cv[0][3].parse::<f64>().unwrap();
        assert!(
            (warm - independent).abs() < 1e-10,
            "{warm} vs {independent}"
        );
        x.config.conditions[0].lambda = Lambda::Fixed(0.1);
        let first_out = dir.path().join(format!("first-{a}"));
        x.run(&first_out).unwrap();
        let first = rows
            .iter()
            .find(|r| &r[0] == "Block all" && &r[4] == a && &r[7] == "0.1")
            .unwrap();
        assert_eq!(&first[9], &table(&first_out, "metrics_cv.tsv")[0][3]);
    }
}

#[test]
fn paired_differences_use_equal_fold_weight() {
    let dir = fixture(STUDY);
    let out = dir.path().join("out");
    load(&dir).run(&out).unwrap();
    let mut means = HashMap::<String, f64>::new();
    for r in table(&out, "metrics_cv.tsv") {
        if r[1].starts_with("1-1-") {
            *means.entry(r[0].to_owned()).or_default() += r[3].parse::<f64>().unwrap() / 3.;
        }
    }
    for r in table(&out, "pairwise_comparisons.tsv") {
        if &r[2] == "1" && &r[3] == "1" {
            assert!((r[4].parse::<f64>().unwrap() - (means[&r[0]] - means[&r[1]])).abs() < 1e-14);
        }
    }
}

#[test]
fn invalid_study_never_silently_changes_design() {
    for (from, to) in [
        ("[1, 2]", "[1, 1]"),
        ("[1, 2]", "[1, 3]"),
        ("repeats: 3", "repeats: 0"),
        ("0.001, 0.01", "0.01, 0.01"),
        ("0.001, 0.01", "0.001, 0.0"),
        (
            "insufficient_groups_lambda: 0.01",
            "insufficient_groups_lambda: -1",
        ),
        ("selection_rule: best", "selection_rule: random"),
    ] {
        let dir = fixture(&STUDY.replace(from, to));
        assert!(
            Inputs::read(&dir.path().join("config.yml")).is_err(),
            "{to}"
        );
    }
    let dir = fixture(&STUDY.replace("insufficient_groups_lambda: 0.01", ""));
    let inputs = load(&dir);
    assert!(inputs.tune(&dir.path().join("tune")).is_err());
    let err = inputs.run(&dir.path().join("run")).unwrap_err();
    assert!(format!("{err:#}").contains("insufficient_groups_lambda"));
}

#[test]
fn grouped_cli_options_and_one_se_choose_stronger_penalty_on_ties() {
    for split in [
        "group_kfold\n  n_splits: 3",
        "stratified_group_kfold\n  n_splits: 3\n  seed: 42",
    ] {
        for metric in ["mcc", "balanced_accuracy"] {
            let config = STUDY
                .replacen("strategy: logo", &format!("strategy: {split}"), 1)
                .replace(
                    "selection_metric: log_loss",
                    &format!("selection_metric: {metric}"),
                )
                .replace("selection_rule: best", "selection_rule: one_se")
                .replace("inner_cv_strategy: logo", "inner_cv_strategy: group_kfold")
                .replace(
                    "training_group_counts: [1, 2]",
                    "training_group_counts: [2]",
                )
                .replace("repeats: 3", "repeats: 1");
            let root = fixture(&config);
            let out = root.path().join("out");
            let inputs = load(&root);
            assert_eq!(inputs.folds.len(), 3);
            inputs.run(&out).unwrap();
            assert!(table(&out, "fits.tsv").iter().all(|r| &r[5] == "0.1"));
        }
    }
}

#[test]
fn compressed_study_preserves_each_report() {
    let dir = fixture(STUDY);
    let mut inputs = load(&dir);
    let plain = dir.path().join("plain");
    inputs.run(&plain).unwrap();
    inputs.config.output_compression = phenoradar::config::OutputCompression::Zstd;
    let compressed = dir.path().join("compressed");
    inputs.run(&compressed).unwrap();
    for entry in fs::read_dir(&plain).unwrap() {
        let path = entry.unwrap().path();
        let file = compressed
            .join(path.file_name().unwrap())
            .with_extension("tsv.zst");
        let bytes = zstd::stream::decode_all(fs::File::open(&file).unwrap()).unwrap();
        if path.file_name().unwrap() != "timing.tsv" {
            assert_eq!(bytes, fs::read(path).unwrap(), "{}", file.display());
        }
    }
}

#[test]
fn sharing_logs_preserves_fold_results_and_order() {
    for fixed in [false, true] {
        let dir = fixture(STUDY);
        let mut inputs = load(&dir);
        inputs.config.threads = 3;
        inputs.config.preprocess.clip_to_training_range = true;
        if fixed {
            inputs.config.preprocess.pseudocount = phenoradar::config::Pseudocount::Fixed(0.5);
        }
        let a = dir.path().join("direct");
        let b = dir.path().join("shared");
        inputs.config.log_cache_mib = 0;
        inputs.run(&a).unwrap();
        inputs.config.log_cache_mib = 1;
        inputs.run(&b).unwrap();
        for f in fs::read_dir(&a).unwrap() {
            let name = f.unwrap().file_name();
            if name != "timing.tsv" {
                assert_eq!(
                    fs::read(a.join(&name)).unwrap(),
                    fs::read(b.join(&name)).unwrap(),
                    "{name:?}"
                );
            }
        }
    }
}
