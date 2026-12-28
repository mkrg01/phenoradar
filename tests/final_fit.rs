mod common;
use common::plain;
use phenoradar::{final_fit, pipeline::Inputs};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::{TempDir, tempdir};

const EXAMPLE: &str = include_str!("../examples/expression.yml");
const PREDICT: &str = include_str!("../examples/predict.yml");

struct Fixture(TempDir);
impl Fixture {
    fn new() -> Self {
        let f = Self(tempdir().unwrap());
        for name in ["metadata.tsv", "tpm.tsv", "new_tpm.tsv"] {
            fs::copy(Path::new("examples").join(name), f.path(name)).unwrap();
        }
        f.write("expression.yml", &plain(EXAMPLE));
        f.write("predict.yml", &plain(PREDICT));
        f
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }
    fn fit(&self, name: &str) -> PathBuf {
        let out = self.path(name);
        Inputs::fit(&self.path("expression.yml"), &out).unwrap();
        out
    }
    fn predict(&self, model: &Path, name: &str) -> anyhow::Result<()> {
        final_fit::predict(&self.path("predict.yml"), model, &self.path(name))
    }
    fn write(&self, file: &str, text: &str) {
        fs::write(self.path(file), text).unwrap();
    }
    fn replace(&self, file: &str, old: &str, new: &str) {
        let text = fs::read_to_string(self.path(file)).unwrap();
        assert!(text.contains(old));
        self.write(file, &text.replace(old, new));
    }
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

#[test]
fn compressed_reports_preserve_saved_model_and_predictions() {
    let f = Fixture::new();
    let plain = f.fit("plain");
    f.predict(&plain.join("model.prm"), "pred").unwrap();
    for cfg in ["expression.yml", "predict.yml"] {
        f.replace(cfg, "output_compression: none\n", "");
    }
    let compressed = f.fit("compressed");
    assert_eq!(
        fs::read(plain.join("model.prm")).unwrap(),
        fs::read(compressed.join("model.prm")).unwrap()
    );
    f.predict(&compressed.join("model.prm"), "pred-zstd")
        .unwrap();
    for (a, b) in [("plain", "compressed"), ("pred", "pred-zstd")] {
        for entry in fs::read_dir(f.path(a)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().unwrap() == "tsv" && path.file_name().unwrap() != "timing.tsv" {
                let file = f
                    .path(b)
                    .join(path.file_name().unwrap())
                    .with_extension("tsv.zst");
                assert_eq!(
                    zstd::stream::decode_all(fs::File::open(file).unwrap()).unwrap(),
                    fs::read(path).unwrap()
                );
            }
        }
    }
}

#[test]
fn final_model_uses_training_groups_and_reproduces_fixed_cv() {
    let f = Fixture::new();
    f.replace(
        "expression.yml",
        "lambda: 0.01",
        "lambda: [0.001, 0.01, 0.1]",
    );
    let input = Inputs::read(&f.path("expression.yml")).unwrap();
    let cv = f.path("cv");
    input.run(&cv).unwrap();
    let fit = f.fit("fit");
    for file in ["selection.tsv", "inner_scores.tsv"] {
        assert_eq!(table(&cv, file), table(&fit, file));
    }
    let predictions = table(&fit, "prediction.tsv");
    assert_eq!(predictions.len(), 12);
    for row in table(&cv, "prediction_cv.tsv") {
        let p = predictions
            .iter()
            .find(|r| r[0] == row[0] && r[1] == row[3])
            .unwrap();
        assert_eq!(p[2], row[5]);
    }
    for row in table(&fit, "training_samples.tsv") {
        assert!(matches!(&row[2], "A" | "B"));
    }
    let metrics = table(&fit, "metrics_final.tsv");
    assert_eq!(metrics.len(), 6);
    assert_eq!(
        metrics
            .iter()
            .filter(|r| &r[1] == "holdout" && &r[2] == "3")
            .count(),
        3
    );
    // Changing held-out labels and TPMs must not change selection or learned transforms.
    f.replace("metadata.tsv", "c0\t0", "c0\t1");
    f.replace("tpm.tsv", "c0\tup\t0", "c0\tup\t100000");
    f.replace(
        "tpm.tsv",
        "unlabeled\tup\t7",
        "unlabeled\tup\t0\nunlabeled\tnew_og\t123",
    );
    let altered = f.fit("changed");
    for file in [
        "model.prm",
        "fits_final.tsv",
        "selection.tsv",
        "feature_importance.tsv",
    ] {
        assert_eq!(
            fs::read(fit.join(file)).unwrap(),
            fs::read(altered.join(file)).unwrap()
        );
    }
    assert_ne!(predictions, table(&altered, "prediction.tsv"));
}

#[test]
fn omitted_clipping_keeps_out_of_range_values() {
    let f = Fixture::new();
    let off = f.fit("off");
    let omitted = plain(EXAMPLE)
        .lines()
        .filter(|line| !line.trim_start().starts_with("clip_to_training_range:"))
        .collect::<Vec<_>>()
        .join("\n");
    f.write("expression.yml", &omitted);
    let default = f.fit("default");
    assert!(
        table(&default, "fits_final.tsv")
            .iter()
            .all(|r| &r[6] == "false")
    );
    for file in ["model.prm", "prediction.tsv"] {
        assert_eq!(
            fs::read(default.join(file)).unwrap(),
            fs::read(off.join(file)).unwrap()
        );
    }
    f.write(
        "expression.yml",
        &plain(EXAMPLE).replace(
            "clip_to_training_range: false",
            "clip_to_training_range: true",
        ),
    );
    let on = f.fit("on");
    assert!(table(&on, "fits_final.tsv").iter().all(|r| &r[6] == "true"));
    assert_ne!(
        table(&on, "prediction.tsv"),
        table(&default, "prediction.tsv")
    );
}

#[test]
fn cli_reloads_without_training_files_and_maps_by_name() {
    let f = Fixture::new();
    for clip in ["true", "false"] {
        let cfg = plain(EXAMPLE)
            .replace(
                "clip_to_training_range: false",
                &format!("clip_to_training_range: {clip}"),
            )
            .replace("pseudocount: auto", "pseudocount: 0.5");
        f.write("expression.yml", &cfg);
        let cli = || {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_phenoradar"));
            cmd.current_dir(f.0.path());
            cmd
        };
        assert!(
            cli()
                .args(["fit", "-c", "expression.yml", "--out", clip])
                .status()
                .unwrap()
                .success()
        );
        let out = f.path(clip);
        let portable = tempdir().unwrap();
        fs::copy(
            out.join("model/model.prm"),
            portable.path().join("model.prm"),
        )
        .unwrap();
        fs::copy(f.path("predict.yml"), portable.path().join("predict.yml")).unwrap();
        fs::write(portable.path().join("new_tpm.tsv"),
            "species\torthogroup\ttpm\nc2\tdown\t3\nc0\tdown\t23\nc1\tdown\t0\nunlabeled\tup\t3\nc0\tup\t0\nc2\tup\t4\nunlabeled\tother\t20\nc1\tup\t23\nunlabeled\tdown\t2\nunlabeled\tup\t4\n").unwrap();
        assert!(
            cli()
                .current_dir(portable.path())
                .args([
                    "predict",
                    "--model",
                    "model.prm",
                    "-c",
                    "predict.yml",
                    "--out",
                    "reloaded"
                ])
                .status()
                .unwrap()
                .success()
        );
        let mut first = table(&out.join("prediction"), "prediction.tsv");
        let mut second = table(
            &portable.path().join("reloaded/prediction"),
            "prediction.tsv",
        );
        for rows in [&mut first, &mut second] {
            rows.sort_by(|a, b| a.as_slice().cmp(b.as_slice()));
        }
        assert_eq!(first, second);
    }
}

#[test]
fn weighted_importance_matches_hand_calculation_and_ranks_zero_weight_last() {
    let f = Fixture::new();
    let fit = f.fit("fit");
    let rows = table(&fit, "feature_importance.tsv");
    assert_eq!(rows.len(), 9);
    for block in rows.as_chunks::<3>().0 {
        let val = |i: usize, j: usize| block[i][j].parse::<f64>().unwrap();
        assert_eq!(&block[2][2], "flat");
        assert_eq!(val(2, 5), 0.);
        assert_eq!(val(2, 7), 0.);
        let mass = |i| val(i, 3).abs() * val(i, 4);
        let total = mass(0) + mass(1);
        assert!((val(0, 5) - mass(0) / total).abs() < 1e-14);
        assert!((val(2, 6) - 1.).abs() < 1e-14);
        assert!(val(0, 5) >= val(1, 5));
    }
    // Block all. Each group-state cell contributes unit total weight.
    let q = 1e6 / 3.;
    let log = |x: f64| (x / q).ln_1p();
    let up = (log(9.) - 0.5 * log(2.)) * (0.5 * (log(8.) + log(6.)) - log(1.));
    let down =
        (log(2.) - 0.5 * (log(9.) + log(7.))) * (0.5 * (log(1.) + log(3.) - log(8.) - log(4.)));
    let train = [
        (2., 9., 0.5),
        (9., 2., 1.),
        (0., 7., 0.5),
        (1., 8., 0.5),
        (8., 1., 0.5),
        (1., 4., 0.5),
        (6., 3., 0.5),
    ];
    let values = train.map(|(u, d, w)| {
        let a = up.sqrt() * log(u);
        let b = down.sqrt() * log(d);
        (a / a.hypot(b), w)
    });
    let mean = values.iter().map(|(a, w)| a * w).sum::<f64>() / 4.;
    let sd = (values
        .iter()
        .map(|(a, w)| (a - mean).powi(2) * w)
        .sum::<f64>()
        / 4.)
        .sqrt();
    let row = rows
        .iter()
        .find(|r| &r[0] == "Block all" && &r[2] == "up")
        .unwrap();
    assert!((row[4].parse::<f64>().unwrap() - sd).abs() < 1e-12);
}

#[test]
fn unknown_labels_ungrouped_test_and_automatic_training_are_separate() {
    let f = Fixture::new();
    f.replace(
        "expression.yml",
        "strategy: fixed_holdout\n  training_group_ids: [A, B]\n  validation_group_ids: [C]",
        "strategy: logo",
    );
    f.replace("metadata.tsv", "a2\t0\tA", "a2\t0\tNA");
    let out = f.fit("fit");
    let targets = table(&out, "targets.tsv");
    assert_eq!(targets.len(), 2);
    assert_eq!(
        targets[0].iter().collect::<Vec<_>>(),
        ["a2", "external_test", "0"]
    );
    assert_eq!(
        targets[1].iter().collect::<Vec<_>>(),
        ["unlabeled", "discovery_inference", ""]
    );
    let fits = table(&out, "fits_final.tsv");
    assert_eq!(
        fits.iter().map(|r| &r[2]).collect::<Vec<_>>(),
        ["9", "8", "6"]
    );
    assert!(fits.iter().all(|r| &r[3] == "3"));
    assert_eq!(table(&out, "prediction.tsv").len(), 6);
    let metrics = table(&out, "metrics_final.tsv");
    assert!(
        metrics
            .iter()
            .filter(|r| &r[1] == "external_test")
            .all(|r| &r[2] == "1" && r[8].is_empty())
    );
}

#[test]
fn independent_prediction_handles_sparse_and_reordered_samples() {
    let f = Fixture::new();
    let out = f.fit("fit");
    let model = out.join("model.prm");
    f.write("ids.tsv", "id\nu\nv\n");
    f.write(
        "predict.yml",
        &format!(
            "{}\nmetadata:\n  path: ids.tsv\n  sample_id_col: id\n",
            plain(PREDICT)
        ),
    );
    f.write(
        "new_tpm.tsv",
        "species\torthogroup\ttpm\nx\tdown\t100\nv\tup\t1\nu\tup\t5\n",
    );
    f.write(
        "predict.yml",
        &format!(
            "{}\ncontribution_top_k: 20\n",
            fs::read_to_string(f.path("predict.yml")).unwrap()
        ),
    );
    f.predict(&model, "sparse").unwrap();
    f.write(
        "new_tpm.tsv",
        "species\torthogroup\ttpm\nv\tup\t1\nu\tup\t5\nv\tdown\t0\nu\tdown\t0\n",
    );
    f.predict(&model, "dense").unwrap();
    let sparse = table(&f.path("sparse"), "prediction.tsv");
    let dense = table(&f.path("dense"), "prediction.tsv");
    assert_eq!(sparse.len(), 6);
    assert_eq!(&sparse[0][1], "u");
    for (a, b) in sparse.iter().zip(&dense) {
        assert_eq!((&a[1], &a[2], &a[4]), (&b[1], &b[2], &b[4]));
        assert_eq!((&a[5], &b[5]), ("1", "2"));
    }
    let omitted = table(&f.path("sparse"), "prediction_reference_og.tsv");
    let zero = table(&f.path("dense"), "prediction_reference_og.tsv");
    assert!(!omitted.is_empty() && omitted.iter().any(|r| &r[6] == "down"));
    assert_eq!(omitted.len(), zero.len());
    for (a, b) in omitted.iter().zip(&zero) {
        assert_eq!((&a[6], &a[7]), (&b[6], &b[7]));
        assert_eq!(&b[10], "1");
        assert_eq!(&a[10], if &a[6] == "down" { "0" } else { "1" });
    }
    f.write("ids.tsv", "id\nu\nunknown\n");
    assert!(f.predict(&model, "incomplete").is_err());
    f.write("ids.tsv", "id\nu\nu\n");
    assert!(f.predict(&model, "duplicate").is_err());
}

#[test]
fn invalid_bundles_and_incompatible_og_ids_fail_clearly() {
    let f = Fixture::new();
    let model = f.fit("fit").join("model.prm");
    let mut bytes = fs::read(&model).unwrap();
    for i in [0, 45] {
        bytes[i] ^= 1;
        fs::write(&model, &bytes).unwrap();
        assert!(f.predict(&model, "invalid").is_err());
        bytes[i] ^= 1;
    }
    fs::write(&model, &bytes[..12]).unwrap();
    assert!(f.predict(&model, "invalid").is_err());
    fs::write(&model, &bytes).unwrap();
    f.write(
        "new_tpm.tsv",
        "species\torthogroup\ttpm\nu\tmismatched\t7\n",
    );
    let e = f.predict(&model, "mismatch").unwrap_err();
    assert!(e.to_string().contains("no model OGs"));
}

#[test]
fn fit_only_skips_targets_and_respects_plan_union() {
    let f = Fixture::new();
    f.replace(
        "expression.yml",
        "strategy: fixed_holdout\n  training_group_ids: [A, B]\n  validation_group_ids: [C]",
        "strategy: plan\n  path: plan.tsv",
    );
    f.write(
        "plan.tsv",
        "fold_id\ttraining_group_ids\tvalidation_group_ids\nx\tA\tB\ny\tB\tC\n",
    );
    f.replace("expression.yml", "predict: true", "predict: false");
    f.replace(
        "tpm.tsv",
        "unlabeled\tup\t7\nunlabeled\tdown\t2",
        "ignored\tx\t1",
    );
    let out = f.fit("fit");
    assert!(out.join("model.prm").is_file());
    assert!(!out.join("prediction.tsv").exists());
    assert_eq!(&table(&out, "fits_final.tsv")[0][2], "7");
    assert!(Inputs::fit(&f.path("expression.yml"), &out).is_err());
    f.write("expression.yml", include_str!("../examples/study.yml"));
    assert!(Inputs::fit(&f.path("expression.yml"), &f.path("invalid")).is_err());
}

#[test]
fn intercept_only_model_round_trips() {
    let f = Fixture::new();
    let text = fs::read_to_string(f.path("tpm.tsv")).unwrap();
    let species = fs::read_to_string(f.path("metadata.tsv")).unwrap();
    let mut flat = text.lines().next().unwrap().to_owned();
    for line in species.lines().skip(1) {
        let id = line.split('\t').next().unwrap();
        flat += &format!("\n{id}\tconstant\t2");
    }
    f.write("tpm.tsv", &flat);
    let out = f.fit("fit");
    assert!(
        table(&out, "feature_importance.tsv")
            .iter()
            .all(|r| r[5].parse::<f64>().unwrap() == 0.)
    );
    f.predict(&out.join("model.prm"), "portable").unwrap();
    assert!(
        table(&f.path("portable"), "prediction.tsv")
            .iter()
            .all(|r| &r[2] == "0.5")
    );
}

#[test]
fn prediction_batches_keep_sample_order_and_coverage_across_threads() {
    let f = Fixture::new();
    let model = f.fit("fit").join("model.prm");
    let mut tpm = String::from("species\torthogroup\ttpm\n");
    for i in 0..2077 {
        tpm.push_str(&format!("s{i}\tup\t{}\n", i % 7));
        if i % 3 != 0 {
            tpm.push_str(&format!("s{i}\tdown\t{}\n", i % 5));
        }
    }
    f.write("new_tpm.tsv", &tpm);
    f.write(
        "predict.yml",
        &format!("{}\ncontribution_top_k: 20\n", plain(PREDICT)),
    );
    f.replace("predict.yml", "threads: 2", "threads: 1");
    f.predict(&model, "serial").unwrap();
    f.replace("predict.yml", "threads: 1", "threads: 5");
    f.predict(&model, "parallel").unwrap();
    for name in [
        "prediction.tsv",
        "coverage.tsv",
        "prediction_reference_og.tsv",
        "prediction_reference_summary.tsv",
    ] {
        assert_eq!(
            fs::read(f.path("serial").join(name)).unwrap(),
            fs::read(f.path("parallel").join(name)).unwrap()
        );
    }
}
