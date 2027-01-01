//! End-to-end guarantees for the shared CLI and the portable output layout.
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

const MODES: [&str; 2] = ["expression", "amino_acid"];
fn cli(dir: &Path, args: &[&str], expected: bool) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_phenoradar"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        o.status.success(),
        expected,
        "{args:?}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(if expected { o.stdout } else { o.stderr }).unwrap()
}
fn read(dir: &Path, path: &str) -> String {
    fs::read_to_string(dir.join(path)).unwrap()
}

fn fixture(dir: &Path, mode: &str, split: &str) -> String {
    fs::write(dir.join("meta.tsv"),"species\tstate\tblock\tpair\na\t0\t01\tx\nb\t1\t01\tx\nc\t0\t02\tx\nd\t1\t02\tx\ne\t0\t03\t\nf\t1\t03\t\ng\t0\t\t\nh\t\t\t\n").unwrap();
    fs::write(
        dir.join("plan.tsv"),
        "fold_id\ttraining_group_ids\tvalidation_group_ids\nfirst\t01\t02 03\nsecond\t02\t01 03\n",
    )
    .unwrap();
    let inputs = if mode == "expression" {
        let mut tpm = String::from("species\tog\ttpm\n");
        for id in "abcdefgh".chars() {
            let (a, b) = if "aceg".contains(id) {
                (10, 1)
            } else {
                (1, 10)
            };
            tpm.push_str(&format!("{id}\tup\t{a}\n{id}\tdown\t{b}\n"));
        }
        fs::write(dir.join("tpm.tsv"), tpm).unwrap();
        "orthogroup_tpm: {path: tpm.tsv, sample_id_col: species, orthogroup_col: og, value_col: tpm}"
    } else {
        fs::write(
            dir.join("og.fa"),
            ">a\nAA\n>b\nCK\n>c\nAK\n>d\nCK\n>e\nAA\n>f\nCK\n>g\nAA\n>h\nCK\n",
        )
        .unwrap();
        "amino_acid: {alignment_dir: ., aggregation: aa_frequency}"
    };
    format!("feature_mode: {mode}
runtime: {{execution_stage: full_run, threads: 2, hash_inputs: true}}
dataset:
  metadata: {{path: meta.tsv, sample_id_col: species, trait_state_col: state, split_group_col: block}}
  {inputs}
split: {split}
output_compression: none
model_selection: {{lambda_search: fixed, insufficient_groups_lambda: 0.2}}
conditions:
  - {{name: All, lambda: [0.2, 0.1]}}
  - {{name: Pair, training_subset_col: pair, lambda: 0.5}}
")
}
const HOLDOUT: &str =
    "{strategy: fixed_holdout, training_group_ids: ['01','02'], validation_group_ids: ['03']}";

#[test]
fn full_run_reselects_only_on_training_groups_and_replays() {
    for mode in MODES {
        for split in [HOLDOUT, "{strategy: plan, path: plan.tsv}"] {
            let tmp = tempdir().unwrap();
            let d = tmp.path();
            fs::write(d.join("a.yml"), fixture(d, mode, split)).unwrap();
            cli(d, &["run", "-c", "a.yml", "--out", "out"], true);
            let r = d.join("out");
            let model = r.join("model");
            let members = read(&model, "training_samples.tsv");
            assert_eq!(members.lines().count(), 9);
            assert!(
                members
                    .lines()
                    .skip(1)
                    .all(|l| matches!(l.split('\t').nth(2), Some("01" | "02")))
            );
            assert!(
                !read(&model, "inner_scores.tsv")
                    .split_whitespace()
                    .any(|s| s == "03")
            );
            let targets = read(&r, "prediction/targets.tsv");
            for expected in [
                "e\tholdout\t0",
                "f\tholdout\t1",
                "g\texternal_test\t0",
                "h\tdiscovery_inference\t",
            ] {
                assert!(targets.contains(expected), "{targets}");
            }
            let metrics = read(&model, "metrics_final.tsv");
            for pool in ["train", "holdout", "external_test"] {
                assert_eq!(metrics.matches(&format!("\t{pool}\t")).count(), 2);
            }
            let features = read(&model, "feature_importance.tsv");
            assert!(features.contains("All\t1\t"));
            assert!(features.contains("Pair\t1\t"));
            assert_eq!(read(&r, "prediction/prediction.tsv").lines().count(), 9);
            let audit = records(&r, "prediction/prediction_robustness");
            assert_eq!(audit.len(), 4);
            assert!(
                audit
                    .iter()
                    .all(|r| r["n_refits"] == "2" && matches!(r["sample_id"].as_str(), "g" | "h"))
            );
            let folds = if split == HOLDOUT { 1 } else { 2 };
            assert_eq!(
                read(&r, "cv/prediction_cv.tsv").lines().count(),
                if folds == 1 { 5 } else { 17 }
            );
            assert!(!r.join("cv/model.prm").exists());
            assert!(
                read(&r, "inputs.tsv").lines().skip(1).all(|l| l
                    .split('\t')
                    .next_back()
                    .unwrap()
                    .len()
                    == 64)
            );
            cli(
                d,
                &["fit", "-c", "out/resolved_config.yml", "--out", "replay"],
                true,
            );
            assert!(!d.join("replay/cv").exists());
            for f in [
                "model/model.prm",
                "model/selection.tsv",
                "model/metrics_final.tsv",
                "prediction/prediction.tsv",
                "prediction/prediction_robustness.tsv",
            ] {
                assert_eq!(
                    fs::read(r.join(f)).unwrap(),
                    fs::read(d.join("replay").join(f)).unwrap()
                );
            }
            cli(d, &["run", "-c", "a.yml", "--out", "out"], false);
            cli(d, &["inspect", "out", "--verify"], true);
        }
    }
}

#[test]
fn all_templates_and_saved_model_prediction() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = cli(d, &["config", "--feature-mode", mode], true);
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        assert_eq!(cfg, read(&examples, &format!("run_{mode}.yml")));
        let (name, penalty, alpha) = if mode == "expression" {
            ("Weighted Ridge", "ridge", 0)
        } else {
            ("Weighted LASSO", "lasso", 1)
        };
        assert!(cfg.contains(&format!("  - name: {name}")));
        assert!(cfg.contains(&format!("    regularization: {penalty}")));
        assert!(!cfg.lines().any(|l| l.trim_start().starts_with("alpha:")));
        assert!(cfg.contains("      min: 0.0000001\n"));
        assert!(cfg.contains("      max: 1000\n"));
        assert!(cfg.contains("lambda_search: fixed"));
        assert!(cfg.contains("max_lambda_extensions: 3"));
        assert!(cfg.contains("lambda_scale: absolute"));
        assert!(cfg.contains("intervals_per_decade: 3"));
        assert!(cfg.contains(if mode == "expression" {
            "feature_weighting: cross"
        } else {
            "feature_weighting: site_cross"
        }));
        for stage in ["cv_only", "final_fit"] {
            let template = cli(
                d,
                &["config", "--feature-mode", mode, "--execution-stage", stage],
                true,
            );
            assert_eq!(
                template,
                cfg.replacen(
                    "execution_stage: full_run",
                    &format!("execution_stage: {stage}"),
                    1
                )
            );
        }
        let absolute_examples = |s: String| {
            s.replace("path: ", &format!("path: {}/", examples.display()))
                .replace(
                    "alignment_dir: ",
                    &format!("alignment_dir: {}/", examples.display()),
                )
        };
        let cfg = format!("{}\northogroup_names: ids.tsv\n", absolute_examples(cfg));
        fs::write(d.join("ids.tsv"), "orthogroup\torthodb_name\nOG1\tOriginal name\nOG2\tOriginal name\nup\tOriginal name\ndown\tOriginal name\n").unwrap();
        fs::write(d.join("run.yml"), &cfg).unwrap();
        if mode == "amino_acid" {
            let log = cli(
                d,
                &["prepare-aa", "-c", "run.yml", "--out", "profile"],
                true,
            );
            assert!(log.contains("Input reports in profile"));
            assert!(d.join("profile/amino_acid_inputs.tsv.zst").is_file());
            assert!(!d.join("profile/plan.tsv.zst").exists());
            assert!(!d.join("profile/model").exists());
        }
        cli(d, &["run", "-c", "run.yml", "--out", "full"], true);
        let gallery = read(d, "full/figures/index.html");
        let index = read(d, "full/figures/index.tsv");
        assert_eq!(
            gallery.matches("<a data-stage=").count(),
            index.lines().count() - 1
        );
        for stage in ["cv", "model"] {
            assert!(gallery.contains(&format!("condition_01/{stage}/model_selection_curve.svg")));
        }
        assert!(!gallery.contains("model_selection_grid.svg"));
        let info = cli(d, &["inspect", "full", "--summary"], true);
        assert!(
            info.contains(&format!(
                "selected lambda at the lower boundary (lambda=1e-7, alpha={alpha})"
            )),
            "{info}"
        );
        for (stage, fits) in [("model", 1), ("cv", 3)] {
            let selection = cli(
                d,
                &["inspect", "full", "--table", &format!("{stage}/selection")],
                true,
            );
            assert_eq!(selection.lines().skip(1).count(), fits * 31);
        }
        let mixed = cfg.replace(
            &format!("    regularization: {penalty}"),
            "    regularization: elastic_net\n    alpha: [0, 0.1, 0.5, 0.9, 1]",
        );
        let mixed = mixed
            .replace("lambda_search: fixed", "lambda_search: auto")
            .replace("min: 0.0000001", "min: 0.0001")
            .replace("max: 1000", "max: 1");
        fs::write(d.join("mixed.yml"), mixed).unwrap();
        cli(d, &["run", "-c", "mixed.yml", "--out", "mixed"], true);
        let gallery = read(d, "mixed/figures/index.html");
        for (stage, key) in [
            ("cv", "Selected folds"),
            ("model", "Mean inner CV log loss"),
        ] {
            let path = format!("condition_01/{stage}/model_selection_grid.svg");
            assert!(gallery.contains(&format!("href=\"{path}\"")));
            let grid = read(&d.join("mixed/figures"), &path);
            assert!(grid.contains(key));
            if stage == "cv" {
                let total: usize = grid
                    .lines()
                    .filter_map(|s| s.split_once("Selected folds = "))
                    .map(|(_, v)| v.split('<').next().unwrap().parse::<usize>().unwrap())
                    .sum();
                assert_eq!(total, 3);
            } else {
                assert!(grid.contains(">Selected</text>"));
            }
        }
        let info = cli(d, &["inspect", "mixed", "--summary"], true);
        assert!(info.contains(env!("CARGO_PKG_VERSION")));
        assert!(info.contains("final fit, lambda search"), "{info}");
        assert!(info.contains(if mode == "expression" {
            "CV fit 1,"
        } else {
            "CV fold 1,"
        }));
        assert!(info.contains("alpha=0, 0.1, 0.5, 0.9, 1"), "{info}");
        assert_eq!(
            cli(
                d,
                &["inspect", "full", "--table", "model/selection.tsv.zst"],
                true
            ),
            cli(d, &["inspect", "full", "--table", "model/selection"], true)
        );
        let pred = cli(
            d,
            &[
                "config",
                "--feature-mode",
                mode,
                "--execution-stage",
                "predict",
            ],
            true,
        );
        fs::write(d.join("targets.yml"), absolute_examples(pred)).unwrap();
        if mode == "amino_acid" {
            cli(
                d,
                &[
                    "prepare-aa",
                    "-c",
                    "targets.yml",
                    "--out",
                    "targets-profile",
                ],
                true,
            );
            assert!(
                d.join("targets-profile/amino_acid_inputs.tsv.zst")
                    .is_file()
            );
        }
        assert!(cli(d, &["validate", "-c", "targets.yml"], false).contains("requires --model"));
        assert!(
            cli(
                d,
                &["validate", "-c", "targets.yml", "--model", "wrong.prm"],
                false
            )
            .contains("wrong.prm")
        );
        cli(d, &["validate", "-c", "run.yml"], true);
        cli(
            d,
            &[
                "validate",
                "-c",
                "targets.yml",
                "--model",
                "full/model/model.prm",
            ],
            true,
        );
        cli(
            d,
            &[
                "predict",
                "-c",
                "targets.yml",
                "--model",
                "full/model/model.prm",
                "--out",
                "scores",
            ],
            true,
        );
        let lookup = read(d, "full/model/orthogroup_names.tsv");
        assert!(lookup.contains("Original name ("));
        assert_eq!(read(d, "scores/prediction/orthogroup_names.tsv"), lookup);
        assert!(
            cli(
                d,
                &[
                    "inspect",
                    "scores",
                    "--verify",
                    "--table",
                    "prediction/prediction"
                ],
                true
            )
            .lines()
            .count()
                > 1
        );
        cli(
            d,
            &[
                "run",
                "-c",
                "full/resolved_config.yml",
                "--execution-stage",
                "cv_only",
                "--out",
                "cv_only",
            ],
            true,
        );
        assert!(!d.join("cv_only/model").exists());
        let table = |dir: &str| cli(d, &["inspect", dir, "--table", "cv/prediction_cv"], true);
        assert_eq!(table("full"), table("cv_only"));
    }
}

#[test]
fn portable_inspection_checks_saved_outputs_without_inputs() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let cfg = fixture(d, "expression", HOLDOUT);
    fs::write(d.join("run.yml"), cfg).unwrap();
    cli(d, &["run", "-c", "run.yml", "--out", "full"], true);
    fs::rename(d.join("full"), d.join("moved")).unwrap();
    fs::remove_file(d.join("meta.tsv")).unwrap();
    let args = ["inspect", "moved", "--verify", "--table", "cv/metrics_cv"];
    let data = cli(d, &args, true);
    assert_eq!(data, read(d, "moved/cv/metrics_cv.tsv"));
    let by_path = ["inspect", "moved", "--table", "cv/metrics_cv.tsv"];
    assert_eq!(data, cli(d, &by_path, true));
    let summary = ["inspect", "moved", "--summary", "--verify"];
    let info = cli(d, &summary, true);
    for line in [
        "complete  expression  full_run",
        "cv (",
        "model (",
        "cv/prediction_cv.tsv",
        "model/model.prm",
        "prediction/prediction.tsv",
    ] {
        assert!(info.contains(line), "{info}");
    }
    cli(
        d,
        &["inspect", "moved", "--summary", "--table", "cv/metrics_cv"],
        false,
    );
    fs::write(
        d.join("moved/cv/metrics_cv.tsv"),
        data.replacen("All", "Bad", 1),
    )
    .unwrap();
    assert!(cli(d, &args, false).contains("invalid artifact"));
    assert!(cli(d, &summary, false).contains("invalid artifact"));
    assert!(cli(d, &by_path, false).contains("invalid artifact"));
    fs::remove_file(d.join("moved/cv/metrics_cv.tsv")).unwrap();
    assert!(cli(d, &summary, false).contains("cv/metrics_cv.tsv"));
    assert!(cli(d, &by_path, false).contains("cv/metrics_cv.tsv"));
    // Other verified tables remain available from an intentionally partial copy.
    cli(
        d,
        &["inspect", "moved", "--table", "cv/condition_metrics"],
        true,
    );
}

#[test]
fn invalid_configs_and_incomplete_runs_are_rejected() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    for mode in MODES {
        let cfg = fixture(d, mode, HOLDOUT);
        if mode == "amino_acid" {
            fs::write(
                d.join("run.yml"),
                cfg.replace("aa_frequency", "tpm_weighted_frequency"),
            )
            .unwrap();
            cli(d, &["config", "-c", "run.yml"], true);
            assert!(cli(d, &["validate", "-c", "run.yml"], false).contains("missing tpm="));
        }
        for extra in [
            "typo: 4",
            "threads: 4",
            "study: {training_group_counts: [1]}",
            "runtime: {threads: 1}",
        ] {
            fs::write(d.join("run.yml"), format!("{cfg}{extra}\n")).unwrap();
            cli(d, &["config", "-c", "run.yml"], false);
        }
        fs::write(
            d.join("run.yml"),
            cfg.replace("meta.tsv", "not-present.tsv"),
        )
        .unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", mode], false);
        let m: serde_json::Value =
            serde_json::from_str(&read(&d.join(mode), "run_metadata.json")).unwrap();
        assert_eq!(m["status"], "failed");
        let info = cli(d, &["inspect", mode, "--summary"], true);
        assert!(
            info.contains("Failed at  inputs") && info.contains("not-present.tsv"),
            "{info}"
        );
        assert!(!info.contains("Directory"));
        cli(d, &["inspect", mode, "--summary", "--verify"], false);
        assert!(cli(d, &["inspect", mode], false).contains("failed"));
    }
}

#[test]
fn study_uses_the_same_held_out_samples_across_modes_and_conditions() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let mut predictions = Vec::new();
    for mode in MODES {
        let cfg = fixture(d, mode, HOLDOUT)
            + "study: {training_group_counts: [1,2], repeats: 2, seed: 42}\n";
        fs::write(d.join("run.yml"), cfg).unwrap();
        cli(
            d,
            &[
                "run",
                "-c",
                "run.yml",
                "--execution-stage",
                "cv_only",
                "--out",
                mode,
            ],
            true,
        );
        let r = d.join(mode);
        assert!(!r.join("model").exists());
        assert!(!r.join("cv/cv_contribution.tsv").exists());
        assert!(!r.join("cv/og_contribution.tsv").exists());
        let t = read(&r, "cv/prediction_cv.tsv");
        let mut keys = t
            .lines()
            .skip(1)
            .map(|l| l.split('\t').take(5).collect::<Vec<_>>().join("\t"))
            .collect::<Vec<_>>();
        assert_eq!(keys.len(), 16);
        keys.sort();
        for kind in ["macro", "pooled"] {
            let file = format!("condition_01/cv/learning_curve_{kind}.svg");
            assert!(read(&r.join("figures"), &file).contains("Training groups"));
        }
        predictions.push(keys);
        assert!(read(&r, "cv/selection.tsv").contains("insufficient_groups"));
    }
    assert_eq!(predictions[0], predictions[1]);
}

type Row = std::collections::BTreeMap<String, String>;
fn records(d: &Path, f: &str) -> Vec<Row> {
    csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(d.join(format!("{f}.tsv")))
        .unwrap()
        .deserialize()
        .map(Result::unwrap)
        .collect()
}
fn number(r: &Row, k: &str) -> f64 {
    r[k].parse().unwrap()
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-9, "{x} != {y}");
}
fn same(a: &Row, b: &Row, keys: &[&str]) -> bool {
    keys.iter().all(|&k| a[k] == b[k])
}

#[test]
fn fixed_grid_warns_only_for_the_final_choice_on_a_nontrivial_path() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, "{strategy: logo}");
        let header = cfg.split_once("model_selection:").unwrap().0;
        // All slopes are zero: best keeps the first value, one_se takes the
        // largest. The first value is interior in the unsorted three-point grid.
        for rule in ["best", "one_se"] {
            fs::write(
                d.join("fixed.yml"),
                format!(
                    "{header}figures: {{enabled: false}}
model_selection: {{selection_rule: {rule}}}
conditions:
  - {{name: mixed, regularization: elastic_net, alpha: [0.5, 1], lambda: [100, 1000, 10]}}
  - {{name: low, regularization: lasso, lambda: [10, 100]}}
  - {{name: scalar, regularization: lasso, lambda: 10}}
  - {{name: alpha_only, regularization: elastic_net, alpha: [0.5, 1], lambda: 10}}
"
                ),
            )
            .unwrap();
            cli(d, &["fit", "-c", "fixed.yml", "--out", rule], true);
            let meta: serde_json::Value =
                serde_json::from_str(&read(&d.join(rule), "run_metadata.json")).unwrap();
            let warnings: Vec<_> = meta["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_str().unwrap())
                .filter(|s| s.contains("boundary"))
                .collect();
            if rule == "best" {
                assert_eq!(warnings.len(), 1, "{warnings:?}");
                assert!(warnings[0].contains("condition low, final fit, selected lambda at the lower boundary (lambda=1e1, alpha=1)"));
            } else {
                assert_eq!(warnings.len(), 2, "{warnings:?}");
                assert!(warnings.iter().all(|w| w.contains("upper boundary")));
                assert!(
                    warnings
                        .iter()
                        .any(|w| w.contains("condition mixed,")
                            && w.contains("lambda=1e3, alpha=0.5"))
                );
            }
        }
    }
}

#[test]
fn automatic_search_reaches_nonzero_slopes_below_an_intercept_only_grid() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, "{strategy: logo}");
        let header = cfg.split_once("model_selection:").unwrap().0;
        for search in ["fixed", "auto"] {
            fs::write(d.join("run.yml"), format!("{header}figures: {{enabled: false}}
model_selection: {{lambda_search: {search}, max_lambda_extensions: 2}}
conditions:
  - {{name: plain, feature_weighting: none, regularization: elastic_net, alpha: [0.5, 1], lambda: [100, 10]}}
")).unwrap();
            cli(d, &["fit", "-c", "run.yml", "--out", search], true);
            let selection = records(&d.join(search), "model/selection");
            let scores = records(&d.join(search), "model/inner_scores");
            let count = if mode == "expression" {
                "nonzero_ogs"
            } else {
                "nonzero"
            };
            assert!(
                scores
                    .iter()
                    .filter(|r| number(r, "lambda_value") >= 10.)
                    .all(|r| r[count] == "0")
            );
            if search == "fixed" {
                assert_eq!(selection.len(), 4);
                assert!(
                    selection
                        .iter()
                        .all(|r| r["lambda_search_status"] == "fixed")
                );
            } else {
                for alpha in [0.5, 1.] {
                    assert!(
                        scores
                            .iter()
                            .any(|r| number(r, "alpha") == alpha && number(r, count) > 0.)
                    );
                }
                assert!(
                    selection
                        .iter()
                        .any(|r| r["selected"] == "true" && number(r, "lambda_value") < 10.)
                );
            }
        }
    }
}

#[test]
fn joint_selection_matches_separate_weighted_families() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let base = fixture(d, mode, "{strategy: logo}");
        let header = base.split_once("conditions:").unwrap().0.replace(
            "lambda_search: fixed",
            "lambda_search: auto, max_lambda_extensions: 1",
        );
        let weight = if mode == "expression" {
            "cross"
        } else {
            "site_cross"
        };
        // Run the reference separately so it cannot reuse any candidate scores.
        let run = |out: &str, conditions: &[(&str, &str)]| {
            let mut cfg = format!("{header}figures: {{enabled: false}}\nconditions:\n");
            for (name, penalty) in conditions {
                cfg.push_str(&format!("  - {{name: {name}, regularization: {penalty}, feature_weighting: {weight}, lambda: [0.2, 0.1]}}\n"));
            }
            fs::write(d.join("run.yml"), cfg).unwrap();
            cli(d, &["run", "-c", "run.yml", "--out", out], true);
        };
        // An interior zero checks that dispatch uses each candidate, not the first alpha.
        run(
            "joint",
            &[("joint", "elastic_net, alpha: [1, 0.5, 0, 0.1, 0.9]")],
        );
        run(
            "separate",
            &[
                ("ridge", "ridge"),
                ("lasso", "lasso"),
                ("interior", "elastic_net, alpha: [0.5, 0.1, 0.9]"),
            ],
        );
        for stage in ["cv", "model"] {
            let joint = records(d, &format!("joint/{stage}/selection"));
            let separate = records(d, &format!("separate/{stage}/selection"));
            assert_eq!(joint.len(), separate.len());
            assert!(joint.iter().any(|r| r["lambda_extension"] != "0"));
            for r in &joint {
                let other = separate
                    .iter()
                    .find(|s| same(r, s, &["training_group_ids", "alpha", "lambda_value"]))
                    .unwrap();
                assert!(same(
                    r,
                    other,
                    &[
                        "regularization",
                        "n_scored",
                        "lambda_extension",
                        "lambda_search_status"
                    ]
                ));
                close(number(r, "mean"), number(other, "mean"));
                close(number(r, "se"), number(other, "se"));
            }
            let selected: Vec<_> = joint.iter().filter(|r| r["selected"] == "true").collect();
            assert_eq!(selected.len(), if stage == "cv" { 3 } else { 1 });
            if stage == "model" {
                let table = if mode == "expression" {
                    "fits_final"
                } else {
                    "amino_acid_models"
                };
                let fits = records(d, &format!("joint/model/{table}"));
                assert_eq!(fits.len(), 1);
                assert!(same(&fits[0], selected[0], &["regularization", "alpha"]));
                close(
                    number(&fits[0], "lambda"),
                    number(selected[0], "lambda_value"),
                );
            }
            for best in selected {
                let group: Vec<_> = joint
                    .iter()
                    .filter(|r| r["training_group_ids"] == best["training_group_ids"])
                    .collect();
                assert_eq!(group.iter().filter(|r| r["selected"] == "true").count(), 1);
                assert!(
                    group
                        .iter()
                        .all(|r| number(best, "mean") <= number(r, "mean"))
                );
            }
        }
    }
}

#[test]
fn mixed_alpha_validates_every_endpoint_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let base = fixture(d, mode, HOLDOUT);
        let header = base.split_once("conditions:").unwrap().0;
        for setting in ["lambda_scale: ratio", "coefficient_constraint: nonnegative"] {
            let cfg = format!(
                "{header}conditions:\n  - {{name: mixed, regularization: elastic_net, alpha: [0.5, 1, 0], lambda: 0.1, {setting}}}\n"
            );
            fs::write(d.join("cfg.yml"), &cfg).unwrap();
            assert!(cli(d, &["config", "-c", "cfg.yml"], false).contains("alpha > 0"));
            fs::write(d.join("cfg.yml"), cfg.replace("[0.5, 1, 0]", "[0.5, 1]")).unwrap();
            cli(d, &["config", "-c", "cfg.yml"], true);
        }
    }
}

#[test]
fn local_terms_and_complete_group_contrasts_reproduce_scores() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let aa = mode == "amino_acid";
        let mut cfg = fixture(d, mode, "{strategy: plan, path: plan.tsv}");
        // A group can occur in several folds, with distinct models.
        cfg.push_str("  - {name: Sparse, regularization: lasso, lambda: 0.01}\n  - {name: InterceptOnly, regularization: lasso, lambda_scale: ratio, lambda: 1.0}\ncontribution_top_k: 1\n");
        if aa {
            cfg.push_str("site_contribution_top_k: 1\nwrite_feature_reports: false\n");
            fs::write(
                d.join("og2.fa"),
                ">a\nA\n>b\nC\n>c\nA\n>d\nC\n>e_1\nA\n>e_2\nD\n>f\n-\n>g\nD\n>h\nC\n",
            )
            .unwrap();
        }
        fs::write(d.join("run.yml"), &cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "res"], true);
        let dir = d.join("res");
        let cv = records(&dir, "cv/prediction_cv");
        let groups = records(&dir, "cv/cv_contribution_by_group");
        for record in &cv {
            let keys = ["condition", "fold_id", "group_id"];
            let sum = groups
                .iter()
                .filter(|g| same(g, record, &keys))
                .map(|g| number(g, "cv_contribution"))
                .sum::<f64>();
            let mean = |label: &str| {
                let v = cv
                    .iter()
                    .filter(|s| same(s, record, &keys) && s["true_label"] == label)
                    .map(|s| number(s, "logit"))
                    .collect::<Vec<_>>();
                v.iter().sum::<f64>() / v.len() as f64
            };
            close(sum, mean("1") - mean("0"));
        }
        let summary = records(&dir, "cv/cv_contribution");
        assert!(!summary.is_empty());
        for r in summary {
            assert_eq!(r["n_valid_groups"], "3");
            let mut means = [0.; 3];
            for (g, id) in means.iter_mut().zip(["01", "02", "03"]) {
                let rows = groups
                    .iter()
                    .filter(|s| same(&r, s, &["condition", "feature"]) && s["group_id"] == id)
                    .collect::<Vec<_>>();
                *g = rows
                    .iter()
                    .map(|s| number(s, "cv_contribution"))
                    .sum::<f64>()
                    / rows.len() as f64;
            }
            close(
                number(&r, "cv_contribution"),
                means.iter().sum::<f64>() / 3.,
            );
            close(
                number(&r, "cv_positive_fraction"),
                means.iter().filter(|&&x| x > 0.).count() as f64 / 3.,
            );
        }
        for prefix in ["cv/", "model/", "prediction/prediction_"] {
            let info = records(&dir, &format!("{prefix}contribution_summary"));
            let refs = records(&dir, &format!("{prefix}reference_summary"));
            let terms = records(&dir, &format!("{prefix}reference_og"));
            assert_eq!(refs.len(), info.len());
            assert!(!terms.is_empty());
            for t in &terms {
                assert_eq!(t["rank"], "1");
                close(
                    number(t, "delta"),
                    number(t, "raw_contribution") - number(t, "training_negative_mean"),
                );
                assert_eq!(t["direction"] == "positive", number(t, "delta") > 0.);
            }
            for (r, base) in refs.iter().zip(&info) {
                let keys = ["condition", "sample_id", "fold_id", "model_id"];
                assert!(same(r, base, &keys));
                let mut z = number(r, "negative_reference_logit");
                for sign in ["positive", "negative"] {
                    let shown = terms
                        .iter()
                        .filter(|t| same(t, r, &keys) && t["direction"] == sign)
                        .map(|t| number(t, "delta"))
                        .sum::<f64>();
                    let total = number(r, &format!("{sign}_delta"));
                    close(total, shown + number(r, &format!("other_{sign}")));
                    z += total;
                }
                close(z, number(base, "logit"));
                close(number(r, "reconstruction_error"), 0.);
                if r["condition"] == "InterceptOnly" {
                    assert!(r["unsupported_og_abs_fraction"].is_empty());
                    assert_eq!(r["n_positive_top10"], "0");
                }
                if prefix == "cv/" {
                    // The two outer models each have just one training negative.
                    // Validation-only samples cannot affect this reference.
                    let id = if r["fold_id"] == "first" { "a" } else { "c" };
                    let fitted = if mode == "amino_acid" {
                        let train = records(&dir, "cv/amino_acid_predictions");
                        Some(number(
                            train
                                .iter()
                                .find(|t| t["model_id"] == r["model_id"] && t["sample_id"] == id)
                                .unwrap(),
                            "logit",
                        ))
                    } else {
                        None
                    };
                    if let Some(logit) = fitted {
                        close(number(r, "negative_reference_logit"), logit);
                    }
                }
            }
            assert_eq!(info.len(), if prefix == "cv/" { 32 } else { 16 });
            for level in if aa { vec!["og", "site"] } else { vec!["og"] } {
                let terms = records(&dir, &format!("{prefix}{level}_contribution"));
                assert!(!terms.is_empty());
                assert!(
                    terms
                        .iter()
                        .all(|r| r["rank"] == "1" && r["condition"] != "InterceptOnly")
                );
                let suffix = if level == "site" { "site_" } else { "" };
                for r in &info {
                    let mut z = number(r, "intercept");
                    for sign in ["negative", "positive"] {
                        let shown = terms
                            .iter()
                            .filter(|t| {
                                same(t, r, &["condition", "fold_id", "sample_id"])
                                    && t["direction"] == sign
                            })
                            .map(|t| number(t, "contribution"))
                            .sum::<f64>();
                        let rest = number(r, &format!("other_{suffix}{sign}"));
                        if level == "og" {
                            close(shown + rest, number(r, &format!("{sign}_sum")));
                        }
                        z += shown + rest;
                    }
                    close(z, number(r, "logit"));
                    close(number(r, "reconstruction_error"), 0.);
                }
            }
        }
    }
}

#[test]
fn single_state_blocks_are_undefined_and_disabled_tables_are_absent() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, HOLDOUT) + "contribution_top_k: 0\n";
        fs::write(
            d.join("meta.tsv"),
            read(d, "meta.tsv").replace("f\t1\t03", "f\t0\t03"),
        )
        .unwrap();
        fs::write(d.join("run.yml"), &cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "on"], true);
        let dir = d.join("on");
        assert!(!dir.join("cv/contribution_summary.tsv").exists());
        for name in [
            "cv/reference_og.tsv",
            "cv/reference_distribution.tsv",
            "model/reference_distribution.tsv",
            "figures/evidence.tsv",
            "model/reference_summary.tsv",
            "prediction/prediction_reference_og.tsv",
        ] {
            assert!(!dir.join(name).exists());
        }
        for name in ["cv/cv_contribution_by_group", "cv/cv_contribution"] {
            let rows = records(&dir, name);
            assert!(!rows.is_empty());
            for r in rows {
                assert!(r["cv_contribution"].is_empty());
                if name == "cv/cv_contribution" {
                    assert!(r["cv_positive_fraction"].is_empty());
                    assert_eq!(r["n_valid_groups"], "0");
                }
            }
        }
        fs::write(d.join("run.yml"), cfg + "cv_contribution: false\n").unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "off"], true);
        assert!(!d.join("off/cv/cv_contribution.tsv").exists());
        for f in [
            "cv/prediction_cv.tsv",
            "model/model.prm",
            "prediction/prediction.tsv",
        ] {
            assert_eq!(
                fs::read(dir.join(f)).unwrap(),
                fs::read(d.join("off").join(f)).unwrap()
            );
        }
    }
}

// Scoring an identical target set with one worker exercises the streaming
// amino-acid path. Automatic prediction uses two workers and staged panels.
#[test]
fn portable_prediction_replays_signed_terms_for_held_out_and_new_rows() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let mut cfg = fixture(d, mode, HOLDOUT);
        let metadata = "metadata: {path: targets.tsv, sample_id_col: species}";
        fs::write(d.join("targets.tsv"), "species\ne\nf\ng\nh\n").unwrap();
        let mut files = vec![
            "prediction_og_contribution",
            "prediction_contribution_summary",
            "prediction_reference_og",
            "prediction_reference_summary",
        ];
        let target = if mode == "amino_acid" {
            fs::write(
                d.join("og.fa"),
                ">a\nAA\n>b\nCK\n>c\nAK\n>d\nCK\n>e_1\nAK\n>e_2\nDT\n>f\n--\n>g\nDD\n>h\nCK\n",
            )
            .unwrap();
            fs::create_dir(d.join("targets")).unwrap();
            fs::write(
                d.join("targets/og.fa"),
                ">e_1\nAK\n>e_2\nDT\n>f\n--\n>g\nDD\n>h\nCK\n",
            )
            .unwrap();
            cfg.push_str("site_contribution_top_k: 10\n");
            files.push("prediction_site_contribution");
            format!(
                "site_contribution_top_k: 10\ndataset:\n  {metadata}\n  amino_acid: {{alignment_dir: targets, aggregation: aa_frequency}}"
            )
        } else {
            let tpm = read(d, "tpm.tsv").replace("e\tup\t10", "e\tup\t1000");
            fs::write(d.join("tpm.tsv"), tpm).unwrap();
            cfg.push_str("preprocess: {clip_to_training_range: true,pseudocount: 3.5}\n");
            format!(
                "{metadata}\northogroup_tpm: {{path: tpm.tsv, sample_id_col: species, orthogroup_col: og, value_col: tpm}}"
            )
        };
        fs::write(d.join("fit.yml"), cfg).unwrap();
        fs::write(d.join("targets.yml"),format!("feature_mode: {mode}\noutput_compression: none\nruntime: {{threads: 1}}\n{target}\n")).unwrap();
        cli(d, &["fit", "-c", "fit.yml", "--out", "auto"], true);
        cli(
            d,
            &[
                "predict",
                "-c",
                "targets.yml",
                "--model",
                "auto/model/model.prm",
                "--out",
                "replay",
            ],
            true,
        );
        for file in files {
            let get = |dir: &str| {
                let mut rows = records(&d.join(dir), &format!("prediction/{file}"));
                rows.sort();
                rows
            };
            let a = get("auto");
            assert!(!a.is_empty());
            assert_eq!(a, get("replay"));
            if file == "prediction_reference_summary" && mode == "amino_acid" {
                for r in &a {
                    if matches!(r["sample_id"].as_str(), "f" | "g") {
                        close(number(r, "unsupported_og_abs_fraction"), 1.);
                        let expected = 1. / (1. + (-number(r, "negative_reference_logit")).exp());
                        close(
                            number(r, "probability_if_unsupported_terms_at_reference"),
                            expected,
                        );
                    } else {
                        close(number(r, "unsupported_og_abs_fraction"), 0.);
                    }
                }
            }
            if file == "prediction_reference_og" && mode == "amino_acid" {
                for t in &a {
                    match t["sample_id"].as_str() {
                        "f" | "g" => {
                            assert_eq!(t["support_count"], "0");
                            close(number(t, "raw_contribution"), 0.);
                            close(number(t, "delta"), -number(t, "training_negative_mean"));
                        }
                        "e" | "h" => assert!(number(t, "support_count") > 0.),
                        _ => panic!(),
                    }
                }
            }
            if file == "prediction_contribution_summary" && mode == "amino_acid" {
                for s in &a {
                    if matches!(s["sample_id"].as_str(), "f" | "g") {
                        close(number(s, "logit"), number(s, "intercept"));
                    }
                }
            }
        }
    }
}

#[test]
fn studies_share_fits_and_fill_zeros_only_within_the_retained_union() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, "{strategy: plan, path: plan.tsv}")
            .replace("full_run", "cv_only")
            + "study: {training_group_counts: [1], repeats: 2}\ncv_contribution: true\ncontribution_top_k: 1\n";
        fs::write(d.join("run.yml"), cfg).unwrap();
        if mode == "expression" {
            let mut tpm = read(d, "tpm.tsv");
            for s in "abcdefgh".chars() {
                let a = if "cd".contains(s) {
                    0
                } else if "ae".contains(s) {
                    2
                } else {
                    10
                };
                tpm.push_str(&format!("{s}\tSometimes\t{a}\n{s}\tNever\t0\n"));
            }
            fs::write(d.join("tpm.tsv"), tpm).unwrap();
        } else {
            fs::write(
                d.join("Sometimes.fa"),
                ">a\nA\n>b\nC\n>c\nA\n>d\nA\n>e\nA\n>f\nC\n",
            )
            .unwrap();
            fs::write(
                d.join("Never.fa"),
                ">a\nA\n>b\nA\n>c\nA\n>d\nA\n>e\nA\n>f\nA\n",
            )
            .unwrap();
        }
        cli(d, &["run", "-c", "run.yml", "--out", "report"], true);
        let r = d.join("report/cv");
        let group = records(&r, "cv_contribution_by_group");
        assert!(
            group
                .iter()
                .all(|s| s["feature"] != "Never" && s["training_group_count"] == "1")
        );
        let repeated = group
            .iter()
            .filter(|s| {
                s["feature"] == "Sometimes" && s["group_id"] == "03" && s["condition"] == "All"
            })
            .collect::<Vec<_>>();
        assert_eq!(repeated.len(), 4);
        for s in repeated {
            if s["fold_id"].ends_with("second") {
                close(number(s, "cv_contribution"), 0.);
            } else {
                assert!(number(s, "cv_contribution") > 0.);
            }
        }
        assert!(
            records(&r, "cv_contribution")
                .iter()
                .all(|s| s["n_valid_groups"] == "3")
        );
        assert_eq!(records(&r, "contribution_summary").len(), 32);
    }
}

#[test]
fn outer_models_score_targets_separately_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, HOLDOUT)
            + "  - {name: Sparse, regularization: lasso, lambda_scale: ratio, lambda: 0.2}\n  - {name: Elastic, regularization: elastic_net, alpha: 0.5, lambda_scale: ratio, lambda: 0.3}\nfinal_fit: {block_robustness: false}\n";
        fs::write(d.join("run.yml"), &cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
        let root = d.join("run");
        // The single outer model and final fit use exactly the same training groups.
        let outer = records(&root, "cv/target_predictions_by_fold");
        let final_rows = records(&root, "prediction/prediction");
        assert_eq!(outer.len(), 8);
        for row in &outer {
            let id = &row["sample_id"];
            assert!(matches!(id.as_str(), "g" | "h"));
            assert_eq!(
                row["pool"],
                if id == "h" {
                    "discovery_inference"
                } else {
                    "external_test"
                }
            );
            let other = final_rows
                .iter()
                .find(|r| same(row, r, &["condition", "sample_id"]))
                .unwrap();
            close(number(row, "prob"), number(other, "prob"));
            close(number(row, "logit"), number(other, "logit"));
        }
        assert!(
            records(&root, "cv/prediction_cv")
                .iter()
                .all(|r| matches!(r["sample_id"].as_str(), "e" | "f"))
        );
        assert!(!root.join("prediction/prediction_robustness.tsv").exists());
        assert!(
            records(&root, "figures/index")
                .iter()
                .filter(|r| r["path"].ends_with("target_probability_by_fold.svg"))
                .count()
                == 8
        );
        fs::write(
            d.join("off.yml"),
            cfg.replace("block_robustness: false", "predict: false"),
        )
        .unwrap();
        cli(d, &["run", "-c", "off.yml", "--out", "off"], true);
        assert!(!d.join("off/cv/target_predictions_by_fold.tsv").exists());
        for table in ["cv/prediction_cv", "cv/selection", "cv/condition_metrics"] {
            assert_eq!(records(&root, table), records(&d.join("off"), table));
        }
    }
}

#[test]
fn block_robustness_matches_independent_refits_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg=fixture(d, mode, HOLDOUT).replace("[0.2, 0.1]","0.2")+
        "  - {name: Elastic, regularization: elastic_net, alpha: 0.5, lambda_scale: ratio, lambda: 0.2}
  - {name: Lasso, regularization: lasso, lambda_scale: ratio, lambda: 0.5}
  - {name: InterceptOnly, regularization: lasso, lambda_scale: ratio, lambda: 1.0}
";
        let run = |dir: &str, text: &str| {
            fs::write(d.join("fit.yml"), text).unwrap();
            cli(d, &["fit", "-c", "fit.yml", "--out", dir], true);
            records(&d.join(dir), "prediction/prediction")
        };
        let base = run("auto", &cfg);
        let off = cfg.clone() + "final_fit: {block_robustness: false}\n";
        assert_eq!(run("off", &off), base);
        assert!(!d.join("off/prediction/prediction_robustness.tsv").exists());
        for file in [
            "model/model.prm",
            "model/metrics_final.tsv",
            "prediction/prediction.tsv",
        ] {
            assert_eq!(
                fs::read(d.join("auto").join(file)).unwrap(),
                fs::read(d.join("off").join(file)).unwrap()
            );
        }
        let omit1 = run("omit1", &off.replace("'01','02'", "'02'"));
        let omit2 = run("omit2", &off.replace("'01','02'", "'01'"));
        let result = records(&d.join("auto"), "prediction/prediction_robustness");
        let block = records(&d.join("auto"), "prediction/prediction_robustness_by_block");
        assert_eq!(block.len(), 2 * result.len());
        assert!(
            !d.join("off/prediction/prediction_robustness_by_block.tsv")
                .exists()
        );
        assert_eq!(result.len(), 10);
        for row in &result {
            let lookup = |rows: &[Row]| {
                number(
                    rows.iter()
                        .find(|v| same(v, row, &["condition", "sample_id"]))
                        .unwrap(),
                    "prob",
                )
            };
            let (p, x, y) = (lookup(&base), lookup(&omit1), lookup(&omit2));
            for (group, expected) in [("01", x), ("02", y)] {
                let b = block
                    .iter()
                    .find(|r| {
                        same(r, row, &["condition", "sample_id", "pool"])
                            && r["omitted_block_id"] == group
                    })
                    .unwrap();
                close(number(b, "prob"), expected);
                close(1. / (1. + (-number(b, "logit")).exp()), expected);
            }
            assert_eq!(row["status"], "complete", "{row:?}");
            assert_eq!(row["n_blocks"], "2");
            assert_eq!(row["n_refits"], "2");
            assert_eq!(
                row["pool"],
                match row["sample_id"].as_str() {
                    "g" => "external_test",
                    "h" => "discovery_inference",
                    _ => panic!(),
                }
            );
            close(number(row, "prob"), p);
            close(number(row, "refit_prob_min"), x.min(y));
            close(number(row, "refit_prob_max"), x.max(y));
            let sign = if p >= 0.5 { 1. } else { -1. };
            let support = |v: f64| if p >= 0.5 { v } else { 1. - v };
            let count = [x, y]
                .into_iter()
                .filter(|q| (*q - 0.5) * sign > 0.)
                .count();
            close(number(row, "n_agree"), count as f64);
            close(number(row, "agreement_fraction"), count as f64 / 2.);
            close(
                number(row, "min_support"),
                support(p).min(support(x)).min(support(y)),
            );
            if (x - y).abs() > 1e-10 {
                assert_eq!(
                    row["weakest_refit_block_id"],
                    if support(x) < support(y) { "01" } else { "02" }
                );
            }
            assert_eq!(row["robust"], (p != 0.5 && count == 2).to_string());
            if row["condition"] == "InterceptOnly" {
                assert_eq!(row["n_tied"], "2");
                assert_eq!(row["robust"], "false");
            }
        }
        run("single", &cfg.replace("'01','02'", "'02'"));
        let single = records(&d.join("single"), "prediction/prediction_robustness");
        assert_eq!(single.len(), 10);
        assert!(single.iter().all(|r| r["status"] == "unavailable"
            && r["n_refits"] == "0"
            && r["robust"].is_empty()
            && r["min_support"].is_empty()));
        fs::write(
            d.join("zip.yml"),
            cfg.replace("output_compression: none", "output_compression: zstd"),
        )
        .unwrap();
        cli(d, &["fit", "-c", "zip.yml", "--out", "compressed"], true);
        assert!(
            d.join("compressed/prediction/prediction_robustness.tsv.zst")
                .exists()
        );
        assert!(
            d.join("compressed/prediction/prediction_robustness_by_block.tsv.zst")
                .exists()
        );
        cli(d, &["inspect", "compressed", "--verify"], true);
    }
}

#[test]
fn portable_reference_includes_missing_alignments_when_training_reports_are_off() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    // Both OGs must contribute so that one can be absent at prediction.
    let cfg = fixture(d, "amino_acid", HOLDOUT)
        .replace("[0.2, 0.1]", "0.2")
        .replace("name: All,", "name: All, regularization: ridge,")
        .replace("name: Pair,", "name: Pair, regularization: ridge,");
    fs::write(
        d.join("extra.fa"),
        ">a\nA\n>b\nC\n>c\nA\n>d\nC\n>e\nA\n>f\nC\n>g\n-\n>h\n-\n",
    )
    .unwrap();
    fs::write(d.join("on.yml"), &cfg).unwrap();
    fs::write(
        d.join("off.yml"),
        cfg + "contribution_top_k: 0\nfinal_fit: {predict: false}\n",
    )
    .unwrap();
    for name in ["on", "off"] {
        cli(
            d,
            &["fit", "-c", &format!("{name}.yml"), "--out", name],
            true,
        );
    }
    assert!(!d.join("off/model/reference_og.tsv").exists());
    assert_eq!(
        fs::read(d.join("on/model/model.prm")).unwrap(),
        fs::read(d.join("off/model/model.prm")).unwrap()
    );
    fs::create_dir(d.join("new")).unwrap();
    fs::write(d.join("new/og.fa"), ">g\nAA\n>h\nCK\n").unwrap();
    fs::write(d.join("new/ids.tsv"), "species\ng\nh\n").unwrap();
    fs::write(
        d.join("predict.yml"),
        "feature_mode: amino_acid
output_compression: none
runtime: {threads: 2}
dataset:
  metadata: {path: new/ids.tsv, sample_id_col: species}
  amino_acid: {alignment_dir: new, aggregation: aa_frequency}
",
    )
    .unwrap();
    cli(
        d,
        &[
            "predict",
            "-c",
            "predict.yml",
            "--model",
            "off/model/model.prm",
            "--out",
            "new_run",
        ],
        true,
    );
    for f in ["prediction_reference_summary", "prediction_reference_og"] {
        let path = format!("prediction/{f}");
        let mut auto = records(&d.join("on"), &path);
        auto.retain(|r| matches!(r["sample_id"].as_str(), "g" | "h"));
        let mut replay = records(&d.join("new_run"), &path);
        auto.sort();
        replay.sort();
        assert!(!auto.is_empty());
        assert_eq!(auto, replay);
        if f == "prediction_reference_og" {
            assert!(auto.iter().any(|r| r["feature"] == "extra"
                && r["support_count"] == "0"
                && number(r, "raw_contribution") == 0.
                && number(r, "delta") != 0.));
        }
    }
}

#[test]
fn final_enrichment_uses_all_features_and_preserves_the_fit() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let mut y = fixture(d, mode, HOLDOUT);
        let aa = mode == "amino_acid";
        let (a, b) = if aa {
            fs::write(
                d.join("other.fa"),
                ">a\nA\n>b\nA\n>c\nC\n>d\nA\n>e\nC\n>f\nC\n>g\nC\n>h\nA\n",
            )
            .unwrap();
            y.push_str("write_feature_reports: true\n");
            ("og", "other")
        } else {
            ("up", "down")
        };
        fs::write(d.join("raw.yml"), &y).unwrap();
        cli(d, &["run", "-c", "raw.yml", "--out", "raw"], true);
        fs::write(
            d.join("custom.tsv"),
            format!(
                "orthogroup\tcollection\tterm\n{a}\tGO\tX\n{a}\tGO\tX\n{b}\tGO\tY\nabsent\tGO\tZ\n"
            ),
        )
        .unwrap();
        fs::write(
            d.join("cpm.tsv"),
            format!("orthogroup\tcell_type\tcpm\n{a}\tA\t9\n{a}\tB\t1\n{b}\tA\t1\n{b}\tB\t4\n"),
        )
        .unwrap();
        y.push_str("final_fit:\n  enrichment: {annotations: custom.tsv, cell_type_cpm: cpm.tsv, n_draws: 499, seed: 73}\n");
        let y = y.replace(
            "write_feature_reports: true",
            "write_feature_reports: false",
        );
        fs::write(d.join("test.yml"), &y).unwrap();
        cli(d, &["run", "-c", "test.yml", "--out", "run"], true);
        cli(d, &["inspect", "run", "--verify"], true);
        let model = d.join("run/model");
        for path in [
            "model/model.prm",
            "model/feature_importance.tsv",
            "prediction/prediction.tsv",
            "cv/prediction_cv.tsv",
        ] {
            assert_eq!(
                fs::read(d.join("raw").join(path)).unwrap(),
                fs::read(d.join("run").join(path)).unwrap()
            );
        }
        assert!(!model.join("site_importance.tsv").exists());
        assert!(!d.join("run/cv/enrichment.tsv").exists());
        assert!(read(d, "run/inputs.tsv").contains("cell_type_cpm\t"));
        let output = read(&model, "enrichment.tsv");
        assert_eq!(output.lines().count(), 9);
        let fraction = if aa { 2. / 3. } else { 0.5 };
        let original = read(
            d,
            if aa {
                "raw/model/site_importance.tsv"
            } else {
                "raw/model/feature_importance.tsv"
            },
        );
        let x = original
            .lines()
            .skip(1)
            .map(|l| l.split('\t').collect::<Vec<_>>())
            .filter(|f| f[2] == a && f[0] == if aa { "1" } else { "All" })
            .map(|f| f[5].parse::<f64>().unwrap())
            .sum::<f64>();
        assert!(x > 0.);
        for l in output.lines().skip(1) {
            let fields: Vec<_> = l.split('\t').collect();
            assert_eq!(fields[2], if aa { "site" } else { "og" });
            assert_eq!(fields[3], "random_set");
            let value = fields[9].parse::<f64>().unwrap();
            let expected = fields[10].parse::<f64>().unwrap();
            match fields[4] {
                "X" => {
                    assert!((expected - fraction).abs() < 1e-12);
                    if fields[0] == "All" {
                        assert!((x - value).abs() < 1e-12);
                    }
                }
                "A" => {
                    assert!((expected - (0.2 + 0.7 * fraction)).abs() < 1e-12);
                    if fields[0] == "All" {
                        assert!((0.2 + 0.7 * x - value).abs() < 1e-12);
                    }
                }
                "Y" | "B" => (),
                _ => panic!("{l}"),
            }
            assert_eq!(fields[13], if fields[1] == "GO" { "bh" } else { "holm" });
        }
        if aa {
            assert!(read(d, "run/run_metadata.json").contains("Within-OG correlation"));
        }
        let replay = read(d, "run/resolved_config.yml")
            .replace("execution_stage: full_run", "execution_stage: final_fit");
        fs::write(d.join("replay.yml"), replay).unwrap();
        cli(d, &["run", "-c", "replay.yml", "--out", "replay"], true);
        assert_eq!(read(d, "replay/model/enrichment.tsv"), output);
    }
}

#[test]
fn official_labels_and_colors_are_independent_of_fitting() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let config = fixture(d, mode, HOLDOUT)
            .replace("output_compression: none", "output_compression: zstd");
        let id = if mode == "expression" { "up" } else { "og" };
        fs::write(d.join("names.tsv"),format!("orthogroup\ttaxid\torthodb_release\torthodb_name\n{id}\t3193\tv12\tATP & Mg <bound>\nunused\t3193\tv12\tUnused\n")).unwrap();
        fs::write(
            d.join("a.yml"),
            format!("{config}figures: {{enabled: false}}\n"),
        )
        .unwrap();
        fs::write(d.join("b.yml"),format!("{config}orthogroup_names: names.tsv\nfigures:\n  colors: {{trait_0: '#1A3F7B', trait_1: '#D05566', accent: '#513E80'}}\n")).unwrap();
        for tag in ["a", "b"] {
            cli(d, &["run", "-c", &format!("{tag}.yml"), "--out", tag], true);
        }
        for f in [
            "model/model.prm",
            "model/feature_importance.tsv.zst",
            "cv/prediction_cv.tsv.zst",
            "prediction/prediction.tsv.zst",
        ] {
            assert_eq!(
                fs::read(d.join("a").join(f)).unwrap(),
                fs::read(d.join("b").join(f)).unwrap()
            );
        }
        assert!(!d.join("a/figures").exists());
        let lookup = read(d, "b/model/orthogroup_names.tsv");
        assert!(lookup.contains(&format!("ATP & Mg <bound> ({id})")) && !lookup.contains("Unused"));
        let chart = "condition_01/model/feature_importance_top.svg";
        let svg = read(&d.join("b/figures"), chart);
        assert!(
            svg.contains("#513E80") && svg.contains(&format!("ATP &amp; Mg &lt;bound&gt; ({id})"))
        );
        let cv = read(
            d,
            "b/figures/condition_01/cv/species_probability_by_trait.svg",
        );
        assert!(cv.contains("#1A3F7B") && cv.contains("#D05566"));
        fs::rename(d.join("names.tsv"), d.join("moved.tsv")).unwrap();
        cli(d, &["plot", "b", "--out", "again"], true);
        assert_eq!(svg, read(&d.join("again"), chart));
        fs::write(
            d.join("theme.yml"),
            "figures: {colors: {accent: '#7D4123'}}\n",
        )
        .unwrap();
        cli(
            d,
            &["plot", "b", "--config", "theme.yml", "--out", "recolor"],
            true,
        );
        assert_eq!(
            svg.replace("#513E80", "#7D4123"),
            read(&d.join("recolor"), chart)
        );
        assert_eq!(
            cv,
            read(
                &d.join("recolor"),
                "condition_01/cv/species_probability_by_trait.svg"
            )
        );
        cli(d, &["inspect", "b", "--verify"], true);
        assert!(read(d, "b/artifacts.tsv").contains(chart));
    }
}

#[test]
fn invalid_colors_and_duplicate_ids_are_rejected() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let y = fixture(d, "expression", HOLDOUT);
    for bad in ["'#AABB'", "'blue'", "'url(#b)'", "'#QQQQQQ'"] {
        fs::write(
            d.join("a.yml"),
            format!("{y}figures: {{colors: {{trait_0: {bad}}}}}\n"),
        )
        .unwrap();
        assert!(cli(d, &["config", "-c", "a.yml"], false).contains("trait_0"));
    }
    fs::write(d.join("a.yml"), format!("{y}orthogroup_names: dup.tsv\n")).unwrap();
    fs::write(
        d.join("dup.tsv"),
        "orthogroup\torthodb_name\nup\tA\nup\tB\n",
    )
    .unwrap();
    assert!(
        cli(d, &["run", "-c", "a.yml", "--out", "rejected"], false)
            .contains("duplicate orthogroup")
    );
    assert!(!d.join("rejected/cv").exists());
}

#[test]
fn evidence_uses_the_matching_training_fold_and_replots_without_inputs() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let config = fixture(d, mode, "{strategy: plan, path: plan.tsv}");
        // Flip validation-only labels. Both folds now make errors on group 03.
        let meta = read(d, "meta.tsv")
            .replace("e\t0", "e\t1")
            .replace("f\t1", "f\t0");
        fs::write(d.join("meta.tsv"), meta).unwrap();
        fs::write(d.join("run.yml"), config).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "new"], true);
        let root = d.join("new");
        let samples = records(&root, "figures/evidence");
        let cv = records(&root, "cv/prediction_cv");
        let ranges = records(&root, "cv/reference_distribution");
        assert!(!ranges.is_empty());
        for q in &ranges {
            // A single training negative in each fold. Validation samples
            // (including the reversed labels) cannot widen its distribution.
            for name in ["q25_0", "median_0", "q75_0"] {
                close(number(q, name), 0.);
            }
        }
        let errors: Vec<_> = cv
            .iter()
            .filter(|r| r["true_label"] != r["pred_label_fixed_threshold"])
            .collect();
        assert!(!errors.is_empty());
        assert_eq!(
            errors.len(),
            samples.iter().filter(|r| r["stage"] == "cv").count()
        );
        if mode == "amino_acid" {
            let profiles = records(&root, "cv/reference_sites");
            assert!(!profiles.is_empty());
            for site in &profiles {
                // Both folds train on a single pair. Neither includes the flipped labels.
                assert_eq!(site["n_0"], "1");
                assert_eq!(site["n_1"], "1");
                assert!(errors.iter().any(|r| r["sample_id"] == site["sample_id"]));
                if site["position_1based"] == "1" {
                    assert_eq!(site["frequency_0"], r#"{"A":1.0}"#);
                    assert_eq!(site["frequency_1"], r#"{"C":1.0}"#);
                }
            }
            let final_sites = records(&root, "prediction/prediction_reference_sites");
            assert!(final_sites.iter().any(|r| r["sample_id"] == "h"));
            // The final fit uses the union of training groups 01 and 02 only.
            assert!(
                final_sites
                    .iter()
                    .all(|r| r["n_0"] == "2" && r["n_1"] == "2")
            );
        }
        let terms = records(&root, "cv/reference_og");
        let mut shown = 0;
        for r in errors {
            let item = samples
                .iter()
                .find(|s| s["stage"] == "cv" && same(r, s, &["condition", "sample_id", "fold_id"]))
                .unwrap();
            let svg = read(&root.join("figures"), &item["path"]);
            let expected = terms
                .iter()
                .filter(|t| {
                    same(r, t, &["condition", "fold_id", "sample_id"]) && number(t, "rank") <= 5.
                })
                .count();
            assert_eq!(svg.matches(r#"class="og""#).count(), expected);
            let class = if mode == "expression" {
                "training-expression"
            } else {
                "residue-profile"
            };
            assert_eq!(
                svg.contains(&format!("class=\"{class}\"")),
                expected > 0,
                "{mode} {item:?}"
            );
            if expected > 0 {
                assert!(svg.contains("Cumulative log odds") && svg.contains("Other OGs"));
                assert!(svg.contains(" · Raw = ") && svg.contains(" mean = "));
                assert_eq!(svg.contains("log₂(TPM + 1)"), mode == "expression");
                assert_eq!(svg.contains("Residue frequency"), mode == "amino_acid");
                assert!(!svg.contains("at baseline"));
            }
            shown += expected;
            assert!(item["refit_prob_min"].is_empty());
            close(number(r, "prob"), number(item, "prob"));
        }
        assert!(shown > 0);
        let candidate = samples
            .iter()
            .find(|s| s["pool"] == "discovery_inference" && s["sample_id"] == "h")
            .unwrap();
        let class = if mode == "expression" {
            "training-expression"
        } else {
            "residue-profile"
        };
        assert!(
            read(&root.join("figures"), &candidate["path"]).contains(&format!("class=\"{class}\""))
        );
        assert!(!candidate["refit_prob_min"].is_empty());
        let svg = read(&root.join("figures"), &candidate["path"]);
        assert_eq!(svg.matches("class=\"outer-probability\"").count(), 2);
        assert!(svg.contains("Held-out fold"));
        assert_eq!(svg.matches(">Final<").count(), 1);
        assert!(!svg.contains(">a</text>") && !svg.contains(">b</text>"));
        assert!(!svg.contains("Outer CV") && !svg.contains("≥ 0.5 in"));
        assert!(!svg.contains("Block-removal range") && !svg.contains("at trait 0 baseline"));
        let doc = roxmltree::Document::parse(&svg).unwrap();
        let colors: Vec<_> = doc
            .descendants()
            .filter(|n| n.attribute("class") == Some("outer-probability"))
            .map(|n| {
                n.children()
                    .find(|n| n.has_tag_name("circle"))
                    .unwrap()
                    .attribute("fill")
                    .unwrap()
            })
            .collect();
        assert_eq!(colors.len(), 2);
        assert!(colors.iter().all(|&c| c == colors[0] && c != "#FFFFFF"));
        let diamond = doc
            .descendants()
            .find(|n| n.has_tag_name("polygon"))
            .unwrap();
        assert_eq!(diamond.attribute("fill"), Some(colors[0]));
        let rows = records(&root, "cv/target_predictions_by_fold");
        for row in rows
            .iter()
            .filter(|r| same(r, candidate, &["condition", "sample_id"]))
        {
            assert!(svg.contains(&format!("{} · {:.6}", row["fold_id"], number(row, "prob"))));
        }
        assert!(
            root.join("figures/condition_01/cv/cv_contribution_by_group_heatmap.svg")
                .exists()
        );
        fs::rename(d.join("meta.tsv"), d.join("saved.tsv")).unwrap();
        cli(d, &["plot", "new", "--out", "redrawn"], true);
        assert_eq!(
            read(&root, "figures/evidence.tsv"),
            read(d, "redrawn/evidence.tsv")
        );
        for s in &samples {
            let f = &s["path"];
            assert_eq!(read(&root.join("figures"), f), read(&d.join("redrawn"), f));
        }
    }
}

#[test]
fn phylogeny_is_independent_and_reusable_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let base = fixture(d, mode, HOLDOUT);
        fs::write(d.join("base.yml"), &base).unwrap();
        fs::write(d.join("tree.nwk"), "(((a,c),(e,g,h)),(b,d,f));").unwrap();
        let options = "phylogeny: {tree_path: tree.nwk, model: ARD, root_prior: empirical, branch_length_mode: unit}";
        fs::write(d.join("tree.yml"), format!("{base}\n{options}\n")).unwrap();
        cli(d, &["run", "-c", "base.yml", "--out", "base"], true);
        cli(d, &["run", "-c", "tree.yml", "--out", "out"], true);
        for path in [
            "model/model.prm",
            "prediction/prediction.tsv",
            "cv/prediction_cv.tsv",
        ] {
            assert_eq!(
                fs::read(d.join("out").join(path)).unwrap(),
                fs::read(d.join("base").join(path)).unwrap()
            );
        }
        let r = d.join("out");
        cli(d, &["inspect", "out", "--verify"], true);
        assert!(read(&r, "resolved_config.yml").contains("branch_length_mode: unit"));
        let m = &records(&r, "phylogeny/model")[0];
        close(number(m, "root_p_1"), 3. / 7.);
        assert_eq!(m["observed_0"], "4");
        let c = records(&r, "phylogeny/phylogenetic_comparison");
        assert_eq!(c.len(), 2);
        assert!(
            c.iter()
                .all(|r| r["sample_id"] == "h" && r["status"] == "ok")
        );
        assert_eq!(c[0]["phylo_prob"], c[1]["phylo_prob"]);
        let tips = records(&r, "phylogeny/tree_prediction");
        assert_eq!(tips.len(), 16);
        let tip = |name: &str| {
            tips.iter()
                .find(|v| v["condition"] == "All" && v["sample_id"] == name)
                .unwrap()
        };
        assert_eq!(tip("a")["prob"], "");
        assert_eq!(tip("e")["source"], "cv");
        assert_eq!(tip("e")["n_predictions"], "1");
        assert_eq!(tip("e")["phylo_prob"], "");
        assert_eq!(tip("g")["source"], "external_test");
        assert_eq!(tip("h")["source"], "discovery_inference");
        assert_eq!(tip("h")["phylo_prob"], c[0]["phylo_prob"]);
        assert!(!tip("h")["refit_prob_min"].is_empty());
        let features = records(&r, "model/tree_features");
        assert!(!features.is_empty());
        let tree = "condition_01/phylogeny/tree_prediction.svg";
        let svg = read(&r.join("figures"), tree);
        assert!(svg.contains("Block-removal range"));
        if mode == "expression" {
            assert!(svg.contains("TPM"));
            for row in &features {
                let high = "aceg".contains(&row["sample_id"]) == (row["orthogroup"] == "up");
                close(number(row, "tpm"), if high { 10. } else { 1. });
            }
        } else {
            assert!(svg.contains("site 1"));
            for row in &features {
                assert_eq!(row["position_1based"], "1");
                assert_eq!(
                    row["residue"],
                    if "aceg".contains(&row["sample_id"]) {
                        "A"
                    } else {
                        "C"
                    }
                );
            }
        }
        cli(d, &["plot", "out", "--out", "redraw"], true);
        assert_eq!(read(&d.join("redraw"), tree), svg);
        let svg = "condition_01/phylogeny/model_vs_phylogenetic_probability.svg";
        assert_eq!(read(&r.join("figures"), svg), read(&d.join("redraw"), svg));

        let inputs = if mode == "expression" {
            "metadata: {path: meta.tsv, sample_id_col: species}\northogroup_tpm: {path: tpm.tsv, sample_id_col: species, orthogroup_col: og, value_col: tpm}"
        } else {
            "dataset:\n  metadata: {path: meta.tsv, sample_id_col: species}\n  amino_acid: {alignment_dir: ., aggregation: aa_frequency}"
        };
        let target = format!(
            "feature_mode: {mode}\nruntime: {{execution_stage: predict}}\n{inputs}\n{options}\n"
        );
        fs::write(d.join("target.yml"), &target).unwrap();
        cli(
            d,
            &[
                "predict",
                "-c",
                "target.yml",
                "--model",
                "out/model/model.prm",
                "--out",
                "pred",
            ],
            true,
        );
        for key in ["phylogeny/asr", "phylogeny/phylogenetic_comparison"] {
            assert_eq!(
                cli(d, &["inspect", "pred", "--verify", "--table", key], true),
                read(&r, &format!("{key}.tsv"))
            );
        }
        let target_features = cli(
            d,
            &["inspect", "pred", "--table", "prediction/tree_features"],
            true,
        );
        let mut from_prediction = target_features.lines().collect::<Vec<_>>();
        let fitted = read(&r, "model/tree_features.tsv");
        let mut from_fit = fitted.lines().collect::<Vec<_>>();
        from_fit.sort();
        from_prediction.sort();
        assert_eq!(from_prediction, from_fit);
        fs::write(d.join("bad.tsv"), "leaf_name\tstate\na\t1\n").unwrap();
        fs::write(
            d.join("bad.yml"),
            target.replace("tree_path:", "reference_traits: bad.tsv, tree_path:"),
        )
        .unwrap();
        let err = cli(
            d,
            &[
                "predict",
                "-c",
                "bad.yml",
                "--model",
                "out/model/model.prm",
                "--out",
                "conflict",
            ],
            false,
        );
        assert!(err.contains("conflicting reference states"), "{err}");
    }
}

#[test]
fn standalone_asr_excludes_observations_and_marks_missing_tips() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    fs::write(
        d.join("traits.tsv"),
        "leaf_name\tstate\tscientific_name\tspecies_id\na\t0\t\t\nb\t1\t\t\nc\tNA\tMagnolia denudata\tother\nd\t1\t\t\n",
    )
    .unwrap();
    fs::write(d.join("tree.nwk"), "(a:0,b:1,c:0)root;").unwrap();
    fs::create_dir_all(d.join("run/prediction")).unwrap();
    fs::write(d.join("run/run_metadata.json"), r#"{"status":"complete"}"#).unwrap();
    fs::write(
        d.join("run/prediction/targets.tsv"),
        "sample_id\ttrue_label\ne\t0\n",
    )
    .unwrap();
    fs::write(
        d.join("run/prediction/prediction.tsv"),
        "condition\tsample_id\tprob\nx\ta\t0.88\nx\tc\t0.5\nx\td\t0.8\nx\te\t0.5\nx\tf\t0.99\n",
    )
    .unwrap();
    cli(
        d,
        &[
            "asr",
            "--tree",
            "tree.nwk",
            "--traits",
            "traits.tsv",
            "--run",
            "run",
            "--out",
            "out",
        ],
        true,
    );
    let r = d.join("out");
    let m = &records(&r, "phylogeny/model")[0];
    assert_eq!(m["model"], "ER");
    assert_eq!(m["unmatched_references"], "1");
    let c = records(&r, "phylogeny/phylogenetic_comparison");
    assert_eq!(c.len(), 2);
    assert_eq!(c[1]["status"], "missing_from_tree");
    assert_eq!(c[1]["phylo_prob"], "");
    assert_eq!(c[1]["positive_candidate"], "");
    cli(
        d,
        &[
            "asr",
            "--tree",
            "out/phylogeny/annotated_tree.nhx",
            "--traits",
            "out/phylogeny/traits.tsv",
            "--out",
            "annotated",
        ],
        true,
    );
    assert_eq!(
        read(&r, "phylogeny/asr.tsv"),
        read(d, "annotated/phylogeny/asr.tsv")
    );
    let hits = records(&r, "phylogeny/phylogenetic_positive_candidates");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["sample_id"], "c");
    assert!(
        r.join("figures/condition_01/phylogeny/phylogenetic_positive_candidates.svg")
            .is_file()
    );
    let path = "condition_01/phylogeny/phylogenetic_positive_candidates_scatter.svg";
    let svg = read(&r.join("figures"), path);
    assert_eq!(svg.matches(r#"class="candidate-name""#).count(), 1);
    assert!(svg.contains(r#"font-style="italic">Magnolia denudata</tspan>"#));
    fs::rename(d.join("traits.tsv"), d.join("before.tsv")).unwrap();
    cli(d, &["plot", "out", "--out", "redrawn"], true);
    assert_eq!(svg, read(&d.join("redrawn"), path));
}

#[test]
fn candidate_scatter_labels_all_runs_and_keeps_overlapping_points_in_place() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    fs::create_dir_all(d.join("source/phylogeny")).unwrap();
    fs::write(
        d.join("source/asr_metadata.json"),
        r#"{"status":"complete"}"#,
    )
    .unwrap();
    let mut rows = String::from("condition\tsample_id\tprob\tphylo_prob\tpositive_candidate\n");
    for i in 1..=24 {
        rows.push_str(&format!("A\tOryza_sativa_SRR{i}\t1\t0\ttrue\n"));
    }
    rows.push_str("A\tQ&X\t0.5\t0.49\ttrue\nA\tabc\t0.5\t0.5\tfalse\nB\txyz\t0.1\t0.2\tfalse\n");
    fs::write(d.join("source/phylogeny/phylogenetic_comparison.tsv"), rows).unwrap();
    cli(d, &["plot", "source", "--out", "plots"], true);
    let path = "phylogeny/phylogenetic_positive_candidates_scatter.svg";
    assert!(!d.join("plots/condition_02").join(path).exists());
    let plot = d.join("plots/condition_01");
    let svg = read(&plot, path);
    let doc = roxmltree::Document::parse(&svg).unwrap();
    let ys: Vec<_> = doc
        .descendants()
        .filter(|n| n.attribute("class") == Some("candidate-name"))
        .map(|n| n.attribute("y").unwrap().parse::<f64>().unwrap())
        .collect();
    assert_eq!(ys.len(), 25);
    assert!(ys.windows(2).all(|w| w[1] - w[0] >= 10.));
    assert_eq!(svg.matches(r#"class="candidate-point""#).count(), 25);
    assert_eq!(svg.matches("Oryza sativa").count(), 24);
    let coords: Vec<_> = doc
        .descendants()
        .filter(|n| n.has_tag_name("circle"))
        .map(|n| (n.attribute("cx"), n.attribute("cy")))
        .collect();
    assert_eq!(coords.len(), 25);
    for (name, &(cx, _)) in doc
        .descendants()
        .filter(|n| n.attribute("class") == Some("candidate-name"))
        .zip(&coords)
    {
        let offset = name.attribute("x").unwrap().parse::<f64>().unwrap()
            - cx.unwrap().parse::<f64>().unwrap();
        assert!((3.0..=7.0).contains(&offset));
    }
    assert!(coords[..24].iter().all(|v| v == &coords[0]));
    for i in 1..=24 {
        assert!(svg.contains(&format!(">SRR{i}</tspan>")));
    }
    assert!(svg.contains(">Q&amp;X</text>") && !svg.contains("abc"));
    let ranked = read(&plot, "phylogeny/phylogenetic_positive_candidates.svg");
    assert_eq!(ranked.matches("Oryza_sativa_SRR").count(), 20);
}

#[test]
fn tree_replay_selects_exact_descendants_without_new_estimates() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    fs::write(d.join("t.nwk"), "((a:0,b:1,'c&d':2)N:3,(e:1,f:2):4);").unwrap();
    fs::write(d.join("states.tsv"), "leaf_name\tstate\na\t0\nb\t1\nf\t1\n").unwrap();
    fs::create_dir_all(d.join("source/cv")).unwrap();
    fs::write(
        d.join("source/run_metadata.json"),
        r#"{"status":"complete"}"#,
    )
    .unwrap();
    fs::write(
        d.join("source/cv/prediction_cv.tsv"),
        "condition\tsample_id\ttrue_label\tgroup_id\tprob\nA\ta\t0\tG\t0.1\nA\ta\t0\tG\t0.5\n",
    )
    .unwrap();
    cli(
        d,
        &[
            "asr",
            "--tree",
            "t.nwk",
            "--traits",
            "states.tsv",
            "--run",
            "source",
            "--out",
            "tree",
        ],
        true,
    );
    let tracks = records(&d.join("tree"), "phylogeny/tree_prediction");
    assert_eq!(tracks.len(), 5);
    assert_eq!(tracks[0]["n_predictions"], "2");
    close(number(&tracks[0], "prob"), 0.3);
    fs::rename(d.join("source"), d.join("moved")).unwrap();
    fs::rename(d.join("t.nwk"), d.join("moved.nwk")).unwrap();
    fs::write(d.join("clades.yml"),"figures:\n  tree:\n    clades:\n      - {name: one, branch_id: 1}\n      - {name: two, tips: [b, a]}\n").unwrap();
    cli(
        d,
        &["plot", "tree", "-c", "clades.yml", "--out", "new"],
        true,
    );
    let folder = d.join("new/condition_01/phylogeny");
    let one = read(&folder, "01_one/tree_prediction.svg");
    let two = read(&folder, "02_two/tree_prediction.svg");
    assert_eq!(
        one.split_once("</title>").unwrap().1,
        two.split_once("</title>").unwrap().1
    );
    assert!(one.contains(">c&amp;d</text>"));
    assert!(!one.contains(">e</text>"));
    assert!(!one.contains(">f</text>"));
    assert_eq!(one.matches("data-branch-id=").count(), 4);
    for bad in [
        "tips: [a, absent]",
        "branch_id: 999",
        "tips: [a, a]",
        "tips: [a, b], branch_id: 1",
    ] {
        fs::write(
            d.join("bad.yml"),
            format!("figures:\n  tree:\n    clades: [{{name: test, {bad}}}]\n"),
        )
        .unwrap();
        cli(d, &["plot", "tree", "-c", "bad.yml", "--out", "bad"], false);
        assert!(!d.join("bad").exists());
    }
}

#[test]
fn tree_distinguishes_measured_zero_missing_and_mixtures() {
    for mode in MODES {
        let temp = tempdir().unwrap();
        let d = temp.path();
        let base = fixture(d, mode, HOLDOUT);
        if mode == "expression" {
            let tpm = read(d, "tpm.tsv")
                .replace("h\tup\t1\n", "")
                .replace("h\tdown\t10", "h\tdown\t0");
            fs::write(d.join("tpm.tsv"), tpm).unwrap();
        } else {
            let fa = read(d, "og.fa").replace(">h\nCK", ">h_1\nCK\n>h_2\nAA");
            fs::write(d.join("og.fa"), fa).unwrap();
        }
        fs::write(d.join("t.nwk"), "((a,b),(c,d),(e,f,g,h));").unwrap();
        fs::write(
            d.join("a.yml"),
            format!("{base}\nphylogeny: {{tree_path: t.nwk, branch_length_mode: unit}}\n"),
        )
        .unwrap();
        cli(d, &["fit", "-c", "a.yml", "--out", "fit"], true);
        let r = d.join("fit");
        let rows = records(&r, "model/tree_features");
        let target: Vec<_> = rows
            .iter()
            .filter(|r| r["sample_id"] == "h" && r["condition"] == "All")
            .collect();
        assert_eq!(target.len(), 2);
        if mode == "expression" {
            for row in target {
                if row["orthogroup"] == "up" {
                    assert_eq!(row["tpm"], "")
                } else {
                    close(number(row, "tpm"), 0.)
                }
            }
        } else {
            for row in target {
                close(number(row, "frequency"), 0.5)
            }
        }
    }
}

#[test]
fn profiles_count_unique_validation_samples_and_replay_from_compressed_tables() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let aa = mode == "amino_acid";
        let mut cfg = fixture(d, mode, "{strategy: plan, path: plan.tsv}")
            .replace("output_compression: none", "output_compression: zstd");
        cfg.push_str("figures: {profile_top_features: 1}\n");
        fs::write(d.join("a.yml"), cfg).unwrap();
        cli(d, &["run", "-c", "a.yml", "--out", "out"], true);
        let r = d.join("out");
        let raw = if aa { "site_residues" } else { "og_expression" };
        for (stage, n) in [("cv", 6), ("model", 4)] {
            let bytes =
                zstd::decode_all(fs::File::open(r.join(format!("{stage}/{raw}.tsv.zst"))).unwrap())
                    .unwrap();
            let rows: Vec<Row> = csv::ReaderBuilder::new()
                .delimiter(b'\t')
                .from_reader(bytes.as_slice())
                .deserialize()
                .map(Result::unwrap)
                .collect();
            for condition in ["All", "Pair"] {
                let subset = rows
                    .iter()
                    .filter(|row| row["condition"] == condition)
                    .collect::<Vec<_>>();
                assert_eq!(subset.len(), n);
                for row in subset {
                    assert_eq!(row["rank"], "1");
                    assert!(!"gh".contains(&row["sample_id"]));
                    assert!(stage == "cv" || row["group_id"] != "03");
                }
            }
        }
        fs::rename(d.join("meta.tsv"), d.join("old.tsv")).unwrap();
        fs::rename(
            d.join(if aa { "og.fa" } else { "tpm.tsv" }),
            d.join("old.data"),
        )
        .unwrap();
        cli(d, &["plot", "out", "--out", "plots"], true);
        for stage in ["cv", "model"] {
            let kinds = if aa {
                [
                    "site_residue_by_group_trait",
                    "site_residue_by_group_trait_heatmap",
                    "alignment_site_importance",
                ]
            } else {
                [
                    "og_expression_by_group_trait",
                    "og_expression_by_group_trait_heatmap",
                    "og_expression_by_group_trait_contrast_heatmap",
                ]
            };
            for kind in kinds {
                let file = format!("condition_01/{stage}/{kind}.svg");
                assert_eq!(
                    read(&r.join("figures"), &file),
                    read(&d.join("plots"), &file)
                );
            }
        }
    }
}

#[test]
fn profiles_use_recorded_zero_and_do_not_impute_a_missing_contrast() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let cfg = fixture(d, "expression", &HOLDOUT.replace("['03']", "['03','04']"));
    fs::write(
        d.join("a.yml"),
        format!("{cfg}\nfigures: {{enabled: false}}\n"),
    )
    .unwrap();
    fs::write(
        d.join("meta.tsv"),
        read(d, "meta.tsv") + "i\t0\t04\t\nj\t0\t03\t\n",
    )
    .unwrap();
    fs::write(
        d.join("tpm.tsv"),
        read(d, "tpm.tsv")
            .replace("e\tup\t10", "e\tup\t0")
            .replace("f\tdown\t10\n", "")
            .replace("f\tup\t1", "f\tup\t3")
            + "i\tup\t4\ni\tdown\t2\nj\tup\t15\nj\tdown\t5\n",
    )
    .unwrap();
    cli(d, &["run", "-c", "a.yml", "--out", "out"], true);
    let r = d.join("out");
    assert!(!r.join("figures").exists());
    let rows = records(&r, "cv/og_expression_group_trait");
    let cell = |og: &str, g: &str, t: &str| {
        rows.iter()
            .find(|r| {
                r["condition"] == "All"
                    && r["orthogroup"] == og
                    && r["group_id"] == g
                    && r["trait_state"] == t
            })
            .unwrap()
    };
    let up = cell("up", "03", "0");
    assert_eq!(up["n_zero"], "1");
    close(number(up, "median_tpm"), 7.5);
    close(number(up, "median_log2_tpm_plus1"), 2.);
    assert_eq!(cell("down", "03", "1")["n_missing"], "1");
    assert_eq!(cell("up", "04", "1")["n_total"], "0");
    for row in records(&r, "cv/og_expression_group_contrast") {
        let delta = &row["delta_median_log2_tpm_plus1"];
        if row["group_id"] == "03" && row["orthogroup"] == "up" {
            close(delta.parse().unwrap(), 0.);
        } else {
            assert!(delta.is_empty())
        }
    }
    cli(d, &["plot", "out", "--out", "plots"], true);
    assert!(
        read(
            d,
            "plots/condition_01/cv/og_expression_by_group_trait_contrast_heatmap.svg"
        )
        .contains("missing")
    );
}

#[test]
fn profiles_average_residues_within_sample_first_and_keep_filtered_columns() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let cfg = fixture(d, "amino_acid", HOLDOUT).replace(
        "aggregation: aa_frequency",
        "aggregation: tpm_weighted_frequency, sequence_tpm_path: weights.tsv",
    );
    fs::write(d.join("a.yml"), &cfg).unwrap();
    fs::write(
        d.join("meta.tsv"),
        read(d, "meta.tsv") + "i\t0\t03\t\nj\t0\t03\t\n",
    )
    .unwrap();
    fs::write(d.join("og.fa"),">a\nMAW\n>b\nMCW\n>c\nMAW\n>d\nMCW\n>e_1\nMAW\n>e_2\nMCW\n>f\nMCW\n>g\nMAW\n>h\nMCW\n>i\nMAW\n>j\nM-W\n").unwrap();
    let mut weights = String::from("species\tsequence_id\ttpm\ne\te_1\t3\ne\te_2\t1\n");
    for id in "abcdfghij".chars() {
        weights.push_str(&format!("{id}\t{id}\t1\n"));
    }
    fs::write(d.join("weights.tsv"), weights).unwrap();
    cli(d, &["run", "-c", "a.yml", "--out", "out"], true);
    let r = d.join("out");
    let rows = records(&r, "cv/residue_group_trait");
    for residue in ["A", "C"] {
        let row = rows
            .iter()
            .find(|r| r["residue"] == residue && r["condition"] == "All" && r["trait_state"] == "0")
            .unwrap();
        assert_eq!((&row["n_total"][..], &row["n_observed"][..]), ("3", "2"));
        close(
            number(row, "mean_frequency"),
            if residue == "A" { 0.875 } else { 0.125 },
        );
    }
    let sites = records(&r, "cv/alignment_importance");
    assert_eq!(sites.len(), 6);
    for row in sites {
        let peak = row["position_1based"] == "2";
        assert_eq!(row["peak"], peak.to_string());
        assert_eq!(row["retained_models"], if peak { "1" } else { "0" });
        close(number(&row, "importance"), if peak { 1. } else { 0. });
    }
    fs::write(
        d.join("off.yml"),
        format!("{cfg}\nfigures: {{profile_top_features: 0}}\n"),
    )
    .unwrap();
    cli(d, &["run", "-c", "off.yml", "--out", "off"], true);
    assert!(!d.join("off/cv/alignment_importance.tsv").exists());
    assert_eq!(
        read(d, "off/cv/prediction_cv.tsv"),
        read(&r, "cv/prediction_cv.tsv")
    );
    assert_eq!(
        fs::read(d.join("off/model/model.prm")).unwrap(),
        fs::read(r.join("model/model.prm")).unwrap()
    );
}

#[test]
fn go_and_cell_type_panels_survive_offline_replot_in_both_modes() {
    use std::io::Write;
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let mut cfg = fixture(d, mode, HOLDOUT)
            .replace("output_compression: none", "output_compression: zstd");
        let (a, b) = if mode == "amino_acid" {
            fs::write(
                d.join("other.fa"),
                ">a\nA\n>b\nA\n>c\nC\n>d\nA\n>e\nC\n>f\nC\n>g\nC\n>h\nA\n",
            )
            .unwrap();
            cfg.push_str("write_feature_reports: false\n");
            ("og", "other")
        } else {
            ("up", "down")
        };
        let refs = d.join("refs");
        fs::create_dir_all(refs.join("go")).unwrap();
        fs::create_dir_all(refs.join("orthodb")).unwrap();
        let mut obo = String::from("data-version: releases/2026-12-14\n");
        for (id, ns, name) in [
            ("0008150", "biological_process", "root"),
            ("0003674", "molecular_function", "root"),
            ("0005575", "cellular_component", "root"),
            ("0000001", "biological_process", "A & B"),
            ("0000002", "molecular_function", "C"),
        ] {
            obo.push_str(&format!(
                "[Term]\nid: GO:{id}\nnamespace: {ns}\nname: {name}\n"
            ))
        }
        fs::write(refs.join("go/go-basic.2026-12-14.obo"), obo).unwrap();
        let mut gz = flate2::write::GzEncoder::new(
            fs::File::create(refs.join("orthodb/odb12v2_OG_xrefs.tab.gz")).unwrap(),
            flate2::Compression::fast(),
        );
        writeln!(gz, "{a}\tBP\tGO:0000001\t8\n{b}\tMF\tGO:0000002\t2").unwrap();
        gz.finish().unwrap();
        fs::write(
            d.join("cpm.tsv"),
            format!("orthogroup\tcell_type\tcpm\n{a}\tX\t12\n{a}\tY\t4\n{b}\tX\t5\n{b}\tY\t8\n"),
        )
        .unwrap();
        cfg.push_str("final_fit:\n  enrichment:\n    n_draws: 99\n    cell_type_cpm: cpm.tsv\n    go: {orthodb_release: v12.2, ontology_release: '2026-12-14', cache_dir: refs}\n");
        if mode == "expression" {
            cfg.push_str("    coefficient_groups: [all, positive, negative]\n");
        }
        fs::write(d.join("run.yml"), cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
        cli(d, &["inspect", "run", "--verify"], true);
        let run = d.join("run");
        let meta = read(&run, "model/go_metadata.json");
        assert_eq!(meta.contains("coefficient group"), mode == "expression");
        for role in ["orthodb_xrefs", "go_ontology"] {
            assert_eq!(
                records(&run, "inputs")
                    .iter()
                    .find(|r| r["role"] == role)
                    .unwrap()["sha256"]
                    .len(),
                64
            );
        }
        let tests = cli(d, &["inspect", "run", "--table", "model/enrichment"], true);
        assert!(tests.contains("GO:0000001\tA & B"));
        assert!(!run.join("cv/go_metadata.json").exists());
        fs::rename(&refs, d.join("offline")).unwrap();
        fs::rename(d.join("cpm.tsv"), d.join("old.tsv")).unwrap();
        cli(d, &["plot", "run", "--out", "rerender"], true);
        let entries = records(&run.join("figures"), "index");
        for (group, kind) in [
            ("go", "enrichment"),
            ("go", "functional_annotation_heatmap"),
            ("go", "enrichment_contribution_heatmap"),
            ("cell_type", "cell_type_expression_heatmap"),
            ("cell_type", "cell_type_profile_heatmap"),
            ("cell_type", "enrichment_contribution_heatmap"),
        ] {
            let f = &entries
                .iter()
                .find(|r| r["collection"] == group && r["path"].ends_with(&format!("/{kind}.svg")))
                .unwrap()["path"];
            let svg = read(&run.join("figures"), f);
            if group == "go" {
                assert!(svg.contains("A &amp; B"));
            }
            assert_eq!(svg, read(&d.join("rerender"), f));
        }
    }
}

#[test]
fn enrichment_scope_replay_roundtrip_and_checksums() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let mut cfg = fixture(d, mode, "{strategy: plan, path: plan.tsv}")
            .replace("output_compression: none", "output_compression: zstd");
        let (a, b, old) = if mode == "amino_acid" {
            fs::write(
                d.join("other.fa"),
                ">a\nA\n>b\nC\n>c\nC\n>d\nA\n>e\nC\n>f\nC\n>g\nC\n>h\nA\n",
            )
            .unwrap();
            cfg.push_str("write_feature_reports: false\n");
            ("og", "other", "og.fa")
        } else {
            ("up", "down", "tpm.tsv")
        };
        fs::write(
            d.join("ann.tsv"),
            format!("orthogroup\tcollection\tterm\n{a}\ttest\tT\n{b}\ttest\tU\n"),
        )
        .unwrap();
        let settings =
            "enrichment: {scope: both, annotations: ann.tsv, n_draws: {cv: 99, final: 199}}\n";
        cfg.push_str(settings);
        fs::write(d.join("run.yml"), &cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
        let key = if mode == "expression" {
            "feature_importance_cv"
        } else {
            "site_scores"
        };
        let scores = d.join(format!("run/cv/{key}.tsv.zst"));
        assert!(scores.is_file());
        fs::rename(d.join(old), d.join("moved")).unwrap();
        fs::rename(d.join("meta.tsv"), d.join("old_meta")).unwrap();
        fs::rename(d.join("run/model/model.prm"), d.join("backup.prm")).unwrap();
        fs::write(
            d.join("test.yml"),
            format!("output_compression: none\nthreads: 1\n{settings}"),
        )
        .unwrap();
        cli(
            d,
            &["enrich", "run", "-c", "test.yml", "--out", "replayed"],
            true,
        );
        cli(d, &["inspect", "replayed", "--verify"], true);
        for f in [
            "model/enrichment",
            "model/feature_annotation",
            "cv/enrichment_by_fold",
            "cv/enrichment_stability",
            "cv/plan",
            "cv/enrichment_background",
        ] {
            assert_eq!(
                String::from_utf8(
                    zstd::stream::decode_all(
                        fs::File::open(d.join(format!("run/{f}.tsv.zst"))).unwrap()
                    )
                    .unwrap()
                )
                .unwrap(),
                read(d, &format!("replayed/{f}.tsv"))
            );
        }
        let summary = records(d, "replayed/cv/enrichment_stability");
        let folds = records(d, "replayed/cv/enrichment_by_fold");
        let fitted = records(d, "replayed/model/enrichment");
        assert!(!fitted.is_empty() && fitted.iter().all(|r| r["n_draws"] == "199"));
        assert!(!folds.is_empty() && folds.iter().all(|r| r["n_draws"] == "99"));
        assert!(!summary.is_empty());
        for r in summary {
            assert_eq!(r["n_folds"], "2");
            let selected: Vec<_> = folds
                .iter()
                .filter(|s| same(&r, s, &["condition", "collection", "term"]))
                .collect();
            assert_eq!(r["n_tested"], selected.len().to_string());
            assert_eq!(
                r["n_significant"],
                selected
                    .iter()
                    .filter(|s| number(s, "p_adjusted") < 0.05)
                    .count()
                    .to_string()
            );
            if selected.len() == 2 {
                close(
                    number(&r, "ratio_median"),
                    selected
                        .iter()
                        .map(|s| number(s, "enrichment_ratio"))
                        .sum::<f64>()
                        / 2.,
                );
            }
        }
        fs::write(
            d.join("cv.yml"),
            "enrichment: {scope: cv, annotations: ann.tsv, method: hypergeometric}\n",
        )
        .unwrap();
        cli(
            d,
            &["enrich", "run", "-c", "cv.yml", "--out", "cvonly"],
            true,
        );
        assert!(!d.join("cvonly/model").exists());
        assert!(
            cli(
                d,
                &["inspect", "cvonly", "--table", "cv/enrichment_by_fold"],
                true
            )
            .contains("hypergeometric")
        );
        fs::write(
            d.join("bad.yml"),
            "enrichment: {scope: cv, annotations: ann.tsv, n_draw: 10}\n",
        )
        .unwrap();
        assert!(
            cli(
                d,
                &["enrich", "run", "-c", "bad.yml", "--out", "bad"],
                false
            )
            .contains("n_draw")
        );
        fs::rename(d.join("ann.tsv"), d.join("no_annotations")).unwrap();
        cli(d, &["plot", "replayed", "--out", "figs"], true);
        let svg = records(d, "replayed/figures/index")
            .into_iter()
            .find(|r| r["path"].ends_with("/enrichment_stability.svg"))
            .unwrap();
        let path = &svg["path"];
        let s = read(&d.join("figs"), path);
        assert!(s.contains("Outer fold") && s.contains("Final fit") && s.contains("Sig. folds"));
        assert_eq!(s, read(&d.join("replayed/figures"), path));
        assert!(!read(&d.join("cvonly/figures"), path).contains("Final fit"));
        fs::write(&scores, "changed").unwrap();
        assert!(
            cli(
                d,
                &["enrich", "run", "-c", "test.yml", "--out", "changed"],
                false
            )
            .contains("invalid artifact")
        );
    }
}

#[test]
fn structure_full_run_and_replay_use_all_sites_and_select_sources_separately() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let cfg = fixture(d, "amino_acid", HOLDOUT)
        .replace(
            "output_compression: none",
            "output_compression: zstd\nwrite_feature_reports: false",
        )
        .replace(
            "name: All,",
            "name: All, regularization: ridge, feature_weighting: none,",
        );
    let mut msa = String::new();
    for (id, pair) in "abcdefgh"
        .chars()
        .zip(["AA", "CK", "AK", "CK", "AA", "CK", "AA", "CK"])
    {
        msa.push_str(&format!(
            ">{id}\nACDEFGHIKLMNPQRSTVWY{pair}ACDEFGHIKLMNPQRSTVWY\n"
        ));
    }
    fs::write(d.join("og.fa"), msa).unwrap();
    // Both predictions match every column. Only the local scores at the two
    // variable positions favor model Z, the protein-wide average favors A.
    let names = [
        "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO",
        "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
    ];
    for key in ["A", "Z"] {
        let mut pdb = String::new();
        for (j, aa) in names
            .into_iter()
            .chain(["ALA", "ALA"])
            .chain(names)
            .enumerate()
        {
            let n = j + 1;
            let q = if (key == "Z") == matches!(n, 21 | 22) {
                92.
            } else {
                34.
            };
            let x = n as f64;
            pdb += &format!(
                "ATOM  {n:5}  CA  {aa} A{n:4}    {x:8.3}{x:8.3}{x:8.3}  1.00{q:6.2}           C  \n"
            );
        }
        fs::write(d.join(format!("{key}.pdb")), pdb + "END\n").unwrap();
    }
    let mut xml = "<entry>".to_string();
    for pos in [21, 22] {
        xml += &format!(
            r#"<residue><crossRefDb dbSource="UniProt" dbAccessionId="U1" dbResNum="{pos}"/><crossRefDb dbSource="PDB" dbAccessionId="1xxx" dbChainId="A" dbResNum="{pos}"/></residue>"#
        );
    }
    fs::write(d.join("sifts.xml"), xml + "</entry>").unwrap();
    let catalog = serde_json::json!({"orthodb_release":"v12.2","references":[{
    "orthogroup":"og","accession":"U1","orthodb_gene_ids":["g"],"fragment":false,"membership_verified":true,
    "sequence":"ACDEFGHIKLMNPQRSTVWYAAACDEFGHIKLMNPQRSTVWY","uniprot_json":"U1.json","structures":[
        {"source":"predicted","structure_id":"A","chain":"A","path":"A.pdb"},
        {"source":"experimental","structure_id":"1XXX","chain":"A","path":"A.pdb","sifts":"sifts.xml","method":"X-ray diffraction","resolution":2.5},
        {"source":"predicted","structure_id":"Z","chain":"A","path":"Z.pdb"}
    ]}]});
    fs::write(d.join("catalog.json"), catalog.to_string()).unwrap();
    let marker = |n: usize| serde_json::json!({"value":n,"modifier":"EXACT"});
    // Only 21 and 22 are fitted. The predicted chain also resolves position 20.
    let entry = serde_json::json!({
        "primaryAccession":"U1","sequence":{"value":catalog["references"][0]["sequence"]},
        "organism":{"scientificName":"Example plant","taxonId":123},
        "entryType":"UniProtKB reviewed (Swiss-Prot)",
        "entryAudit":{"entryVersion":9,"sequenceVersion":2},
        "features":[
         {"type":"Active site","location":{"start":marker(20),"end":marker(20)}},
         {"type":"Binding site","location":{"start":marker(21),"end":marker(21)},
          "ligand":{"name":"ATP"},"evidences":[{"evidenceCode":"ECO:0000269","source":"PubMed","id":"123"}]},
         {"type":"Domain","location":{"start":marker(21),"end":marker(22)}},
         {"type":"Binding site","location":{"start":marker(21),"end":marker(21)},"ligand":{"name":"Mg(2+)"}}
        ]
    });
    fs::write(d.join("U1.json"), entry.to_string()).unwrap();
    let structure = "structure: {orthodb_release: v12.2, catalog: catalog.json, offline: true, mafft_backbone: all, top_sites_per_orthogroup: 1}\n";
    let bad = structure.replace("offline: true", "offline: true, focus_min_plddt: 101");
    fs::write(d.join("invalid.yml"), cfg.clone() + &bad).unwrap();
    assert!(
        cli(d, &["run", "-c", "invalid.yml", "--out", "invalid"], false)
            .contains("focus_min_plddt")
    );
    let default = structure.replace(", mafft_backbone: all", "");
    fs::write(d.join("run.yml"), cfg.clone() + &default).unwrap();
    let err = cli(d, &["run", "-c", "run.yml", "--out", "missing"], false);
    assert!(
        err.contains("representative_pair_id") && err.contains("mafft_backbone: training"),
        "{err}"
    );
    assert!(!d.join("missing/model").exists());
    fs::write(d.join("run.yml"), cfg + structure).unwrap();
    cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
    assert!(d.join("run/model/site_scores.tsv.zst").exists());
    let rows = records(d, "run/structures/summary");
    assert_eq!(rows.len(), 4, "{rows:?}");
    for row in &rows {
        assert_eq!(
            row["status"],
            "selected",
            "{row:?} {}",
            read(d, "run/structures/issues.tsv")
        );
        if row["source"] == "predicted" {
            assert_eq!(row["structure_id"], "Z");
            assert_eq!(row["selection_basis"], "weighted_plddt");
            close(number(row, "weighted_plddt"), 92.);
        } else {
            assert_eq!(row["structure_id"], "1XXX");
            assert!(row["weighted_plddt"].is_empty());
        }
        close(number(row, "weighted_coverage"), 1.);
    }
    fs::write(
        d.join("replay.yml"),
        structure.replace("orthogroup: 1", "orthogroup: 2, focus_min_plddt: 0"),
    )
    .unwrap();
    cli(
        d,
        &[
            "annotate-sites",
            "run",
            "-c",
            "replay.yml",
            "--out",
            "replay",
        ],
        true,
    );
    for (root, n) in [("run", 1), ("replay", 2)] {
        cli(d, &["inspect", root, "--verify"], true);
        let sites = records(
            d,
            &format!("{root}/structures/condition_01/og/predicted/sites"),
        );
        assert_eq!(sites.iter().filter(|s| s["displayed"] == "true").count(), n);
        assert_eq!(records(d, &format!("{root}/structures/summary")), rows);
        let scene: serde_json::Value = serde_json::from_str(&read(
            d,
            &format!("{root}/structures/condition_01/og/predicted/scene.json"),
        ))
        .unwrap();
        assert_eq!(
            scene["focus_min_plddt"],
            if root == "run" { 50. } else { 0. }
        );
        let status = records(d, &format!("{root}/structures/annotation_status"));
        assert_eq!(status.len(), 4);
        for record in status {
            assert_eq!(record["status"], "ok");
            assert_eq!(record["organism"], "Example plant");
            assert_eq!(record["taxon_id"], "123");
            assert_eq!(record["entry_type"], "UniProtKB reviewed (Swiss-Prot)");
            assert_eq!(record["entry_version"], "9");
            assert_eq!(record["binding_sites_with_ca"], "1");
            let dir = format!("{root}/structures/condition_01/og/{}", record["source"]);
            let scene: serde_json::Value =
                serde_json::from_str(&read(d, &format!("{dir}/scene.json"))).unwrap();
            let anchors = scene["anchors"].as_array().unwrap();
            let binding = anchors.iter().find(|s| s["binding"] == true).unwrap();
            assert_eq!(binding["position"], 21);
            assert_eq!(binding["auth"], "21");
            assert_eq!(binding["aa"], "A");
            assert_eq!(binding["ligands"], serde_json::json!(["ATP", "Mg(2+)"]));
            if record["source"] == "predicted" {
                assert_eq!(anchors.len(), 2);
                assert_eq!(anchors[0]["position"], 20);
                assert_eq!(anchors[0]["active"], true);
            } else {
                assert_eq!(anchors.len(), 1);
            }
            let features = records(d, &format!("{dir}/reference_features"));
            assert_eq!(features.len(), 4);
            assert_eq!(features[1]["evidence"], "ECO:0000269:PubMed:123");
            assert_eq!(features[1]["ligand"], "ATP");
            let context = records(d, &format!("{dir}/site_context"));
            assert_eq!(context.len(), 2);
            let p = context
                .iter()
                .find(|r| r["uniprot_position"] == "21")
                .unwrap();
            assert_eq!(p["feature_indices"], "2;3;4");
            close(number(p, "binding_ca_distance_angstrom"), 0.);
            let q = context
                .iter()
                .find(|r| r["uniprot_position"] == "22")
                .unwrap();
            assert_eq!(q["features"], "Domain 21-22");
            close(number(q, "binding_ca_distance_angstrom"), 3_f64.sqrt());
            if record["source"] == "predicted" {
                assert_eq!(q["nearest_active_site"], "20");
                close(number(q, "active_ca_distance_angstrom"), 12_f64.sqrt());
            } else {
                assert!(
                    q["nearest_active_site"].is_empty()
                        && q["active_ca_distance_angstrom"].is_empty()
                );
            }
        }
    }
    // Invalid optional annotations leave the underlying selection intact.
    fs::write(
        d.join("U1.json"),
        entry.to_string().replace("ACDEFGHIK", "DCDEFGHIK"),
    )
    .unwrap();
    cli(
        d,
        &[
            "annotate-sites",
            "run",
            "-c",
            "replay.yml",
            "--out",
            "mismatch",
        ],
        true,
    );
    assert_eq!(records(d, "mismatch/structures/summary"), rows);
    assert!(
        records(d, "mismatch/structures/annotation_status")
            .iter()
            .all(|r| r["status"] == "unavailable" && r["detail"].contains("sequence mismatch"))
    );
    assert!(
        !d.join("mismatch/structures/condition_01/og/predicted/site_context.tsv")
            .exists()
    );
    fs::write(
        d.join("off.yml"),
        structure.replace(
            "offline: true",
            "offline: true, functional_annotation: false",
        ),
    )
    .unwrap();
    cli(
        d,
        &["annotate-sites", "run", "-c", "off.yml", "--out", "off"],
        true,
    );
    assert_eq!(records(d, "off/structures/summary"), rows);
    assert!(!d.join("off/structures/annotation_status.tsv").exists());
    for root in ["mismatch", "off"] {
        let scene: serde_json::Value = serde_json::from_str(&read(
            d,
            &format!("{root}/structures/condition_01/og/predicted/scene.json"),
        ))
        .unwrap();
        assert_eq!(scene["anchors"], serde_json::json!([]));
        assert!(!scene["sites"].as_array().unwrap().is_empty());
    }
    fs::write(d.join("og.fa"), ">a\nAA\n").unwrap();
    cli(
        d,
        &[
            "annotate-sites",
            "run",
            "-c",
            "replay.yml",
            "--out",
            "stale",
        ],
        true,
    );
    assert!(read(d, "stale/structures/issues.tsv").contains("alignment changed"));
    assert!(
        records(d, "stale/structures/summary")
            .iter()
            .all(|r| r["status"] == "incomplete")
    );
}

#[test]
fn mafft_backbones_use_only_each_fits_training_members_and_replay_metadata() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let config = fixture(d, "amino_acid", HOLDOUT).replace(
        "output_compression: none",
        "output_compression: zstd\nfigures: {enabled: false}",
    );
    let meta = "species\tstate\tblock\tpair\trepresentative_pair_id\na\t0\t01\t1\t1\nb\t1\t01\t1\t1\nc\t0\t02\t2\t2\nd\t1\t02\t2\t2\ne\t0\t03\t3\t3\nf\t1\t03\t3\t3\ng\t0\t\t\t\nh\t\t\t\t\ni\t0\t01\t\t\nj\t1\t01\t\t\n";
    fs::write(d.join("meta.tsv"), meta).unwrap();
    // Both copies of a must be retained. e and f are representatives of a held-out group.
    let reps = ">a_1\nAA\n>a_2\nAA\n>b\nCK\n>c\nAK\n>d\nCK\n";
    fs::write(
        d.join("og.fa"),
        format!("{reps}>e\nAA\n>f\nCK\n>g\nAA\n>h\nCK\n>i\nAA\n>j\nCK\n"),
    )
    .unwrap();
    fs::write(d.join("catalog.json"),r#"{"orthodb_release":"v12.2","references":[{"orthogroup":"og","accession":"P","sequence":"AA","membership_verified":true,"orthodb_gene_ids":["g"],"fragment":false,"structures":[]}]}"#).unwrap();
    let settings = |b: &str| {
        format!(
            "structure: {{orthodb_release: v12.2, offline: true, catalog: catalog.json, mafft_backbone: {b}}}\n"
        )
    };
    let default = settings("all").replace(", mafft_backbone: all", "");
    let flagged = config.replace(
        "split_group_col: block",
        "split_group_col: block, exclude_col: skip",
    );
    fs::write(d.join("run.yml"), config + &default).unwrap();
    cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
    let backbones = |name: &str| records(d, &format!("{name}/structures/mafft_backbones"));
    let selected = backbones("run");
    assert_eq!(selected.len(), 2);
    use sha2::{Digest, Sha256};
    let expected = format!("{:x}", Sha256::digest(reps.as_bytes()));
    assert!(
        selected
            .iter()
            .all(|r| r["mafft_backbone"] == "representatives"
                && r["selected_samples"] == "4"
                && r["sequences"] == "5"
                && r["backbone_sha256"] == expected)
    );
    for b in ["default", "all", "training", "representatives"] {
        fs::write(
            d.join("options.yml"),
            if b == "default" {
                default.clone()
            } else {
                settings(b)
            },
        )
        .unwrap();
        cli(
            d,
            &["annotate-sites", "run", "-c", "options.yml", "--out", b],
            true,
        );
        cli(d, &["inspect", b, "--verify"], true);
    }
    assert_eq!(backbones("default"), selected);
    assert_eq!(backbones("representatives"), selected);
    assert!(backbones("all").iter().all(|r| r["sequences"] == "11"));
    let train = backbones("training");
    assert_eq!(
        train.iter().find(|r| r["condition"] == "All").unwrap()["sequences"],
        "7"
    );
    assert_eq!(
        train.iter().find(|r| r["condition"] == "Pair").unwrap()["backbone_sha256"],
        expected
    );
    fs::write(
        d.join("meta.tsv"),
        meta.replace("a\t0\t01\t1\t1", "a\t0\t01\t1\t"),
    )
    .unwrap();
    let error = cli(
        d,
        &[
            "annotate-sites",
            "run",
            "-c",
            "options.yml",
            "--out",
            "changed",
        ],
        false,
    );
    assert!(error.contains("metadata changed"), "{error}");

    // Even the "all" backbone must honor the sample mask in the saved run.
    let rows = meta
        .lines()
        .map(|line| {
            let flag = if line.starts_with("species") {
                "skip"
            } else if line.starts_with("h\t") || line.starts_with("i\t") {
                "1"
            } else {
                "0"
            };
            format!("{line}\t{flag}\n")
        })
        .collect::<String>();
    fs::write(d.join("meta.tsv"), rows).unwrap();
    fs::write(d.join("masked.yml"), flagged + &settings("all")).unwrap();
    cli(d, &["run", "-c", "masked.yml", "--out", "masked"], true);
    let all = backbones("masked");
    assert_eq!(all.len(), 2);
    assert!(
        all.iter()
            .all(|row| row["sequences"] == "9" && row["selected_samples"] == "8")
    );
}

#[test]
fn sample_masks_group_metrics_and_stability_follow_actual_assignments() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, "{strategy: plan, path: plan.tsv}")
            .replace(
                "split_group_col: block",
                "split_group_col: block, exclude_col: skip",
            )
            .replace("[0.2, 0.1]", "0.2");
        let meta = "species\tstate\tblock\tpair\tskip\na\t0\t01\tx\t0\nb\t1\t01\tx\tfalse\nc\t0\t02\tx\t\nd\t1\t02\tx\tNA\ne\t0\t03\t\tNo\nf\t1\t03\t\t1\ng\t0\t\t\tYES\nh\t\t\t\t0\ni\t1\t01\tx\ttrue\n";
        fs::write(
            d.join("plan.tsv"),
            "fold_id\ttraining_group_ids\tvalidation_group_ids\nfirst\t01\t02 03\nsecond\t02\t03\n",
        )
        .unwrap();
        fs::write(d.join("meta.tsv"), meta).unwrap();
        if mode == "amino_acid" {
            fs::write(d.join("og.fa"), ">a_1\n-X.A\n>a_2\n*-AA\n>b\n-C.C\n>c\n-C.A\n>d\n-C.C\n>e\n-C.A\n>f\n-C.C\n>g\n-C.A\n>h\n-C.-\n>i\n-C.C\n").unwrap();
        }
        fs::write(d.join("run.yml"), &cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
        let r = d.join("run");
        for stage in ["cv", "model"] {
            let rows = records(&r, &format!("{stage}/split_manifest"));
            assert_eq!(rows.len(), 18);
            let find = |id: &str| {
                rows.iter()
                    .find(|x| x["sample_id"] == id && x["condition"] == "All")
                    .unwrap()
            };
            for id in ["f", "g", "i"] {
                let s = find(id);
                assert_eq!(s["pool"], "excluded");
                assert_eq!(s["reason"], "exclude_col");
                assert_eq!(s["n_train"], "0");
                assert_eq!(s["n_validation"], "0");
            }
            if stage == "cv" {
                assert_eq!(find("e")["n_validation"], "2");
                assert_eq!(find("c")["pool"], "training_validation");
            } else {
                assert_eq!(find("h")["pool"], "discovery_inference");
                assert_eq!(find("e")["pool"], "holdout");
            }
        }
        for name in [
            "model/training_samples",
            "cv/prediction_cv",
            "prediction/prediction",
        ] {
            assert!(
                records(&r, name)
                    .iter()
                    .all(|x| !matches!(x["sample_id"].as_str(), "f" | "g" | "i"))
            );
        }
        let diagnostics = records(&r, "cv/fold_diagnostics");
        assert_eq!(diagnostics.len(), 4);
        for x in diagnostics {
            assert_eq!(x["n_train_groups"], "1");
            assert_eq!(x["n_train_pos"], "1");
            assert_eq!(x["n_train_neg"], "1");
            if x["fold_id"] == "second" {
                assert_eq!(x["validation_label_profile"], "negative_only");
                assert_eq!(x["two_class_validation_metrics_defined"], "false");
            } else {
                assert_eq!(x["n_validation_groups"], "2");
                assert_eq!(x["n_validation_species"], "3");
                assert_eq!(x["validation_label_profile"], "both");
            }
        }
        let metrics = records(&r, "cv/metrics_by_validation_group");
        assert_eq!(metrics.len(), 6);
        for x in &metrics {
            assert_eq!(x["n_neg"], "1");
            if x["group_id"] == "03" {
                assert_eq!(x["n_pos"], "0");
                for k in ["roc_auc", "balanced_accuracy", "mcc", "average_precision"] {
                    assert!(x[k].is_empty());
                }
            } else {
                assert_eq!(x["group_id"], "02");
                close(number(x, "average_precision"), 1.);
            }
        }
        for x in records(&r, "cv/metric_support") {
            assert_eq!(x["n_folds"], "2");
            match x["metric"].as_str() {
                "average_precision" | "roc_auc" => assert_eq!(x["n_valid_folds"], "1"),
                "log_loss" => assert_eq!(x["n_valid_folds"], "2"),
                _ => {}
            }
        }
        for name in ["roc_curve", "pr_curve"] {
            let points = records(&r, &format!("cv/{name}"));
            for scope in ["fold", "macro", "pooled"] {
                assert!(points.iter().any(|x| x["aggregation"] == scope));
            }
            assert!(points.iter().all(|x| x["fold_id"] != "second"));
        }
        let stability = records(&r, "cv/feature_stability");
        assert!(!stability.is_empty());
        if mode == "expression" {
            for x in stability {
                let sign = if x["feature"] == "up" {
                    "negative"
                } else {
                    "positive"
                };
                assert_eq!(x["dominant_sign"], sign);
                close(number(&x, "sign_agreement_rate"), 1.);
                assert_eq!(x[&format!("{sign}_coefficient_folds")], "2");
            }
        } else {
            assert!(stability.iter().all(|x| x["dominant_sign"].is_empty()));
            let sites = records(&r, "cv/alignment_importance");
            let site = sites.iter().find(|x| x["position_1based"] == "4").unwrap();
            assert_eq!(site["positive_models"], "2");
            close(number(site, "selection_frequency"), 1.);
            assert!(number(site, "rank_mean") >= 1.);
            for stage in ["cv", "model"] {
                let rows = records(&r, &format!("{stage}/selected_site_sequence_map"));
                assert!(
                    rows.iter()
                        .all(|x| !matches!(x["sample_id"].as_str(), "f" | "g" | "i"))
                );
                let copy = |id: &str| {
                    rows.iter()
                        .find(|x| x["sequence_id"] == id && x["position_1based"] == "4")
                        .unwrap()
                };
                assert_eq!(copy("a_1")["sequence_pos_1based"], "2");
                assert_eq!(copy("a_2")["sequence_pos_1based"], "3");
                close(number(copy("a_1"), "site_fraction"), 0.5);
                assert_eq!(copy("h")["residue"], "-");
                assert!(copy("h")["sequence_pos_1based"].is_empty());
                close(number(copy("h"), "site_fraction"), 0.);
            }
        }
        fs::write(d.join("meta.tsv"), meta.replace("YES", "maybe")).unwrap();
        assert!(
            cli(d, &["run", "-c", "run.yml", "--out", "bad"], false)
                .contains("invalid exclude_col")
        );
    }
}

#[test]
fn directional_enrichment_uses_each_fits_signs_and_one_background() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let base = fixture(d, "expression", "{strategy: plan, path: plan.tsv}")
        .replace("[0.2, 0.1]", "0.2")
        .replace(", lambda:", ", feature_weighting: none, lambda:");
    // The second training block reverses both slopes.
    let input = read(d, "tpm.tsv").replace(
        "c\tup\t10\nc\tdown\t1\nd\tup\t1\nd\tdown\t10",
        "c\tup\t2\nc\tdown\t4\nd\tup\t4\nd\tdown\t2",
    );
    fs::write(d.join("tpm.tsv"), input).unwrap();
    fs::write(
        d.join("ann.tsv"),
        "orthogroup\tcollection\tterm\nup\tpath\tU\ndown\tpath\tD\n",
    )
    .unwrap();
    fs::write(
        d.join("cell.tsv"),
        "orthogroup\tcell_type\tcpm\nup\tA\t9\nup\tB\t1\ndown\tA\t1\ndown\tB\t4\n",
    )
    .unwrap();
    let options = "  coefficient_groups: [positive, all, negative]\n  annotations: ann.tsv\n  cell_type_cpm: cell.tsv\n  method: hypergeometric\n  n_draws: 99\n";
    let settings = format!("enrichment:\n{options}");
    fs::write(d.join("run.yml"), format!("{base}{settings}")).unwrap();
    cli(d, &["run", "-c", "run.yml", "--out", "run"], true);
    let run = d.join("run");
    let cv = records(&run, "cv/enrichment_by_fold");
    assert_eq!(cv.len(), 2 * 2 * 3 * 4);
    for row in &cv {
        let first = row["fold_id"] == "first";
        let up = match row["coefficient_group"].as_str() {
            "positive" => !first,
            "negative" => first,
            "all" => continue,
            _ => panic!(),
        };
        if row["collection"] == "path" {
            let hit = (row["term"] == "U") == up;
            close(number(row, "expected"), 0.5);
            close(number(row, "observed"), f64::from(hit));
            close(number(row, "p_value"), if hit { 0.5 } else { 1. });
            assert_eq!(row["method"], "hypergeometric");
        } else {
            assert_eq!(row["method"], "random_set");
            if row["term"] == "A" {
                close(number(row, "expected"), 0.55);
                close(number(row, "observed"), if up { 0.9 } else { 0.2 });
            }
        }
    }
    let summary = records(&run, "cv/enrichment_stability");
    assert_eq!(summary.len(), 2 * 3 * 4);
    for row in summary {
        assert_eq!(row["n_folds"], "2");
        assert_eq!(row["n_tested"], "2");
        if row["coefficient_group"] != "all" {
            assert_eq!(row["n_enriched"], "1");
        }
    }
    let features = records(&run, "model/feature_importance");
    let links = records(&run, "model/feature_annotation");
    assert!(!links.is_empty());
    for r in &links {
        let f = features
            .iter()
            .find(|f| f["feature"] == r["orthogroup"] && f["condition"] == r["condition"])
            .unwrap();
        let beta = number(f, "coefficient");
        let w = match r["coefficient_group"].as_str() {
            "all" => number(f, "importance"),
            "positive" => f64::from(beta > 0.),
            "negative" => f64::from(beta < 0.),
            _ => panic!(),
        };
        close(number(r, "importance_share"), w);
    }
    // Both live final-fit and replay must preserve identical per-group results.
    fs::write(
        d.join("fit.yml"),
        format!(
            "{base}final_fit:\n  enrichment:\n{}",
            options.replace("  ", "    ")
        ),
    )
    .unwrap();
    cli(d, &["fit", "-c", "fit.yml", "--out", "live"], true);
    fs::write(d.join("opts.yml"), settings).unwrap();
    cli(
        d,
        &["enrich", "run", "-c", "opts.yml", "--out", "replay"],
        true,
    );
    for name in ["enrichment", "enrichment_background", "feature_annotation"] {
        let f = format!("model/{name}.tsv");
        assert_eq!(read(&run, &f), read(&d.join("live"), &f));
        assert_eq!(read(&run, &f), read(&d.join("replay"), &f));
    }
    assert_eq!(
        read(&run, "cv/enrichment_by_fold.tsv"),
        read(d, "replay/cv/enrichment_by_fold.tsv")
    );
    cli(d, &["plot", "replay", "--out", "plots"], true);
    let index = records(&run, "figures/index");
    for sign in ["all", "positive", "negative"] {
        for stage in ["cv", "model"] {
            let r = index
                .iter()
                .find(|r| {
                    r["stage"] == stage
                        && r["collection"] == "cell_type"
                        && r["coefficient_group"] == sign
                })
                .unwrap();
            let path = &r["path"];
            assert!(path.contains(&format!("/{sign}/")));
            assert_eq!(
                read(&run.join("figures"), path),
                read(&d.join("plots"), path)
            );
        }
    }
}

#[test]
fn enrichment_rejects_invalid_coefficient_groups() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    for (mode, groups) in [
        ("expression", "[]"),
        ("expression", "[all, all]"),
        ("amino_acid", "[positive]"),
    ] {
        let cfg = fixture(d, mode, HOLDOUT)
            + &format!("enrichment: {{annotations: missing.tsv, coefficient_groups: {groups}}}\n");
        fs::write(d.join("invalid.yml"), cfg).unwrap();
        let msg = cli(d, &["run", "-c", "invalid.yml", "--out", "bad"], false);
        assert!(msg.contains("coefficient_groups"), "{msg}");
    }
}

#[test]
fn grouped_reports_losses_and_diagnostic_figures_replay_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let base = fixture(d, mode, "{strategy: logo}")
            .replace(
                "split_group_col: block",
                "split_group_col: block, summary_group_col: family",
            )
            .replace(
                "name: All, lambda:",
                "name: All, regularization: lasso, lambda:",
            )
            .replace("training_subset_col: pair, ", "");
        let meta = read(d, "meta.tsv")
            .lines()
            .map(|r| {
                let group = match r.split('\t').next().unwrap() {
                    "species" => "family",
                    "a" | "b" | "c" | "g" | "h" => "A & B",
                    "d" | "e" => "Other",
                    _ => "NA",
                };
                format!("{r}\t{group}\n")
            })
            .collect::<String>();
        fs::write(d.join("meta.tsv"), meta).unwrap();
        fs::write(d.join("config.yml"),base+"figures:\n  trait_state_labels: ['C₃', 'C₄']\n  group_display_name: Block\n  group_labels: {'01': 'A & B'}\n").unwrap();
        cli(d, &["run", "-c", "config.yml", "--out", "result"], true);
        let run = d.join("result");
        let validation = records(&run, "cv/metrics_cv");
        let losses = records(&run, "cv/loss_by_split_cv");
        assert_eq!(losses.len(), validation.len());
        for r in &losses {
            let m = validation
                .iter()
                .find(|m| same(m, r, &["condition", "fold_id"]))
                .unwrap();
            assert_eq!(m["log_loss"], r["validation_log_loss"]);
            assert!(number(r, "train_log_loss") >= 0.);
        }
        let summary = records(&run, "cv/group_summary");
        let x = summary
            .iter()
            .find(|r| r["condition"] == "All" && r["group_id"] == "A & B")
            .unwrap();
        assert_eq!(x["n_samples"], "3");
        let mut p = records(&run, "cv/prediction_cv")
            .iter()
            .filter(|r| {
                r["condition"] == "All" && ["a", "b", "c"].contains(&r["sample_id"].as_str())
            })
            .map(|r| number(r, "prob"))
            .collect::<Vec<_>>();
        p.sort_by(f64::total_cmp);
        close(number(x, "prob_median"), p[1]);
        let targets = records(&run, "prediction/group_summary");
        assert!(
            targets
                .iter()
                .any(|r| r["pool"] == "discovery_inference" && r["n_unlabeled"] == "1")
        );
        assert!(
            targets
                .iter()
                .any(|r| r["pool"] == "external_test" && r["n_samples"] == "1")
        );
        fs::rename(d.join("meta.tsv"), d.join("hidden.tsv")).unwrap();
        cli(d, &["plot", "result", "--out", "again"], true);
        let entries = records(&run, "figures/index");
        for name in [
            "feature_counts",
            "log_loss_by_split",
            "model_selection_feature_count",
            "performance_metrics_cv_vs_external_test",
            "probability_by_summary_group",
            "species_probability_by_fold_and_trait",
        ] {
            let r = entries
                .iter()
                .find(|r| r["condition"] == "All" && r["path"].ends_with(&format!("/{name}.svg")))
                .unwrap_or_else(|| panic!("missing {name} in {mode}"));
            let svg = read(&run.join("figures"), &r["path"]);
            assert_eq!(svg, read(&d.join("again"), &r["path"]));
            if name == "performance_metrics_cv_vs_external_test" {
                assert!(!svg.contains("CV rows"));
                for heading in ["CV macro", "CV pooled", "External test"] {
                    assert!(svg.contains(&format!("<title>{heading} · C₃ (n = ")));
                }
            }
            if name == "probability_by_summary_group" {
                for text in ["Predicted", "C₃", "C₄", ">n</text>"] {
                    assert!(svg.contains(text), "{text}");
                }
            }
            if name == "species_probability_by_fold_and_trait" {
                assert!(!svg.contains(">Mean</text>"));
                for text in [
                    "C₃",
                    "C₄",
                    "A &amp; B",
                    "Held-out block",
                    "n (C₃)",
                    "n (C₄)",
                ] {
                    assert!(svg.contains(text), "{text}");
                }
            }
        }
        for stage in ["cv", "prediction"] {
            assert_eq!(
                entries.iter().any(|r| r["stage"] == stage
                    && r["path"].ends_with("/og_expression_by_confusion.svg")),
                mode == "expression"
            );
        }
    }
}

#[test]
fn repeated_validation_summarizes_each_sample_once_and_keeps_unknowns_out_of_cv() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let y = fixture(d, "expression", "{strategy: plan, path: plan.tsv}")
        .replace(
            "split_group_col: block",
            "split_group_col: block, summary_group_col: block",
        )
        .replace("[0.2, 0.1]", "0.2");
    fs::write(d.join("config.yml"), y + "figures: {enabled: false}\n").unwrap();
    cli(d, &["run", "-c", "config.yml", "--out", "result"], true);
    let groups = records(&d.join("result"), "cv/group_summary");
    assert_eq!(groups.len(), 6);
    for g in groups {
        assert_eq!(g["n_samples"], "2");
        assert_eq!(
            g["n_predictions"],
            if g["group_id"] == "03" { "4" } else { "2" }
        );
        assert_eq!(g["n_unlabeled"], "0");
    }
}

#[test]
fn resume_checks_the_run_and_keeps_completed_cv_in_both_modes() {
    use serde_json::{Value, json};
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, HOLDOUT) + "figures: {enabled: false}\n";
        fs::write(d.join("a.yml"), &cfg).unwrap();
        let args = ["run", "-c", "a.yml", "--out", "out", "--resume"];
        cli(d, &args[..5], true);
        let run = d.join("out");
        assert!(cli(d, &args, false).contains("only incomplete"));
        let metadata = run.join("run_metadata.json");
        let mut state: Value = serde_json::from_str(&read(&run, "run_metadata.json")).unwrap();
        // Recreate the model boundary without racing a child process.
        let files:Vec<_>=records(&run,"artifacts").into_iter().filter(|r|!r["path"].contains('/') || r["path"].starts_with("cv/")).map(|r|json!({
            "path":r["path"],"key":r["key"],"bytes":r["bytes"].parse::<u64>().unwrap(),"sha256":r["sha256"]
        })).collect();
        state["status"] = json!(if mode == "expression" {
            "running"
        } else {
            "failed"
        });
        state["current_step"] = json!("model");
        state["completed_steps"] = json!(["inputs", "cv"]);
        state["checkpoint"] = json!({"files":files,"warnings":0});
        state["index_sha256"] = Value::Null;
        let snapshot = serde_json::to_string(&state).unwrap();
        fs::write(&metadata, &snapshot).unwrap();
        let model = fs::read(run.join("model/model.prm")).unwrap();
        let cv = run.join("cv/selection.tsv");
        let saved = fs::read(&cv).unwrap();
        let input = d.join("meta.tsv");
        let orig = fs::read(&input).unwrap();
        let times =
            fs::FileTimes::new().set_modified(input.metadata().unwrap().modified().unwrap());
        let lock = fs::File::options()
            .read(true)
            .write(true)
            .open(run.join(".phenoradar/lock"))
            .unwrap();
        lock.try_lock().unwrap();
        assert!(cli(d, &args, false).contains("cannot be locked"));
        drop(lock);
        if mode == "expression" {
            assert!(
                cli(d, &["inspect", "out", "--summary"], true).contains("Interrupted at  model")
            );
        }
        fs::write(d.join("a.yml"), format!("{cfg}# change\n")).unwrap();
        assert!(cli(d, &args, false).contains("configuration changed"));
        fs::write(d.join("a.yml"), &cfg).unwrap();
        let mut changed = orig.clone();
        *changed.last_mut().unwrap() = b' ';
        fs::write(&input, &changed).unwrap();
        fs::File::options()
            .write(true)
            .open(&input)
            .unwrap()
            .set_times(times)
            .unwrap();
        assert!(cli(d, &args, false).contains("input inventory changed"));
        fs::write(&input, orig).unwrap();
        fs::File::options()
            .write(true)
            .open(&input)
            .unwrap()
            .set_times(times)
            .unwrap();
        fs::write(&cv, b"broken").unwrap();
        assert!(cli(d, &args, false).contains("invalid checkpoint artifact"));
        assert_eq!(fs::read_to_string(metadata).unwrap(), snapshot);
        fs::write(&cv, saved).unwrap();
        let modified = cv.metadata().unwrap().modified().unwrap();
        fs::write(run.join("model/model.prm"), b"partial").unwrap();
        fs::write(run.join("cv/partial"), b"do not index").unwrap();
        cli(d, &args, true);
        cli(d, &["inspect", "out", "--verify"], true);
        assert_eq!(cv.metadata().unwrap().modified().unwrap(), modified);
        assert_eq!(fs::read(run.join("model/model.prm")).unwrap(), model);
        let partial = fs::read_dir(&run)
            .unwrap()
            .flatten()
            .find(|f| f.file_name().to_string_lossy().starts_with("interrupted-"))
            .unwrap()
            .path();
        assert_eq!(read(&partial, "model/model.prm"), "partial");
        assert_eq!(read(&partial, "cv/partial"), "do not index");
        assert!(!run.join("cv/partial").exists());
    }
}

#[test]
fn validate_uses_runtime_defaults_splits_and_real_input_readers() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let source = fixture(d, mode, HOLDOUT).replace(
            "runtime: {execution_stage: full_run, threads: 2, hash_inputs: true}\n",
            "",
        );
        let config = d.join("sample.yml");
        fs::write(&config, &source).unwrap();
        let resolved = cli(d, &["config", "-c", "sample.yml"], true);
        for setting in [
            "execution_stage: full_run",
            "threads: 2",
            "inner_cv_n_splits: 5",
            if mode == "expression" {
                "feature_weighting: cross"
            } else {
                "feature_weighting: site_cross"
            },
        ] {
            assert!(resolved.contains(setting), "{resolved}");
        }
        let check = ["validate", "-c", "sample.yml"];
        let summary = cli(d, &check, true);
        for text in [
            "01\t1\t1",
            "All\tfinal\t4\t0\t2\tcv",
            "holdout  2",
            "external_test  1",
            "discovery_inference  1",
        ] {
            assert!(summary.contains(text), "{summary}");
        }
        assert!(!d.join("runs").exists());
        fs::write(
            &config,
            source.replace("trait_state_col: state", "trait_state_col: absent"),
        )
        .unwrap();
        let msg = cli(d, &check, false);
        for part in ["trait_state_col", "meta.tsv", "missing column absent"] {
            assert!(msg.contains(part), "{msg}");
        }
        fs::write(
            &config,
            source
                .replace("['01','02']", "['01']")
                .replace(", insufficient_groups_lambda: 0.2", ""),
        )
        .unwrap();
        assert!(cli(d, &check, false).contains("insufficient_groups_lambda"));
        fs::write(&config, source.replace("['01','02']", "['01']")).unwrap();
        assert!(cli(d, &check, true).contains("fallback"));
        if mode == "expression" {
            fs::write(&config, source).unwrap();
            fs::write(d.join("tpm.tsv"), "species\tog\ttpm\na\tup\tNaN\n").unwrap();
        } else {
            fs::write(
                &config,
                source.replace("aggregation: aa_frequency", "sequence_tpm_path: seq.tsv"),
            )
            .unwrap();
            fs::write(d.join("seq.tsv"), "species\tsequence_id\ttpm\na\ta\t1\n").unwrap();
            assert!(cli(d, &check, false).contains("missing sequence TPM"));
            fs::write(&config, source).unwrap();
            fs::write(d.join("og.fa"), ">absent\nACD\n").unwrap();
        }
        cli(d, &check, false);
    }
}

#[test]
fn cross_weighting_counts_paired_blocks_after_subsetting_in_both_modes() {
    for mode in MODES {
        let tmp = tempdir().unwrap();
        let d = tmp.path();
        let cfg = fixture(d, mode, HOLDOUT).replace("full_run", "cv_only");
        let cfg = format!(
            "{}conditions:\n  - {{name: Pair, training_subset_col: pair, regularization: ridge, lambda: 0.2}}\nfigures: {{enabled: false}}\n",
            cfg.split("conditions:").next().unwrap()
        );
        fs::write(d.join("input.yml"), &cfg).unwrap();
        let check = ["validate", "-c", "input.yml"];
        let meta = read(d, "meta.tsv").replace("d\t1\t02\tx", "d\t1\t02\t");
        fs::write(d.join("meta.tsv"), &meta).unwrap();
        cli(d, &check, true);
        cli(d, &["run", "-c", "input.yml", "--out", "mixed"], true);
        let rows = records(&d.join("mixed"), "cv/prediction_cv");
        assert_eq!(rows.len(), 2);
        assert_ne!(number(&rows[0], "prob"), number(&rows[1], "prob"));
        // Both classes remain, but each training block has only one class.
        fs::write(
            d.join("meta.tsv"),
            meta.replace("a\t0\t01\tx", "a\t0\t01\t"),
        )
        .unwrap();
        assert!(cli(d, &check, false).contains("containing both states"));
        assert!(
            cli(d, &["run", "-c", "input.yml", "--out", "unpaired"], false)
                .contains("containing both states")
        );
        fs::write(
            d.join("input.yml"),
            cfg.replace("name: Pair", "name: Pair, feature_weighting: none"),
        )
        .unwrap();
        cli(d, &check, true);
    }
}

#[test]
fn validate_uses_only_the_required_samples_and_scorable_inner_folds() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let source = fixture(d, "expression", HOLDOUT).replace("full_run", "final_fit");
    fs::write(
        d.join("sample.yml"),
        format!("{source}final_fit: {{predict: false}}\n"),
    )
    .unwrap();
    let check = ["validate", "-c", "sample.yml"];
    assert!(cli(d, &check, true).contains("Expression  4 samples"));

    // Two positive-only and two negative-only groups allow training, but
    // balanced accuracy is undefined on each single-group inner holdout.
    let source = fixture(d, "expression", "{strategy: logo}")
        .replace("full_run", "final_fit")
        .replace(
            "lambda_search: fixed",
            "selection_metric: balanced_accuracy",
        )
        .replace("name: All", "name: All, feature_weighting: none");
    fs::write(d.join("sample.yml"), source).unwrap();
    fs::write(
        d.join("meta.tsv"),
        "species\tstate\tblock\tpair\na\t0\t01\tx\nb\t1\t02\tx\nc\t0\t03\tx\nd\t1\t04\tx\n",
    )
    .unwrap();
    assert!(cli(d, &check, false).contains("0 scorable inner folds"));
}

#[test]
fn residue_tables_only_change_the_requested_amino_acid_reports() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let source = fixture(d, "amino_acid", HOLDOUT) + "figures: {enabled: false}\n";
    for (name, cv, model) in [
        ("default", false, true),
        ("all", true, true),
        ("final", false, true),
        ("none", false, false),
    ] {
        let settings = if name == "default" {
            String::new()
        } else {
            format!("output: {{residue_tables: {name}}}\n")
        };
        fs::write(d.join("r.yml"), source.clone() + &settings).unwrap();
        cli(d, &["run", "-c", "r.yml", "--out", name], true);
        cli(d, &["inspect", name, "--verify"], true);
        for (scope, expected) in [("cv", cv), ("model", model)] {
            for table in ["amino_acid_coefficients", "residue_effects"] {
                assert_eq!(
                    d.join(format!("{name}/{scope}/{table}.tsv")).is_file(),
                    expected
                );
            }
            for table in [
                "selection",
                "inner_scores",
                "site_importance",
                "orthogroup_importance",
            ] {
                let file = format!("{scope}/{table}.tsv");
                assert_eq!(read(&d.join("default"), &file), read(&d.join(name), &file));
            }
        }
        for file in [
            "cv/prediction_cv.tsv",
            "model/model.prm",
            "prediction/prediction.tsv",
        ] {
            assert_eq!(
                fs::read(d.join("default").join(file)).unwrap(),
                fs::read(d.join(name).join(file)).unwrap()
            );
        }
    }
    for invalid in [
        "output: {residue_tables: typo}\n",
        "write_feature_reports: false\noutput: {residue_tables: all}\n",
    ] {
        fs::write(d.join("r.yml"), source.clone() + invalid).unwrap();
        cli(d, &["config", "-c", "r.yml"], false);
    }
}

#[test]
fn plot_rejects_missing_edited_and_shadow_tables() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let y = fixture(d, "expression", HOLDOUT);
    fs::write(
        d.join("check.yml"),
        y.replace("output_compression: none", "output_compression: zstd"),
    )
    .unwrap();
    cli(d, &["run", "-c", "check.yml", "--out", "base"], true);
    let p = d.join("base/cv/prediction_cv.tsv.zst");
    let q = d.join("base/cv/prediction_cv.tsv");
    let args = ["plot", "base", "--out", "plots"];
    fs::remove_file(d.join("base/model/model.prm")).unwrap();
    cli(d, &["plot", "base", "--out", "without-model"], true);
    fs::create_dir_all(d.join("base/phylogeny")).unwrap();
    fs::write(
        d.join("base/phylogeny/phylogenetic_comparison.tsv"),
        "extra",
    )
    .unwrap();
    assert!(cli(d, &args, false).contains("unindexed artifact"));
    fs::remove_file(d.join("base/phylogeny/phylogenetic_comparison.tsv")).unwrap();
    fs::write(&q, "stale").unwrap();
    assert!(cli(d, &args, false).contains("ambiguous report"));
    fs::remove_file(q).unwrap();
    let mut bytes = fs::read(&p).unwrap();
    fs::remove_file(&p).unwrap();
    assert!(cli(d, &args, false).contains("missing indexed file"));
    bytes[0] ^= 1;
    fs::write(p, bytes).unwrap();
    assert!(cli(d, &args, false).contains("invalid artifact"));
    assert!(!d.join("plots").exists());
}

#[test]
fn combine_uses_each_modes_default_model_without_selectors() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    for (mode, name, weight, penalty) in [
        ("expression", "Weighted Ridge", "cross", "ridge"),
        ("amino_acid", "Weighted LASSO", "site_cross", "lasso"),
    ] {
        let config = fixture(d, mode, "{strategy: logo}");
        let header = config.split_once("model_selection:").unwrap().0;
        fs::write(
            d.join("train.yml"),
            format!("{header}conditions:\n  - {{name: {name}, lambda: 0.1}}\n"),
        )
        .unwrap();
        cli(d, &["run", "-c", "train.yml", "--out", mode], true);
        let resolved = read(&d.join(mode), "resolved_config.yml");
        assert!(resolved.contains(&format!("feature_weighting: {weight}")));
        assert!(resolved.contains(&format!("regularization: {penalty}")));
        assert!(resolved.contains("lambda_search: fixed"));
        assert!(resolved.contains("max_lambda_extensions: 3"));
    }
    cli(
        d,
        &["combine", "expression", "amino_acid", "--out", "combined"],
        true,
    );
    let summary = cli(d, &["inspect", "combined", "--summary", "--verify"], true);
    assert!(summary.contains("combined"));
}

#[test]
fn combine_replays_matched_folds_targets_and_omissions() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    for mode in MODES {
        let cfg = fixture(d, mode, HOLDOUT);
        fs::write(d.join("a.yml"), cfg).unwrap();
        cli(d, &["run", "-c", "a.yml", "--out", mode], true);
    }
    assert!(
        cli(
            d,
            &["combine", "expression", "amino_acid", "--out", "bad"],
            false
        )
        .contains("expression_condition")
    );
    let args = [
        "combine",
        "expression",
        "amino_acid",
        "--out",
        "out",
        "-c",
        "pair.yml",
    ];
    fs::write(
        d.join("pair.yml"),
        "expression_condition: All\namino_acid_condition: All\noutput_compression: none\n",
    )
    .unwrap();
    cli(d, &args, true);
    let out = d.join("out");
    let summary = cli(d, &["inspect", "out", "--summary", "--verify"], true);
    assert!(summary.contains("combined"));
    for (path, key, n) in [
        ("cv/prediction_cv", "fold_id", 2),
        ("prediction/prediction", "sample_id", 4),
        (
            "prediction/prediction_robustness_by_block",
            "omitted_block_id",
            4,
        ),
    ] {
        let rows = records(&out, path);
        assert_eq!(rows.len(), 3 * n);
        let sources = MODES.map(|m| records(&d.join(m), path));
        for r in rows.iter().filter(|r| r["condition"] == "Combined") {
            let [e, a] = sources.each_ref().map(|s| {
                number(
                    s.iter()
                        .find(|p| p["condition"] == "All" && same(p, r, &[key, "sample_id"]))
                        .unwrap(),
                    "logit",
                )
            });
            close(number(r, "logit"), (e + a) / 2.);
            close(number(r, "prob"), 1. / (1. + (-(e + a) / 2.).exp()));
        }
    }
    let metrics = records(&out, "model/metrics_final");
    assert_eq!(metrics.len(), 6);
    assert!(
        metrics
            .iter()
            .any(|r| r["pool"] == "holdout" && r["n_samples"] == "2")
    );
    assert!(
        metrics
            .iter()
            .any(|r| r["pool"] == "external_test" && r["n_samples"] == "1")
    );
    for r in records(&out, "prediction/prediction_robustness") {
        assert_eq!(r["status"], "complete");
        assert!(matches!(r["sample_id"].as_str(), "g" | "h"));
    }
    assert!(
        records(&out, "model/feature_importance_by_mode")
            .iter()
            .all(|r| r["source_condition"] == "All")
    );
    cli(d, &["plot", "out", "--out", "redraw"], true);
    assert_eq!(read(&out, "figures/index.tsv"), read(d, "redraw/index.tsv"));
    cli(d, &args, false);
    fs::write(d.join("expression/cv/prediction_cv.tsv"), "changed").unwrap();
    let mut invalid = args;
    invalid[4] = "changed";
    assert!(cli(d, &invalid, false).contains("invalid artifact"));
    assert!(!d.join("changed").exists());
}

#[test]
fn combine_checks_splits_and_labels_and_audits_unpaired_targets() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    let run = |mode: &str, split: &str, dir: &str, replace: (&str, &str)| {
        let cfg = fixture(d, mode, split).replace(
            "  - {name: Pair, training_subset_col: pair, lambda: 0.5}\n",
            "",
        ) + "figures: {enabled: false}\n";
        let meta = read(d, "meta.tsv").replace(replace.0, replace.1);
        if !meta.contains("h\t") {
            fs::write(d.join("og.fa"), read(d, "og.fa").replace(">h\nCK\n", "")).unwrap();
        }
        fs::write(d.join("meta.tsv"), meta).unwrap();
        fs::write(d.join("a.yml"), cfg).unwrap();
        cli(d, &["run", "-c", "a.yml", "--out", dir], true);
    };
    let logo = "{strategy: logo}";
    run("expression", logo, "e", ("", ""));
    let combine = |aa: &str, ok| cli(d, &["combine", "e", aa, "--out", "result"], ok);
    run("amino_acid", HOLDOUT, "split", ("", ""));
    assert!(combine("split", false).contains("different CV split plans"));
    run("amino_acid", logo, "label", ("g\t0", "g\t1"));
    assert!(combine("label", false).contains("different pool or label"));
    run(
        "amino_acid",
        logo,
        "train",
        ("a\t0\t01\tx\nb\t1", "a\t1\t01\tx\nb\t0"),
    );
    assert!(combine("train", false).contains("different CV members"));
    run("amino_acid", logo, "a", ("h\t\t\t\n", ""));
    combine("a", true);
    let export = |key: &str| cli(d, &["inspect", "result", "--table", key], true);
    assert!(
        export("prediction/target_pairing").contains("h\tdiscovery_inference\t\texpression_only")
    );
    assert_eq!(export("prediction/prediction").lines().count(), 4);
    assert_eq!(
        export("prediction/prediction_robustness_by_block")
            .lines()
            .count(),
        10
    );
    assert!(!d.join("result/figures").exists());
}

#[test]
fn combine_never_infers_stability_from_one_source() {
    let tmp = tempdir().unwrap();
    let d = tmp.path();
    for mode in MODES {
        let mut cfg = fixture(d, mode, HOLDOUT);
        if mode == "amino_acid" {
            cfg.push_str("final_fit: {block_robustness: false}\n");
        }
        fs::write(d.join("run.yml"), cfg).unwrap();
        cli(d, &["run", "-c", "run.yml", "--out", mode], true);
    }
    fs::write(d.join("choice.yml"),"expression_condition: All\namino_acid_condition: All\noutput_compression: none\nfigures: {enabled: false}\n").unwrap();
    cli(
        d,
        &[
            "combine",
            "expression",
            "amino_acid",
            "-c",
            "choice.yml",
            "--out",
            "out",
        ],
        true,
    );
    let result = records(&d.join("out"), "prediction/prediction_robustness");
    assert_eq!(result.len(), 6);
    for r in result {
        if r["condition"] == "Expression" {
            assert_eq!(r["status"], "complete");
        } else {
            assert_eq!(r["status"], "unavailable");
            assert!(r["robust"].is_empty());
        }
    }
}
