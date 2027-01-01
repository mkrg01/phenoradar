use phenoradar::{amino, final_fit, pipeline::Inputs};
use std::{collections::BTreeMap, fs, path::Path};
use tempfile::{TempDir, tempdir};

const EXPR: &str = "  orthogroup_tpm: {path: tpm.tsv, sample_id_col: species, orthogroup_col: orthogroup, value_col: tpm}";
const AA: &str = "  amino_acid: {alignment_dir: og, aggregation: aa_frequency}";
const STUDY: &str = "split: {strategy: logo}
study: {training_group_counts: [1, 2], repeats: 3, seed: 42}
model_selection: {inner_cv_strategy: logo, insufficient_groups_lambda: 0.2}
";
fn fixture() -> TempDir {
    let d = tempdir().unwrap();
    let p = d.path();
    for f in ["metadata.tsv", "tpm.tsv", "new_tpm.tsv"] {
        fs::copy(Path::new("examples").join(f), p.join(f)).unwrap();
    }
    let tpm = p.join("tpm.tsv");
    fs::write(
        &tpm,
        format!(
            "{}c0\tflat\t1\nc1\tflat\t1\nc2\tflat\t1\n",
            fs::read_to_string(&tpm).unwrap()
        ),
    )
    .unwrap();
    fs::create_dir(p.join("og")).unwrap();
    for name in ["OG1.fa", "OG2.fa"] {
        fs::copy(
            Path::new("examples/study_alignments").join(name),
            p.join("og").join(name),
        )
        .unwrap();
    }
    d
}

fn config(p: &Path, input: &str, opts: &str, arms: &str) -> std::path::PathBuf {
    let file = p.join("run.yml");
    fs::write(&file,format!("output_compression: none
threads: 2
dataset:
  metadata: {{path: metadata.tsv, sample_id_col: species, trait_state_col: trait, split_group_col: block}}
{input}
{opts}
conditions:
{arms}
")).unwrap();
    file
}

type Row = BTreeMap<String, String>;
fn table(p: &Path, file: &str) -> Vec<Row> {
    let mut r = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(p.join(format!("{file}.tsv")))
        .unwrap();
    r.deserialize().map(Result::unwrap).collect()
}
fn number(r: &Row, key: &str) -> f64 {
    r[key].parse().unwrap()
}
fn sorted(p: &Path, file: &str) -> Vec<Row> {
    let mut rows = table(p, file);
    rows.sort();
    rows
}

#[test]
fn relative_paths_resolve_per_training_set_and_replay_as_absolute_penalties() {
    let d = fixture();
    let p = d.path();
    let arms="  - {name: L, regularization: lasso, feature_weighting: none, lambda_scale: ratio, lambda: [0.1, 0.5]}
  - {name: E, regularization: elastic_net, feature_weighting: none, lambda_scale: ratio, alpha: [0.25, 0.5], lambda: [0.5, 0.1]}
  - {name: A, regularization: lasso, feature_weighting: none, lambda: [0.1, 0.5]}
  - {name: C, regularization: lasso, feature_weighting: cross, lambda_scale: ratio, lambda: 1}
  - {name: S, regularization: lasso, coefficient_constraint: nonnegative, lambda_scale: ratio, lambda: 0.2}";
    let file = config(p, EXPR, "split: {strategy: logo}", arms);
    let dir = p.join("relative");
    Inputs::fit(&file, &dir).unwrap();
    let cv = p.join("cv");
    Inputs::read(&file).unwrap().run(&cv).unwrap();
    let mut peaks = vec![];
    for r in table(&dir, "inner_scores") {
        let value = number(&r, "lambda_value");
        if r["condition"] == "A" {
            assert_eq!(number(&r, "lambda"), value);
            assert!(r["lambda_max"].is_empty());
        } else {
            let peak = number(&r, "lambda_max");
            assert_eq!(number(&r, "lambda"), peak * value);
            if r["condition"] == "L" {
                peaks.push(peak);
            } else {
                assert!(
                    peaks
                        .iter()
                        .any(|&v| (v - peak * number(&r, "alpha")).abs() < 1e-13)
                );
            }
        }
    }
    assert!(peaks.iter().any(|v| *v != peaks[0]));
    let fits = table(&dir, "fits_final");
    let mut replay = String::new();
    let selection = table(&dir, "selection");
    for r in &fits {
        let (name, reg) = (&r["condition"], &r["regularization"]);
        let selected = selection
            .iter()
            .find(|s| s["condition"] == *name && s["selected"] == "true")
            .unwrap();
        assert_eq!(r["lambda_value"], selected["lambda_value"]);
        if r["lambda_scale"] == "ratio" {
            assert!(selected["lambda"].is_empty());
            assert_eq!(
                number(r, "lambda"),
                number(r, "lambda_ratio") * number(r, "lambda_max")
            );
        }
        if name == "C" {
            assert_eq!(r["nonzero_ogs"], "0");
        }
        let alpha = if reg == "elastic_net" {
            format!(", alpha: {}", r["alpha"])
        } else {
            String::new()
        };
        replay.push_str(&format!("  - {{name: {name}, regularization: {reg}, feature_weighting: {}, coefficient_constraint: {}, lambda: {}{alpha}}}\n",r["feature_weighting"],r["coefficient_constraint"],r["lambda"]));
    }
    for r in table(&cv, "fits") {
        if r["lambda_scale"] == "ratio" {
            assert_eq!(
                number(&r, "lambda"),
                number(&r, "lambda_max") * number(&r, "lambda_ratio")
            );
        }
    }
    let absolute = p.join("absolute");
    Inputs::fit(
        &config(p, EXPR, "split: {strategy: logo}", &replay),
        &absolute,
    )
    .unwrap();
    for name in ["model.prm", "prediction.tsv", "feature_importance.tsv"] {
        assert_eq!(
            fs::read(dir.join(name)).unwrap(),
            fs::read(absolute.join(name)).unwrap()
        );
    }
    let pred = p.join("predict.yml");
    fs::write(
        &pred,
        include_str!("../examples/predict.yml")
            .replace("output_compression: zstd", "output_compression: none"),
    )
    .unwrap();
    final_fit::predict(&pred, &dir.join("model.prm"), &p.join("target")).unwrap();
    let mut targets = sorted(&p.join("target"), "prediction");
    assert_eq!(targets.len(), 10);
    targets.retain(|r| r["sample_id"] == "unlabeled");
    assert_eq!(targets, sorted(&dir, "prediction"));
    assert_eq!(
        number(
            fits.iter().find(|r| r["condition"] == "A").unwrap(),
            "positive_weight_ogs"
        ),
        3.
    );
    for r in table(&dir, "feature_importance") {
        if ["L", "E", "A"].contains(&r["condition"].as_str()) {
            assert_eq!(number(&r, "og_weight"), 1.);
        }
        if r["condition"] == "C" && r["feature"] == "flat" {
            assert_eq!(number(&r, "og_weight"), 0.);
        }
    }
}

#[test]
fn uniform_weights_allow_separate_class_groups_but_not_one_class() {
    let d = fixture();
    let p = d.path();
    fs::write(
        p.join("metadata.tsv"),
        "species\ttrait\tblock\na0\t0\tA\nb1\t1\tB\nc0\t0\tC\nc1\t1\tC\n",
    )
    .unwrap();
    let arm = "  - {name: c, lambda: 1, feature_weighting: none}";
    let split =
        "split: {strategy: fixed_holdout, training_group_ids: [A, B], validation_group_ids: [C]}";
    for (i, (s, a, ok)) in [
        (split.to_string(), arm.to_owned(), true),
        (split.to_string(), arm.replace("none", "cross"), false),
        (split.replace("[A, B]", "[A]"), arm.to_owned(), false),
    ]
    .into_iter()
    .enumerate()
    {
        let cfg = config(p, EXPR, &s, &a);
        assert_eq!(
            Inputs::read(&cfg)
                .unwrap()
                .run(&p.join(format!("run{i}")))
                .is_ok(),
            ok
        );
    }
}

#[test]
fn invalid_relative_scales_and_mode_specific_weighting_are_rejected() {
    let d = fixture();
    let p = d.path();
    for (i, invalid) in [
        "regularization: ridge, lambda: 1, lambda_scale: ratio",
        "regularization: lasso, lambda: 1.1, lambda_scale: ratio",
        "lambda: 1, lambda_scale: typo",
        "lambda: 0",
        "lambda: 1, feature_weighting: bad",
    ]
    .iter()
    .enumerate()
    {
        let arm = format!("  - {{name: bad, {invalid}}}");
        assert!(Inputs::read(&config(p, EXPR, "split: {strategy: logo}", &arm)).is_err());
        assert!(amino::fit(&config(p, AA, "", &arm), &p.join(format!("invalid{i}"))).is_err());
    }
    let arm = "  - {name: bad, lambda: 1, feature_weighting: site_cross}";
    assert!(Inputs::read(&config(p, EXPR, "split: {strategy: logo}", arm)).is_err());
    assert!(
        amino::fit(
            &config(p, AA, "", &arm.replace("site_cross", "cross")),
            &p.join("aa")
        )
        .is_err()
    );
    let fallback = STUDY.replace("lambda: 0.2", "lambda: 1.2");
    let arm = "  - {name: bad, regularization: lasso, lambda_scale: ratio, lambda: [0.3, 0.2]}";
    assert!(
        Inputs::read(&config(p, EXPR, &fallback, arm))
            .unwrap()
            .run(&p.join("bad"))
            .is_err()
    );
    assert!(amino::fit(&config(p, AA, &fallback, arm), &p.join("bad_aa")).is_err());
}

const ARMS: &str = "  - {name: all, regularization: ridge, lambda: [1, 0.1]}
  - {name: one, training_subset_col: representative, feature_weighting: site_cross, regularization: elastic_net, alpha: 0.5, lambda_scale: ratio, lambda: [0.2, 0.5]}
  - {name: pair, training_subset_col: pair, regularization: lasso, lambda: 0.1}";

#[test]
fn shared_study_matches_across_modes_and_independent_refits() {
    let d = fixture();
    let p = d.path();
    let compact = p.join("compact");
    let full = p.join("full");
    let expr = p.join("expr");
    amino::fit(&config(p, AA, STUDY, ARMS), &compact).unwrap();
    amino::fit(
        &config(
            p,
            AA,
            &format!("{STUDY}write_feature_reports: true\noutput: {{residue_tables: all}}\ninput_cache_mib: 0"),
            ARMS,
        ),
        &full,
    )
    .unwrap();
    Inputs::read(&config(
        p,
        EXPR,
        STUDY,
        &ARMS.replace("site_cross", "cross"),
    ))
    .unwrap()
    .run(&expr)
    .unwrap();
    for f in ["plan", "study_folds"] {
        let file = format!("{f}.tsv");
        assert_eq!(
            fs::read(compact.join(&file)).unwrap(),
            fs::read(expr.join(file)).unwrap()
        );
    }
    for f in [
        "residue_effects",
        "amino_acid_coefficients",
        "orthogroup_importance",
        "site_importance",
    ] {
        assert!(!compact.join(format!("{f}.tsv")).exists());
        assert!(!table(&full, f).is_empty());
    }
    for f in ["prediction_cv", "metrics_cv", "inner_scores", "selection"] {
        assert_eq!(sorted(&compact, f), sorted(&full, f), "{f}");
    }
    for f in ["condition_metrics", "study_summary", "pairwise_comparisons"] {
        let mut a = table(&compact, f);
        let mut b = table(&full, f);
        assert_eq!(a.len(), b.len());
        for (r, s) in a.iter_mut().zip(&mut b) {
            for (key, v) in r {
                if let Ok(x) = v.parse::<f64>() {
                    assert!((x - number(s, key)).abs() < 1e-13, "{f} {key}");
                } else {
                    assert_eq!(*v, s[key]);
                }
            }
        }
    }
    let labels = |dir: &Path| {
        let mut rows = sorted(dir, "prediction_cv");
        for row in &mut rows {
            row.remove("prob");
            row.remove("pred_label_fixed_threshold");
            row.remove("logit");
        }
        rows.sort();
        rows
    };
    assert_eq!(labels(&compact), labels(&expr));
    assert_eq!(table(&compact, "amino_acid_models").len(), 54);
    assert_eq!(table(&compact, "metrics_cv").len(), 54);
    assert_eq!(table(&compact, "prediction_cv").len(), 180);
    assert_eq!(table(&compact, "pairwise_comparisons").len(), 18);
    assert_eq!(table(&compact, "condition_metrics").len(), 36);
    assert_eq!(table(&compact, "study_summary").len(), 12);
    assert_eq!(
        table(&compact, "selection")
            .iter()
            .filter(|r| r["status"] == "insufficient_groups")
            .count(),
        18
    );
    for row in table(&compact, "amino_acid_models")
        .iter()
        .filter(|r| r["condition"] == "one")
    {
        if row["fold_id"].starts_with("1-") {
            assert_eq!(row["training_samples"], "2");
            assert_eq!(number(row, "lambda_ratio"), 0.2);
        }
    }
    let pred = table(&compact, "prediction_cv");
    for m in table(&compact, "metrics_cv") {
        let matches = pred
            .iter()
            .filter(|r| r["fold_id"] == m["fold_id"] && r["condition"] == m["condition"])
            .collect::<Vec<_>>();
        assert_eq!(matches.len().to_string(), m["n_validation"]);
        let brier = matches
            .iter()
            .map(|r| (number(r, "prob") - number(r, "true_label")).powi(2))
            .sum::<f64>()
            / matches.len() as f64;
        assert!((brier - number(&m, "brier")).abs() < 1e-14);
    }
}

#[test]
fn repeated_plans_use_their_own_holdouts_and_keep_one_class_auc_blank() {
    let d = fixture();
    let p = d.path();
    fs::write(
        p.join("plan.tsv"),
        "fold_id\ttraining_group_ids\tvalidation_group_ids\nf1\tA\tB C\nf2\tA\tC\nf3\tA\tB\n",
    )
    .unwrap();
    let meta = p.join("metadata.tsv");
    fs::write(
        &meta,
        fs::read_to_string(&meta).unwrap().replace("c0\t0", "c0\t1"),
    )
    .unwrap();
    let arm = "  - {name: all, regularization: ridge, lambda: 0.1}";
    let dir = p.join("plan");
    amino::fit(
        &config(
            p,
            AA,
            "split: {strategy: plan, path: plan.tsv}\nwrite_feature_reports: false",
            arm,
        ),
        &dir,
    )
    .unwrap();
    let models = table(&dir, "amino_acid_models");
    assert_eq!(models.len(), 3);
    assert!(
        models[1..]
            .iter()
            .all(|r| number(r, "solve_seconds") == 0. && r["gram_seconds"].is_empty())
    );
    let scores = table(&dir, "metrics_cv");
    assert_eq!(
        scores
            .iter()
            .map(|r| r["n_validation"].as_str())
            .collect::<Vec<_>>(),
        ["7", "3", "4"]
    );
    assert!(scores[1]["roc_auc"].is_empty() && scores[1]["mcc"].is_empty());
    let pred = table(&dir, "prediction_cv");
    for r in &pred[7..] {
        assert_eq!(r["group_id"], if r["fold_id"] == "f2" { "C" } else { "B" });
        assert_eq!(
            r["prob"],
            pred[..7]
                .iter()
                .find(|v| v["sample_id"] == r["sample_id"])
                .unwrap()["prob"]
        );
    }
    assert!(!dir.join("selection.tsv").exists());
    assert!(
        amino::fit(
            &config(p, AA, "study: {training_group_counts: [1]}", arm),
            &p.join("bad")
        )
        .is_err()
    );
}

#[test]
fn study_defaults_select_grids_and_replay_compressed_plans() {
    let d = fixture();
    let p = d.path();
    let arm = "  - {name: all, regularization: ridge, lambda: [0.1, 1]}";
    let dir = p.join("grid");
    let cfg = config(
        p,
        AA,
        "split: {strategy: logo}\nstudy: {training_group_counts: [2], repeats: 2}",
        arm,
    );
    fs::write(
        &cfg,
        fs::read_to_string(&cfg)
            .unwrap()
            .replace("output_compression: none", "output_compression: zstd"),
    )
    .unwrap();
    amino::fit(&cfg, &dir).unwrap();
    let replay = p.join("replay");
    let cfg = config(
        p,
        AA,
        "split: {strategy: plan, path: grid/plan.tsv.zst}\nmodel_selection: {}\nwrite_feature_reports: false",
        arm,
    );
    amino::fit(&cfg, &replay).unwrap();
    for name in ["metrics_cv", "prediction_cv", "selection", "inner_scores"] {
        let zipped = fs::File::open(dir.join(format!("{name}.tsv.zst"))).unwrap();
        assert_eq!(
            zstd::stream::decode_all(zipped).unwrap(),
            fs::read(replay.join(format!("{name}.tsv"))).unwrap()
        );
    }
}

#[test]
fn ratio_needs_a_positive_maximum_even_on_a_single_training_block() {
    let d = fixture();
    let p = d.path();
    fs::write(
        p.join("metadata.tsv"),
        "species\ttrait\tblock\na0\t0\tA\na1\t1\tA\nb0\t0\tB\nb1\t1\tB\n",
    )
    .unwrap();
    fs::write(
        p.join("tpm.tsv"),
        "species\torthogroup\ttpm\na0\tflat\t2\na1\tflat\t2\nb0\tflat\t2\nb1\tflat\t1\n",
    )
    .unwrap();
    let split =
        "split: {strategy: fixed_holdout, training_group_ids: [A], validation_group_ids: [B]}";
    let arm = "  - {name: test, regularization: lasso, feature_weighting: none, lambda_scale: ratio, lambda: 0.5}";
    let file = config(p, EXPR, split, arm);
    let err = Inputs::read(&file)
        .unwrap()
        .run(&p.join("ratio"))
        .unwrap_err();
    assert!(format!("{err:#}").contains("lambda_max"));
    let cfg = config(p, EXPR, split, &arm.replace("ratio", "absolute"));
    Inputs::read(&cfg)
        .unwrap()
        .run(&p.join("absolute"))
        .unwrap();
    for row in table(&p.join("absolute"), "prediction_cv") {
        assert_eq!(number(&row, "logit"), 0.);
        assert_eq!(number(&row, "prob"), 0.5);
    }
}

const HOLDOUT: &str =
    "split: {strategy: fixed_holdout, training_group_ids: [A, B], validation_group_ids: [C]}";
const ARMS_AA: &str =
    "  - {name: Ridge, regularization: ridge, lambda: 0.2, feature_weighting: site_cross}
  - {name: Elastic, regularization: elastic_net, alpha: 0.4, lambda_scale: ratio, lambda: 0.2}
  - {name: Lasso, regularization: lasso, lambda_scale: ratio, lambda: 0.2}
  - {name: Intercept, regularization: lasso, lambda: 1e6}";

#[test]
fn outer_importance_matches_final_and_detailed_og_reports() {
    let d = fixture();
    let p = d.path();
    for (input, mode) in [(EXPR, "expression"), (AA, "aa")] {
        let arm = if input == AA {
            "  - {name: R, regularization: ridge, lambda: 0.1, feature_weighting: site_cross}"
        } else {
            "  - {name: R, regularization: ridge, lambda: 0.1, feature_weighting: cross}"
        };
        let cfg = config(p, input, HOLDOUT, arm);
        let run = p.join(mode);
        let final_dir = p.join("final");
        let (dir, file, og) = if input == AA {
            amino::fit(&cfg, &run).unwrap();
            (&run, "orthogroup_importance", "orthogroup")
        } else {
            Inputs::read(&cfg).unwrap().run(&run).unwrap();
            Inputs::fit(&cfg, &final_dir).unwrap();
            (&final_dir, "feature_importance", "feature")
        };
        let rows = table(&run, "feature_importance_cv");
        let reference = table(dir, file);
        assert!(!rows.is_empty());
        assert_eq!(rows.len(), reference.len());
        for r in &rows {
            let other = reference.iter().find(|v| v[og] == r["feature"]).unwrap();
            assert!((number(r, "importance") - number(other, "importance")).abs() < 1e-12);
            if input == EXPR {
                for col in ["coefficient", "og_weight", "training_sd"] {
                    assert_eq!(r[col], other[col])
                }
            }
        }
        let disabled = p.join(format!("{mode}_off"));
        let cfg = config(p, input, &format!("{HOLDOUT}\ncv_importance: false"), arm);
        if input == AA {
            amino::fit(&cfg, &disabled).unwrap()
        } else {
            Inputs::read(&cfg).unwrap().run(&disabled).unwrap()
        }
        assert_eq!(
            table(&run, "prediction_cv"),
            table(&disabled, "prediction_cv")
        );
        assert!(!disabled.join("feature_stability.tsv").exists());
        assert!(!run.join("model.prm").exists());
    }
}

#[test]
fn compact_study_importance_counts_repeats_and_excludes_inner_candidates() {
    let d = fixture();
    let p = d.path();
    for (input, mode) in [(EXPR, "expression"), (AA, "aa")] {
        let out = p.join(mode);
        let cfg = config(
            p,
            input,
            &format!("{STUDY}cv_importance: true"),
            "  - {name: R, regularization: ridge, lambda: [1, 0.2]}",
        );
        if input == AA {
            amino::fit(&cfg, &out).unwrap()
        } else {
            Inputs::read(&cfg).unwrap().run(&out).unwrap()
        }
        assert!(!out.join("site_importance.tsv").exists());
        let detail = table(&out, "feature_importance_cv");
        let folds = table(&out, "study_folds");
        let summary = table(&out, "feature_stability");
        assert!(!summary.is_empty());
        for r in &summary {
            let mut values = vec![];
            for f in folds
                .iter()
                .filter(|f| f["training_group_count"] == r["training_group_count"])
            {
                let hit: Vec<_> = detail
                    .iter()
                    .filter(|v| v["fold_id"] == f["fold_id"] && v["feature"] == r["feature"])
                    .collect();
                assert!(hit.len() <= 1);
                values.push(hit.first().map_or(0., |v| number(v, "importance")));
            }
            assert_eq!(values.len(), 9);
            assert_eq!(r["n_folds"], "9");
            let mean = values.iter().sum::<f64>() / 9.;
            let sd = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 9.).sqrt();
            assert!((mean - number(r, "importance_mean")).abs() < 1e-13);
            assert!((sd - number(r, "importance_sd")).abs() < 1e-13);
            assert_eq!(
                number(r, "selection_frequency"),
                values.iter().filter(|&&v| v > 0.).count() as f64 / 9.
            );
        }
    }
}

fn target_config(p: &Path, input: &str) -> std::path::PathBuf {
    let cfg = p.join("target.yml");
    fs::write(&cfg,format!("output_compression: none\ncache: {{enabled: false}}\ndataset:\n  metadata: {{path: metadata.tsv, sample_id_col: species}}\n{input}\n")).unwrap();
    cfg
}

#[test]
fn reload_amino_models_matches_training_and_holdout_for_all_penalties() {
    let d = fixture();
    let p = d.path();
    let cfg = config(
        p,
        AA,
        &format!("{HOLDOUT}\nsave_model: true\nwrite_feature_reports: false"),
        ARMS_AA,
    );
    let run = p.join("fit");
    amino::fit(&cfg, &run).unwrap();
    let model = run.join("model.prm");
    let target = target_config(p, AA);
    amino::predict(&target, &model, &p.join("new")).unwrap();
    let pred = table(&p.join("new"), "prediction");
    assert_eq!(pred.len(), 44);
    let rows = table(&run, "amino_acid_predictions");
    assert_eq!(rows.len(), 40);
    for r in rows {
        let other = pred
            .iter()
            .find(|v| v["sample_id"] == r["sample_id"] && v["model_id"] == r["model_id"])
            .unwrap();
        assert!((number(&r, "logit") - number(other, "logit")).abs() < 1e-10);
        assert!((number(&r, "probability") - number(other, "prob")).abs() < 1e-10);
        if other["condition"] == "Intercept" {
            assert_eq!(other["model_sites"], "0")
        }
    }
    let mut bytes = fs::read(&model).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&model, bytes).unwrap();
    let error = amino::predict(&target, &model, &p.join("bad")).unwrap_err();
    assert!(error.to_string().contains("checksum"));
    assert!(!p.join("bad").exists());
}

#[test]
fn ordered_amino_scoring_matches_serial_across_og_batches() {
    let d = fixture();
    let p = d.path();
    for i in 3..=103 {
        fs::copy(p.join("og/OG1.fa"), p.join(format!("og/OG{i}.fa"))).unwrap();
    }
    let cfg = config(
        p,
        AA,
        &format!("{HOLDOUT}\nsave_model: true\nwrite_feature_reports: false"),
        "  - {name: Ridge, regularization: ridge, lambda: 0.2, feature_weighting: none}",
    );
    let fit = p.join("fit");
    amino::fit(&cfg, &fit).unwrap();
    let cfg = target_config(p, AA);
    let model = fit.join("model.prm");
    amino::predict(&cfg, &model, &p.join("serial")).unwrap();
    assert!(number(&table(&p.join("serial"), "coverage")[0], "matched_ogs") > 96.);
    fs::write(
        &cfg,
        format!("threads: 4\n{}", fs::read_to_string(&cfg).unwrap()),
    )
    .unwrap();
    amino::predict(&cfg, &model, &p.join("parallel")).unwrap();
    for name in ["prediction.tsv", "coverage.tsv"] {
        assert_eq!(
            fs::read(p.join("serial").join(name)).unwrap(),
            fs::read(p.join("parallel").join(name)).unwrap()
        );
    }
}

#[test]
fn automatic_targets_and_independent_tpm_mixtures_use_frozen_training_support() {
    let d = fixture();
    let p = d.path();
    fs::write(p.join("metadata.tsv"),"species\ttrait\tblock\na0\t0\tA\na1\t1\tA\nb0\t0\tB\nb1\t1\tB\nmix\t\t\nnovel\t1\tNA\ngap\t\t\n").unwrap();
    fs::write(
        p.join("og/OG1.fa"),
        ">a0\nA\n>a1\nC\n>b0\nA\n>b1\nC\n>mix_1\nA\n>mix_2\nW\n>novel\nW\n>gap\n-\n",
    )
    .unwrap();
    fs::write(p.join("og/OG2.fa"), ">a0\nA\n>a1\nC\n>b0\nA\n>b1\nC\n").unwrap();
    let header = "species\tsequence_id\ttpm\n";
    let new_rows = "mix\tmix_1\t3\nmix\tmix_2\t1\nnovel\tnovel\t1\ngap\tgap\t1\n";
    fs::write(
        p.join("seq.tsv"),
        format!("{header}a0\ta0\t1\na1\ta1\t1\nb0\tb0\t1\nb1\tb1\t1\n{new_rows}"),
    )
    .unwrap();
    let input = "  amino_acid: {alignment_dir: og, aggregation: tpm_weighted_frequency, sequence_tpm_path: seq.tsv}";
    let fit = p.join("fit");
    let cfg = config(
        p,
        input,
        "cache: {enabled: false}",
        "  - {name: R, regularization: ridge, lambda: 0.2}",
    );
    amino::fit(&cfg, &fit).unwrap();
    let model = fit.join("model.prm");
    let auto = table(&fit, "prediction");
    assert_eq!(auto.len(), 3);
    assert_eq!(table(&fit, "targets")[1]["pool"], "external_test");
    assert_eq!(auto[0]["partial_sites"], "1");
    assert_eq!(auto[0]["supported_sites"], "1");
    assert_eq!(auto[1]["novel_only_sites"], "1");
    assert_eq!(auto[2]["missing_sites"], "2");
    let intercept = number(&table(&fit, "amino_acid_models")[0], "intercept");
    let train = number(&table(&fit, "amino_acid_predictions")[0], "logit");
    assert!(
        (number(&auto[0], "logit") - intercept - 0.75 * (train - intercept) / 2.).abs() < 1e-11
    );
    assert_eq!(number(&auto[1], "logit"), intercept);
    assert_eq!(number(&auto[2], "logit"), intercept);
    fs::write(p.join("metadata.tsv"), "species\nmix\nnovel\ngap\n").unwrap();
    fs::write(p.join("seq.tsv"), format!("{header}{new_rows}")).unwrap();
    fs::write(
        p.join("og/OG1.fa"),
        ">mix_1\nA\n>mix_2\nW\n>novel\nW\n>gap\n-\n",
    )
    .unwrap();
    fs::remove_file(p.join("og/OG2.fa")).unwrap();
    let wrong = target_config(p, AA);
    assert!(
        amino::predict(&wrong, &model, &p.join("wrong"))
            .unwrap_err()
            .to_string()
            .contains("aggregation")
    );
    let cfg = target_config(p, input);
    amino::predict(&cfg, &model, &p.join("new")).unwrap();
    assert_eq!(table(&p.join("new"), "prediction"), auto);
    assert_eq!(table(&p.join("new"), "coverage")[0]["matched_ogs"], "1");
    fs::write(p.join("og/OG1.fa"), ">mix_1\nAA\n").unwrap();
    assert!(
        amino::predict(&cfg, &model, &p.join("bad"))
            .unwrap_err()
            .to_string()
            .contains("width")
    );
    fs::rename(p.join("og/OG1.fa"), p.join("og/unknown.fa")).unwrap();
    assert!(
        amino::predict(&cfg, &model, &p.join("empty"))
            .unwrap_err()
            .to_string()
            .contains("no model OGs")
    );
}

#[test]
fn stability_uses_average_positive_ranks_and_implicit_zeros() {
    let d = fixture();
    let p = d.path();
    fs::write(
        p.join("og/OG1.fa"),
        ">a0\nA\n>a1\nC\n>a2\nA\n>b0\nA\n>b1\nC\n>b2\nA\n>b3\nC\n",
    )
    .unwrap();
    fs::copy(p.join("og/OG1.fa"), p.join("og/OG2.fa")).unwrap();
    fs::write(
        p.join("og/OG3.fa"),
        ">a0\nA\n>a1\nC\n>a2\nA\n>b0\nA\n>b1\nC\n>b2\nA\n>b3\nC\n>c0\nA\n>c1\nC\n>c2\nC\n",
    )
    .unwrap();
    let cfg = config(
        p,
        AA,
        "split: {strategy: logo}\nwrite_feature_reports: false\ncv_importance: true",
        "  - {name: R, regularization: ridge, lambda: 0.2}",
    );
    let dir = p.join("out");
    amino::fit(&cfg, &dir).unwrap();
    let rows = table(&dir, "feature_stability");
    assert_eq!(rows.len(), 3);
    for r in rows.iter().filter(|r| r["feature"] != "OG3") {
        assert_eq!(r["retained_folds"], "1");
        assert_eq!(r["positive_folds"], "1");
        assert_eq!(number(r, "rank_mean"), 2.);
        assert_eq!(number(r, "rank_sd"), 0.);
        assert!((number(r, "importance_mean") - 1. / 9.).abs() < 1e-12);
        assert!((number(r, "importance_sd") - 2f64.sqrt() / 9.).abs() < 1e-12);
    }
}

#[test]
fn save_only_final_refits_or_explicit_holdout_grid_points() {
    let d = fixture();
    let p = d.path();
    let arm = "  - {name: R, regularization: ridge, lambda: [1, 0.2]}";
    for (id, opts, n) in [
        (
            "final",
            "model_selection: {inner_cv_strategy: logo}\nfinal_fit: {predict: false}".to_owned(),
            1,
        ),
        ("grid", format!("{HOLDOUT}\nsave_model: true"), 2),
    ] {
        let run = p.join(id);
        let cfg = config(p, AA, &opts, arm);
        amino::fit(&cfg, &run).unwrap();
        assert!(!run.join("prediction.tsv").exists());
        assert_eq!(table(&run, "amino_acid_models").len(), n);
        let dest = run.join("new");
        amino::predict(&target_config(p, AA), &run.join("model.prm"), &dest).unwrap();
        assert_eq!(table(&dest, "coverage").len(), n);
        assert_eq!(table(&dest, "prediction").len(), 11 * n);
    }
    for opts in [
        "split: {strategy: logo}\nsave_model: true",
        "save_model: false\nfinal_fit: {predict: true}",
    ] {
        let cfg = config(p, AA, opts, arm);
        assert!(
            amino::fit(&cfg, &p.join("invalid"))
                .unwrap_err()
                .to_string()
                .contains("save_model")
        );
    }
}

#[test]
fn nested_amino_ridge_matches_recomputation_with_fold_specific_residues() {
    let d = fixture();
    let p = d.path();
    let mut metadata = String::from("species\ttrait\tblock\n");
    let mut fasta = String::new();
    // Each inner training set has 4 x 128 rows. Include a residue
    // unique to one block and a site that fails only some folds.
    for i in 0..768 {
        let block = i % 6;
        let y = (i / 6) % 2;
        metadata.push_str(&format!("s{i}\t{y}\tg{block}\n"));
        let a = if i % 17 == 0 {
            '-'
        } else if y == 1 {
            'C'
        } else {
            'A'
        };
        let b = if block == 0 { 'W' } else { a };
        let c = if block == 1 { '-' } else { a };
        fasta.push_str(&format!(">s{i}\n{a}{b}{c}\n"));
    }
    fs::write(p.join("metadata.tsv"), metadata).unwrap();
    for name in ["OG1.fa", "OG2.fa"] {
        fs::write(p.join("og").join(name), &fasta).unwrap();
    }
    let run = |mib| {
        let dir = p.join(format!("cache-{mib}"));
        let opts = format!(
            "split: {{strategy: logo}}\nwrite_feature_reports: false\nmodel_selection: {{lambda_search: fixed, cache_mib: {mib}}}"
        );
        let cfg = config(
            p,
            AA,
            &opts,
            "  - {name: R, regularization: ridge, feature_weighting: none, lambda: [20, 1]}",
        );
        amino::fit(&cfg, &dir).unwrap();
        dir
    };
    let reference = run(0);
    for mib in [1, 32] {
        let dir = run(mib);
        let a = table(&dir, "inner_scores");
        let b = table(&reference, "inner_scores");
        assert_eq!(a.len(), 60);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            for key in ["training_group_ids", "validation_group_ids", "lambda"] {
                assert_eq!(x[key], y[key]);
            }
            assert!((number(x, "score") - number(&y, "score")).abs() < 1e-11);
        }
        assert_eq!(
            table(&dir, "prediction_cv"),
            table(&reference, "prediction_cv")
        );
    }
}

#[test]
fn extensions_isolate_constraints_weightings_and_training_subsets() {
    let d = fixture();
    let p = d.path();
    for (mode, input, weighted) in [("expr", EXPR, "cross"), ("aa", AA, "site_cross")] {
        let arms = format!("  - {{name: plain, regularization: ridge, feature_weighting: none, lambda: [200, 100]}}
  - {{name: signed, regularization: lasso, feature_weighting: none, coefficient_constraint: nonnegative, lambda_scale: ratio, lambda: [1, 0.9]}}
  - {{name: weighted, regularization: elastic_net, feature_weighting: {weighted}, alpha: [0.2, 0.8], lambda_scale: ratio, lambda: [1, 0.9]}}
  - {{name: weighted_ridge, regularization: ridge, feature_weighting: {weighted}, lambda: [20, 10]}}
  - {{name: plain_again, regularization: lasso, feature_weighting: none, coefficient_constraint: nonpositive, lambda_scale: ratio, lambda: [1, 0.9]}}
  - {{name: absolute, regularization: lasso, feature_weighting: none, lambda: [0.2, 0.1]}}
  - {{name: subset, regularization: ridge, training_subset_col: representative, feature_weighting: {weighted}, lambda: [2, 1]}}");
        let run = |mib| {
            let dir = p.join(format!("{mode}-{mib}"));
            let opts = format!(
                "split: {{strategy: logo}}\nmodel_selection: {{lambda_search: auto, max_lambda_extensions: 2, cache_mib: {mib}}}"
            );
            let cfg = config(p, input, &opts, &arms);
            if input == EXPR {
                Inputs::read(&cfg).unwrap().run(&dir).unwrap();
            } else {
                amino::fit(&cfg, &dir).unwrap();
            }
            dir
        };
        let baseline = run(0);
        let cached = run(1);
        assert!(
            table(&cached, "selection")
                .iter()
                .any(|r| r["lambda_extension"] == "-2")
        );
        for name in [
            "selection",
            "inner_scores",
            "prediction_cv",
            "feature_stability",
        ] {
            assert_eq!(
                table(&cached, name),
                table(&baseline, name),
                "{mode} {name}"
            );
        }
    }
}

#[test]
fn lambda_search_defaults_to_fixed_and_respects_explicit_auto_in_both_modes() {
    let d = fixture();
    let p = d.path();
    let arms = "  - {name: ridge, regularization: ridge, lambda: [10, 1]}
  - {name: sparse, regularization: lasso, lambda_scale: ratio, lambda: [0.1, 0.5]}
  - {name: joint, regularization: elastic_net, alpha: [0.2, 0.8], lambda_scale: ratio, lambda: [0.5, 0.1]}
  - {name: only_alpha, regularization: elastic_net, alpha: [0.2, 0.8], lambda: 0.2}
  - {name: scalar, lambda: 0.4}";
    for (mode, input) in [("expr", EXPR), ("aa", AA)] {
        for (label, search) in [
            ("default", ""),
            ("auto", ", lambda_search: auto"),
            ("tiny", ", lambda_search: auto, cache_mib: 1"),
            ("uncached", ", lambda_search: auto, cache_mib: 0"),
            ("fixed", ", lambda_search: fixed"),
        ] {
            let dir = p.join(format!("{mode}-{label}"));
            let opts = format!(
                "split: {{strategy: logo}}\nmodel_selection: {{max_lambda_extensions: 1{search}}}"
            );
            let file = config(p, input, &opts, arms);
            if input == EXPR {
                Inputs::read(&file).unwrap().run(&dir).unwrap();
            } else {
                amino::fit(&file, &dir).unwrap();
            }
            let rows = table(&dir, "selection");
            let inner = table(&dir, "inner_scores");
            let key = if input == EXPR { "fit_id" } else { "fold_id" };
            assert_eq!(rows.iter().filter(|r| r["selected"] == "true").count(), 15);
            assert_eq!(inner.len(), 2 * (rows.len() - 3));
            for r in &rows {
                let v = number(r, "lambda_value");
                let step = r["lambda_extension"].parse::<i32>().unwrap();
                assert!(step.abs() <= 1);
                if r["condition"] == "scalar" || r["condition"] == "only_alpha" {
                    assert_eq!(r["lambda_search_status"], "fixed");
                    assert_eq!(v, if r["condition"] == "scalar" { 0.4 } else { 0.2 });
                }
                if r["lambda_scale"] == "ratio" {
                    assert!(v <= 1.);
                }
                if r["status"] == "cv" {
                    let mut scores = vec![];
                    for s in &inner {
                        if s["condition"] == r["condition"]
                            && s[key] == r[key]
                            && s["alpha"] == r["alpha"]
                            && s["lambda_value"] == r["lambda_value"]
                        {
                            scores.push(number(s, "score"));
                            for g in s["validation_group_ids"].split_whitespace() {
                                assert!(r["training_group_ids"].split_whitespace().any(|t| t == g));
                                assert!(
                                    !s["training_group_ids"].split_whitespace().any(|t| t == g)
                                );
                            }
                        }
                    }
                    assert_eq!(scores.len(), 2);
                    assert!((scores.iter().sum::<f64>() / 2. - number(r, "mean")).abs() < 1e-12);
                }
            }
            if matches!(label, "default" | "fixed") {
                assert_eq!(rows.len(), 33);
                assert!(rows.iter().all(|r| r["lambda_search_status"] == "fixed"));
                assert!(
                    !rows
                        .iter()
                        .any(|r| r["lambda_scale"] == "ratio" && number(r, "lambda_value") == 1.)
                );
            } else {
                assert!(
                    rows.iter()
                        .any(|r| r["lambda_search_status"] == "lower_limit")
                );
                assert!(
                    rows.iter()
                        .any(|r| r["condition"] == "ridge" && r["lambda_extension"] == "-1")
                );
                assert!(
                    rows.iter()
                        .any(|r| r["condition"] == "joint" && r["lambda_extension"] == "-1")
                );
                assert_eq!(
                    rows.iter()
                        .filter(|r| r["lambda_scale"] == "ratio" && number(r, "lambda_value") == 1.)
                        .count(),
                    9
                );
            }
            if matches!(label, "fixed" | "tiny" | "uncached") {
                let reference = if label == "fixed" { "default" } else { "auto" };
                let expected = p.join(format!("{mode}-{reference}"));
                for name in ["selection", "inner_scores", "prediction_cv"] {
                    assert_eq!(table(&dir, name), table(&expected, name));
                }
            }
        }
        for invalid in [
            "lambda_search: typo",
            "max_lambda_extensions: 0",
            "cache_mib: 18446744073709551615",
        ] {
            let opts = format!("split: {{strategy: logo}}\nmodel_selection: {{{invalid}}}");
            let file = config(p, input, &opts, arms);
            if input == EXPR {
                assert!(Inputs::read(&file).is_err());
            } else {
                assert!(amino::fit(&file, &p.join("invalid")).is_err());
            }
        }
    }
}

#[test]
fn overlapping_elastic_net_extensions_match_isolated_runs() {
    let d = fixture();
    let p = d.path();
    // Different starting paths converge on the same lower decade. An
    // initially unseeded absolute path is repeated after the ratio paths.
    let arms = [
        "  - {name: absolute, regularization: elastic_net, alpha: 0.5, lambda: [0.2, 0.1]}",
        "  - {name: a, regularization: elastic_net, alpha: [0.2, 0.8], lambda_scale: ratio, lambda: [0.5, 0.1]}",
        "  - {name: b, regularization: elastic_net, alpha: [0.8, 0.2], lambda_scale: ratio, lambda: [0.7, 0.1]}",
        "  - {name: copy, regularization: elastic_net, alpha: 0.5, lambda: [0.2, 0.1]}",
        "  - {name: coarse, regularization: elastic_net, alpha: 0.5, lambda: {min: 0.1, max: 1, intervals_per_decade: 2}}",
        "  - {name: fine, regularization: elastic_net, alpha: 0.5, lambda: {min: 0.1, max: 1, intervals_per_decade: 5}}",
    ];
    for (mode, input) in [("expr", EXPR), ("aa", AA)] {
        let run = |name: &str, arms: &str, mib: usize| {
            let dir = p.join(format!("{mode}-{name}"));
            let opts = format!(
                "split: {{strategy: logo}}\nmodel_selection: {{lambda_search: auto, max_lambda_extensions: 2, cache_mib: {mib}}}"
            );
            let cfg = config(p, input, &opts, arms);
            if input == EXPR {
                Inputs::read(&cfg).unwrap().run(&dir).unwrap();
            } else {
                amino::fit(&cfg, &dir).unwrap();
            }
            dir
        };
        let shared = run("shared", &arms.join("\n"), 0);
        for (name, arm) in ["absolute", "a", "b", "copy", "coarse", "fine"]
            .into_iter()
            .zip(arms)
        {
            let single = run(name, arm, 1);
            for file in ["selection", "inner_scores"] {
                let mut rows = table(&shared, file);
                rows.retain(|r| r["condition"] == name);
                if file == "selection" && matches!(name, "a" | "b") {
                    assert!(rows.iter().any(|r| r["lambda_extension"] == "-1"));
                }
                assert_eq!(rows, table(&single, file), "{mode} {name} {file}");
            }
        }
    }
}
