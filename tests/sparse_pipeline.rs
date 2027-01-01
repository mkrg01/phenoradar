mod common;
use common::plain;
use phenoradar::{final_fit, pipeline::Inputs};
use std::{fs, path::Path};
use tempfile::{TempDir, tempdir};

const CFG: &str = include_str!("../examples/sparse.yml");

fn fixture(cfg: &str) -> TempDir {
    let dir = tempdir().unwrap();
    for file in ["metadata.tsv", "tpm.tsv", "new_tpm.tsv"] {
        fs::copy(Path::new("examples").join(file), dir.path().join(file)).unwrap();
    }
    fs::write(
        dir.path().join("predict.yml"),
        plain(include_str!("../examples/predict.yml")),
    )
    .unwrap();
    fs::write(dir.path().join("config.yml"), plain(cfg)).unwrap();
    dir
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
fn parallel_expression_paths_preserve_candidate_scores_and_order() {
    let dir = fixture(CFG);
    let p = dir.path();
    let config = p.join("config.yml");
    for threads in [1, 9] {
        fs::write(
            &config,
            plain(CFG).replace("threads: 2", &format!("threads: {threads}")),
        )
        .unwrap();
        Inputs::read(&config)
            .unwrap()
            .run(&p.join(threads.to_string()))
            .unwrap();
    }
    for name in ["inner_scores.tsv", "selection.tsv", "fits.tsv"] {
        assert_eq!(table(&p.join("1"), name), table(&p.join("9"), name));
    }
}

#[test]
fn shared_grid_selects_jointly_and_reloads_all_three_models() {
    let dir = fixture(CFG);
    let root = dir.path();
    let cfg = root.join("config.yml");
    let out = root.join("models");
    Inputs::fit(&cfg, &out).unwrap();
    let inputs = Inputs::read(&cfg).unwrap();
    inputs.tune(&root.join("tuning")).unwrap();
    let rows = table(&out, "selection.tsv");
    assert_eq!(rows, table(&root.join("tuning"), "selection.tsv"));
    assert_eq!(rows.len(), 15);
    let grid = table(&out, "inner_scores.tsv");
    assert_eq!(grid.len(), 45);
    for r in grid.iter().filter(|r| &r[10] != "ridge") {
        assert!(r[14].parse::<f64>().unwrap() <= 1e-9);
        assert!(r[16].parse::<f64>().unwrap() <= 1e-11);
    }
    let fits = table(&out, "fits_final.tsv");
    for f in &fits {
        let selected = rows
            .iter()
            .find(|r| r[0] == f[0] && &r[9] == "true")
            .unwrap();
        assert_eq!((&f[4], &f[14]), (&selected[5], &selected[11]));
        let score = selected[6].parse::<f64>().unwrap();
        assert!(
            rows.iter()
                .filter(|r| r[0] == f[0])
                .all(|r| score <= r[6].parse::<f64>().unwrap())
        );
        let mean = grid
            .iter()
            .filter(|r| r[0] == f[0] && r[7] == f[4] && r[11] == f[14])
            .map(|r| r[9].parse::<f64>().unwrap())
            .sum::<f64>()
            / 3.;
        assert!((mean - score).abs() < 1e-14);
    }
    assert_eq!(fits.len(), 3);
    let lasso = fits.iter().find(|f| &f[13] == "lasso").unwrap();
    // One coefficient is zero. Its OG must still participate in row L2.
    assert_eq!((&lasso[8], &lasso[16]), ("2", "1"));
    let pred = root.join("new");
    final_fit::predict(&root.join("predict.yml"), &out.join("model.prm"), &pred).unwrap();
    let replay = table(&pred, "prediction.tsv");
    let original = table(&out, "prediction.tsv");
    assert_eq!(original.len(), 3);
    for r in original {
        assert!(replay.contains(&r));
    }
    inputs.run(&root.join("cv")).unwrap();
    let cv = table(&root.join("cv"), "fits.tsv");
    assert_eq!(cv.len(), 9);
    for r in cv {
        assert_eq!(
            &r[9],
            match &r[12] {
                "ridge" => "primal",
                "elastic_net" => "dual_newton",
                "lasso" => "prox_newton",
                _ => unreachable!(),
            }
        );
    }
}

#[test]
fn elastic_net_defaults_to_dual_newton_and_allows_proximal_refits() {
    let implicit = CFG
        .lines()
        .filter(|line| !line.trim_start().starts_with("elastic_net:"))
        .collect::<Vec<_>>()
        .join("\n");
    for (config, method) in [
        (implicit, "dual_newton"),
        (
            CFG.replace("elastic_net: dual_newton", "elastic_net: prox_newton"),
            "prox_newton",
        ),
    ] {
        let dir = fixture(&config);
        let p = dir.path();
        let file = p.join("config.yml");
        let inputs = Inputs::read(&file).unwrap();
        inputs.run(&p.join("cv")).unwrap();
        Inputs::fit(&file, &p.join("final")).unwrap();
        for (dir, name, col) in [("cv", "fits.tsv", 9), ("final", "fits_final.tsv", 10)] {
            let rows = table(&p.join(dir), name);
            assert!(rows.iter().any(|r| &r[col + 3] == "elastic_net"));
            for row in rows {
                let expected = match &row[col + 3] {
                    "ridge" => "primal",
                    "elastic_net" => method,
                    "lasso" => "prox_newton",
                    _ => unreachable!(),
                };
                assert_eq!(&row[col], expected);
                let gap = row[col + 9].parse::<f64>().unwrap();
                let objective = row[col + 10].parse::<f64>().unwrap();
                let mass = row[col + 20].parse::<f64>().unwrap();
                let relative = row[col + 21].parse::<f64>().unwrap();
                assert!((0.0..=1e-11).contains(&gap) && (0.0..=1e-8).contains(&relative));
                assert_eq!(relative, gap / (objective / mass));
            }
        }
    }
}

#[test]
fn dual_newton_handles_nearly_pure_lasso_in_constrained_inner_folds() {
    let cfg = CFG.split("conditions:").next().unwrap();
    let dir = fixture(&format!(
        "{cfg}conditions:
  - name: near_lasso
    regularization: elastic_net
    alpha: 0.9999
    coefficient_constraint: nonpositive
    lambda: [0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001]
"
    ));
    let out = dir.path().join("cv");
    Inputs::read(&dir.path().join("config.yml"))
        .unwrap()
        .run(&out)
        .unwrap();
    let scores = table(&out, "inner_scores.tsv");
    assert_eq!(scores.len(), 36);
    for r in scores {
        assert!(r[14].parse::<f64>().unwrap() <= 1e-9);
        assert!(r[16].parse::<f64>().unwrap() <= 1e-11);
    }
    assert!(
        table(&out, "fits.tsv")
            .iter()
            .all(|r| &r[9] == "dual_newton")
    );
}

#[test]
fn nested_logo_shares_training_but_scores_each_holdout() {
    let dir = fixture(CFG);
    let out = dir.path().join("cv");
    Inputs::read(&dir.path().join("config.yml"))
        .unwrap()
        .run(&out)
        .unwrap();
    let scores = table(&out, "inner_scores.tsv");
    // Three possible training groups, two holdouts each, 15 candidates.
    assert_eq!(scores.len(), 3 * 2 * 15);
    let mut by_train = std::collections::BTreeMap::new();
    for r in &scores {
        let (job, held) = by_train
            .entry(&r[4])
            .or_insert_with(|| (&r[3], std::collections::BTreeSet::new()));
        assert_eq!(*job, &r[3]);
        assert_ne!(r[4], r[5]);
        held.insert(&r[5]);
    }
    assert_eq!(by_train.len(), 3);
    assert!(by_train.values().all(|(_, held)| held.len() == 2));
}

#[test]
fn fixed_signs_and_common_lambda_are_not_conflated() {
    let mut cfg = CFG.split("conditions:\n").next().unwrap().to_owned();
    cfg.push_str("conditions:\n");
    for dir in ["nonnegative", "nonpositive", "none"] {
        cfg.push_str(&format!("  - name: {dir}\n    regularization: lasso\n    lambda: 0.01\n    coefficient_constraint: {dir}\n"));
    }
    let dir = fixture(&cfg);
    let out = dir.path().join("out");
    Inputs::fit(&dir.path().join("config.yml"), &out).unwrap();
    let rows = table(&out, "feature_importance.tsv");
    for r in rows {
        let beta = r[3].parse::<f64>().unwrap();
        match &r[0] {
            "nonnegative" => assert!(beta >= 0.),
            "nonpositive" => assert!(beta <= 0.),
            _ => {}
        }
    }
    let pred = table(&out, "prediction.tsv");
    assert_ne!(pred[0][2], pred[1][2]);
}

#[test]
fn alpha_only_grids_use_cv_and_explicit_single_group_fallback() {
    let mut cfg = CFG.replace("lambda: [0.001, 0.01, 0.1]", "lambda: 0.02");
    cfg.push_str("\nstudy:\n  training_group_counts: [1, 2]\n");
    let dir = fixture(&cfg);
    let file = dir.path().join("config.yml");
    let err = Inputs::read(&file)
        .unwrap()
        .run(&dir.path().join("bad"))
        .unwrap_err();
    assert!(format!("{err:#}").contains("insufficient_groups_alpha"));
    fs::write(
        &file,
        plain(&cfg).replace(
            "# insufficient_groups_alpha: 0.5",
            "insufficient_groups_alpha: 0.5",
        ),
    )
    .unwrap();
    let out = dir.path().join("ok");
    Inputs::read(&file).unwrap().run(&out).unwrap();
    let rows = table(&out, "selection.tsv");
    for r in rows.iter().filter(|r| &r[3] == "insufficient_groups") {
        assert_eq!((&r[10], &r[11], &r[5]), ("elastic_net", "0.5", "0.02"));
    }
    assert!(rows.iter().any(|r| &r[3] == "cv"));
    assert!(rows.iter().any(|r| &r[3] == "insufficient_groups"));
}

#[test]
fn rejects_invalid_penalty_and_solver_settings() {
    for (from, to) in [
        ("alpha: [0.1, 0.5, 0.9]", "alpha: 1.01"),
        ("alpha: [0.1, 0.5, 0.9]", "alpha: -0.01"),
        ("alpha: [0.1, 0.5, 0.9]", "alpha: [0, -0.0]"),
        ("alpha: [0.1, 0.5, 0.9]", "alpha: [0.1, 0.1]"),
        ("alpha: [0.1, 0.5, 0.9]", ""),
        (
            "regularization: ridge\n",
            "regularization: ridge\n    coefficient_constraint: nonnegative\n",
        ),
        (
            "regularization: lasso\n",
            "regularization: lasso\n    alpha: 0.5\n",
        ),
        ("thresh: 1.0e-11", "thresh: 0"),
        ("relative_thresh: 1e-8", "relative_thresh: 0"),
        ("elastic_net: dual_newton", "elastic_net: bad"),
        ("maxit: 2000000", "maxit: 0"),
    ] {
        let dir = fixture(&CFG.replace(from, to));
        assert!(
            Inputs::read(&dir.path().join("config.yml")).is_err(),
            "{to}"
        );
    }
}

#[test]
fn expression_elastic_net_shares_weight_across_identical_ogs() {
    let count = 48;
    // Two balanced blocks, with a zero row and a unit-length positive
    // row in each. The target logits are -log(3) and +log(3).
    let norm = (count as f64).sqrt();
    let beta = 2. * 3f64.ln() / norm;
    let lambda = 0.5 / (norm * (0.98 + 0.02 * beta));
    let cfg = format!(
        "{}sparse_solver: {{maxit: 1000, thresh: 1e-13}}
conditions:
  - {{name: tied, regularization: elastic_net, alpha: 0.98, lambda: {lambda}}}
",
        CFG.split("sparse_solver:").next().unwrap()
    );
    let dir = fixture(&cfg);
    let root = dir.path();
    fs::write(
        root.join("metadata.tsv"),
        "species\ttrait\tblock\na0\t0\tA\na1\t1\tA\nb0\t0\tB\nb1\t1\tB\n",
    )
    .unwrap();
    let mut tpm = String::from("species\torthogroup\ttpm\n");
    for j in 0..count {
        for id in ["a", "b"] {
            tpm.push_str(&format!("{id}0\tOG{j}\t0\n{id}1\tOG{j}\t10\n"));
        }
    }
    fs::write(root.join("tpm.tsv"), tpm).unwrap();
    let out = root.join("fit");
    Inputs::fit(&root.join("config.yml"), &out).unwrap();
    let features = table(&out, "feature_importance.tsv");
    assert_eq!(features.len(), count);
    for f in features {
        assert!((f[3].parse::<f64>().unwrap() - beta).abs() < 1e-6);
    }
}

#[test]
fn weighted_extensions_match_with_small_full_and_disabled_caches() {
    use std::io::Write;
    let p = tempdir().unwrap();
    let root = p.path();
    let mut m = Vec::new();
    let mut x = Vec::new();
    writeln!(m, "species\ttrait\tblock").unwrap();
    writeln!(x, "species\torthogroup\ttpm").unwrap();
    // 96 training rows per inner fold, 768 positive scales and 128 zeros.
    // A 1 MiB cache fits fold transforms but not a full training + held pair.
    for i in 0..128 {
        writeln!(m, "s{i}\t{}\tg{}", i % 2, i / 32).unwrap();
        for j in 0..896 {
            let v = if j >= 768 {
                1
            } else if (i + j) % 2 == 0 {
                2 + j % 4
            } else {
                9 + i % 3
            };
            writeln!(x, "s{i}\tf{j}\t{v}").unwrap();
        }
    }
    fs::write(root.join("metadata.tsv"), m).unwrap();
    fs::write(root.join("tpm.tsv"), x).unwrap();
    let base = CFG.split_once("model_selection:").unwrap().0;
    let cfg = root.join("config.yml");
    fs::write(
        &cfg,
        format!(
            "{base}
output_compression: none
threads: 2
preprocess: {{clip_to_training_range: true}}
model_selection: {{lambda_search: auto, max_lambda_extensions: 2}}
conditions:
  - {{name: weighted, feature_weighting: cross, lambda: [100,10]}}
"
        ),
    )
    .unwrap();
    let mut inputs = Inputs::read(&cfg).unwrap();
    for (name, mib, log) in [
        ("off", 0, 0),
        ("partial", 1, 1),
        ("raw", 1, 0),
        ("full", 32, 1),
    ] {
        inputs.config.model_selection.cache_mib = Some(mib);
        inputs.config.log_cache_mib = log;
        inputs.tune(&root.join(name)).unwrap();
        for file in ["selection.tsv", "inner_scores.tsv"] {
            let expected = table(&root.join("off"), file);
            assert!(expected.len() > 2);
            assert_eq!(expected, table(&root.join(name), file));
        }
    }
}
