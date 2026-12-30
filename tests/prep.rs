//! Versioned inputs, with the same runs and copies through each public path.
use phenoradar::{
    amino::{ALPHABET, Store},
    pipeline::Inputs,
};
use std::{fs, path::Path, process::Command};
use tempfile::{TempDir, tempdir};

const META: &str = "species\tC4\tphylogenetic_block_id
Plant_a_RUN1\t0\tA
Plant_a_RUN2\t0\tA
Plant_b_RUN3\t1\tA
Plant_c_RUN4\t0\tB
Plant_d_RUN5\t1\tB
";
const FASTA: &str = ">Plant_a_RUN1_g1 description tpm=0
A-
>Plant_a_RUN1_g2 tpm=250000
C-
>Plant_a_RUN2_g1 tpm=2e5
A-
>Plant_a_RUN2_g2 tpm=300000 other=3
C-
>Plant_b_RUN3_g1 tpm=1
GG
>Plant_c_RUN4_g1 tpm=2
AC
>Plant_d_RUN5_g1 tpm=3
GG
";
const TPM: &str = "species\torthogroup\ttpm
Plant_a_RUN1\tOG.1\t333333.333333
Plant_a_RUN1\tOG2\t666666.666667
Plant_a_RUN2\tOG.1\t1000000
Plant_a_RUN2\tOG2\t0
Plant_b_RUN3\tOG.1\t1000000
Plant_c_RUN4\tOG.1\t200000
Plant_c_RUN4\tOG2\t800000
Plant_d_RUN5\tOG.1\t1000000
";
const CONTRACT: &str = r#"{"other":42,
    "phenoradar_inputs":{
    "version":2,
    "sample_key":"species",
    "metadata":"metadata/species_metadata.tsv.zst",
    "orthogroup_expression":"orthogroups/expression/tpm.tsv.zst",
    "normalization":"rescaled_over_mapped_targets",
    "alignments":"orthogroups/alignments/{orthogroup}.faa.zst",
    "sequence_weight":"tpm",
    "weight_source":"original_target_tpm"
}}"#;
const TRAIN: &str = "prep_run: inputs
dataset:
  metadata: {trait_state_col: C4}
conditions:
  - {name: ridge, regularization: ridge, lambda: 0.1, feature_weighting: none}
output_compression: none
";
const OG: &str = "inputs/orthogroups/alignments/OG.1.faa.zst";

fn zst(p: &Path, s: &str) {
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    // Include concatenated frames, even across record boundaries.
    let (a, b) = s.as_bytes().split_at(s.len() / 2);
    let mut bytes = zstd::encode_all(a, 1).unwrap();
    bytes.extend(zstd::encode_all(b, 1).unwrap());
    fs::write(p, bytes).unwrap();
}

fn fixture() -> TempDir {
    let tmp = tempdir().unwrap();
    let p = tmp.path();
    zst(&p.join(OG), FASTA);
    zst(&p.join("inputs/metadata/species_metadata.tsv.zst"), META);
    zst(&p.join("inputs/orthogroups/expression/tpm.tsv.zst"), TPM);
    fs::write(p.join("inputs/run.json"), CONTRACT).unwrap();
    fs::write(p.join("config.yml"), TRAIN).unwrap();
    fs::write(p.join("prepare.yml"), "prep_run: inputs/run.json\n").unwrap();
    tmp
}

fn cli(p: &Path, args: &[&str], ok: bool) -> String {
    let x = Command::new(env!("CARGO_BIN_EXE_phenoradar"))
        .current_dir(p)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        x.status.success(),
        ok,
        "{args:?}: {}",
        String::from_utf8_lossy(&x.stderr)
    );
    String::from_utf8(if ok { x.stdout } else { x.stderr }).unwrap()
}

#[test]
fn distinct_runs_explicit_zero_and_no_second_normalization() {
    let tmp = fixture();
    for _ in 0..2 {
        let x = Inputs::read(&tmp.path().join("config.yml")).unwrap();
        assert_eq!(x.samples[0].id, "Plant_a_RUN1");
        assert_eq!(x.samples[1].id, "Plant_a_RUN2");
        assert_eq!(x.samples[0].group, x.samples[1].group);
        assert_eq!(x.data.names, ["OG.1", "OG2"]);
        assert_eq!(x.data.columns[0][0], 333333.333333);
        let col = &x.data.columns[1];
        assert_eq!(col[1], 0.);
        assert!(col.is_recorded(1));
        assert!(!col.is_recorded(2));
        assert_eq!(x.data.recorded, [2, 2, 1, 2, 1]);
    }
}

fn calls(store: &Store) -> Vec<(usize, u8, f64)> {
    let mut got = vec![];
    store
        .read(0)
        .unwrap()
        .visit(|j, i, row| {
            if j == 0 {
                for &(a, w) in row {
                    got.push((i, ALPHABET[a as usize], w));
                }
            }
        })
        .unwrap();
    got
}

#[test]
fn per_copy_tpm_isolated_from_uniform_and_explicit_table_caches() {
    let tmp = fixture();
    let p = tmp.path();
    let cfg = p.join("prepare.yml");
    let read = || Store::open(&cfg).unwrap();
    let first = read();
    assert_eq!(first.profiles[0].orthogroup, "OG.1");
    let expected = vec![
        (0, b'C', 1.),
        (1, b'A', 0.4),
        (1, b'C', 0.6),
        (2, b'G', 1.),
        (3, b'A', 1.),
        (4, b'G', 1.),
    ];
    assert_eq!(calls(&first), expected);
    assert!(read().profiles[0].cache_hit);
    fs::write(
        &cfg,
        "prep_run: inputs\ndataset: {amino_acid: {aggregation: aa_frequency}}\n",
    )
    .unwrap();
    let unit = read();
    assert!(!unit.profiles[0].cache_hit);
    assert_eq!(calls(&unit)[0], (0, b'A', 0.5));
    let mut weights = String::from("species\tsequence_id\ttpm\n");
    for line in FASTA.lines().filter_map(|s| s.strip_prefix('>')) {
        let id = line.split_whitespace().next().unwrap();
        weights.push_str(&format!(
            "{}\t{id}\t{}\n",
            id.rsplit_once('_').unwrap().0,
            if id.ends_with("g2") { 0 } else { 1 }
        ));
    }
    zst(&p.join("external.tsv.zst"), &weights);
    fs::write(&cfg,"dataset:\n  metadata: {path: inputs/metadata/species_metadata.tsv.zst, sample_id_col: species}\n  amino_acid: {alignment_dir: inputs/orthogroups/alignments, sequence_tpm_path: external.tsv.zst}\n").unwrap();
    let old = read();
    assert!(!old.profiles[0].cache_hit);
    assert_eq!(calls(&old)[0], (0, b'A', 1.));
    fs::write(&cfg, "prep_run: inputs\n").unwrap();
    assert_eq!(calls(&read()), expected);
}

#[test]
fn weighted_headers_reject_missing_duplicate_and_bad_tpm_including_zero_weight_copies() {
    for (header, reason) in [
        ("note=no_tpm=1", "missing tpm="),
        ("tpm=0 tpm=1", "duplicate tpm="),
        ("tpm=", "invalid tpm="),
        ("tpm=-1", "nonnegative"),
        ("tpm=NaN", "finite"),
        ("tpm=inf", "finite"),
        ("tpm=1e999", "finite"),
    ] {
        let tmp = fixture();
        let p = tmp.path();
        zst(&p.join(OG), &FASTA.replacen("tpm=0", header, 1));
        let error = Store::open(&p.join("prepare.yml")).err().unwrap();
        let error = format!("{error:#}");
        assert!(
            error.contains(reason) && error.contains("Plant_a_RUN1_g1"),
            "{error}"
        );
        fs::write(
            p.join("prepare.yml"),
            "prep_run: inputs\ndataset: {amino_acid: {aggregation: aa_frequency}}\n",
        )
        .unwrap();
        Store::open(&p.join("prepare.yml")).unwrap();
    }
}

#[test]
fn v2_training_validation_prediction_and_replay_allow_both_modes() {
    for mode in ["expression", "amino_acid"] {
        let tmp = fixture();
        let p = tmp.path();
        let config = format!("feature_mode: {mode}\n{TRAIN}figures: {{enabled: false}}\n");
        fs::write(p.join("config.yml"), &config).unwrap();
        // A manual alignment next to the exported files is outside the declared pattern.
        fs::write(
            p.join("inputs/orthogroups/alignments/stale.fa"),
            "not a FASTA",
        )
        .unwrap();
        let checked = cli(p, &["validate", "-c", "config.yml"], true);
        assert!(checked.contains("A\t2\t1"), "{checked}");
        cli(p, &["run", "-c", "config.yml", "--out", "run"], true);
        cli(p, &["inspect", "run", "--verify"], true);
        let inputs = fs::read_to_string(p.join("run/inputs.tsv")).unwrap();
        assert!(inputs.contains("prep_run\t") && inputs.contains("run.json"));
        assert!(!inputs.contains("stale.fa"));
        if mode == "amino_acid" {
            let m = fs::read_to_string(p.join("run/model/selected_site_sequence_map.tsv")).unwrap();
            assert!(m.contains("Plant_a_RUN1_g1\tA\t1\ttrue\t0.0\t0.0"), "{m}");
            assert!(
                m.contains("Plant_a_RUN2_g2\tC\t1\ttrue\t300000.0\t0.6"),
                "{m}"
            );
        }
        // The resolved file is self-contained with respect to the manifest.
        fs::write(p.join("targets.yml"),format!("feature_mode: {mode}\nprep_run: inputs/run.json\nruntime: {{execution_stage: predict}}\noutput_compression: none\nfigures: {{enabled: false}}\n")).unwrap();
        cli(
            p,
            &[
                "validate",
                "-c",
                "targets.yml",
                "--model",
                "run/model/model.prm",
            ],
            true,
        );
        cli(
            p,
            &[
                "predict",
                "-c",
                "targets.yml",
                "--model",
                "run/model/model.prm",
                "--out",
                "pred",
            ],
            true,
        );
        let pred = fs::read_to_string(p.join("pred/prediction/prediction.tsv")).unwrap();
        assert!(pred.contains("Plant_a_RUN1") && pred.contains("Plant_a_RUN2"));
        fs::remove_file(p.join("inputs/run.json")).unwrap();
        cli(p, &["validate", "-c", "run/resolved_config.yml"], true);
    }
}

#[test]
fn invalid_contract_and_conflicting_explicit_files_are_not_silently_mixed() {
    let tmp = fixture();
    let p = tmp.path();
    for (from, to, key) in [
        ("\"version\":2", "\"version\":3", "version"),
        ("original_target_tpm", "adjusted", "weight_source"),
        ("rescaled_over_mapped_targets", "other", "normalization"),
        (
            "metadata/species_metadata",
            "../metadata/species_metadata",
            "relative",
        ),
        ("{orthogroup}", "OG1", "alignments"),
    ] {
        fs::write(p.join("inputs/run.json"), CONTRACT.replace(from, to)).unwrap();
        let msg = Store::open(&p.join("prepare.yml")).err().unwrap();
        assert!(format!("{msg:#}").contains(key), "{msg:#}");
    }
    fs::write(p.join("inputs/run.json"), CONTRACT).unwrap();
    fs::write(
        p.join("config.yml"),
        TRAIN.replace("metadata: {", "metadata: {path: other.tsv, "),
    )
    .unwrap();
    assert!(cli(p, &["config", "-c", "config.yml"], false).contains("conflicts with prep_run"));
}

#[test]
fn truncated_streams_fail_in_both_modes() {
    let tmp = fixture();
    let p = tmp.path();
    for file in [OG, "inputs/orthogroups/expression/tpm.tsv.zst"] {
        let path = p.join(file);
        let bytes = fs::read(&path).unwrap();
        fs::write(path, &bytes[..bytes.len() - 1]).unwrap();
    }
    assert!(Inputs::read(&p.join("config.yml")).is_err());
    assert!(Store::open(&p.join("prepare.yml")).is_err());
}

#[test]
fn all_zero_tpm_does_not_fall_back_to_uniform_weights() {
    let tmp = fixture();
    let p = tmp.path();
    zst(&p.join(OG), &FASTA.replace("tpm=250000", "tpm=0"));
    let observed = calls(&Store::open(&p.join("prepare.yml")).unwrap());
    assert!(!observed.is_empty());
    assert!(observed.iter().all(|(sample, _, _)| *sample != 0));
}

#[test]
fn missing_block_ids_are_explained_without_substituting_another_column() {
    let tmp = fixture();
    let p = tmp.path();
    let metadata = META.replace("\tA\n", "\t\n").replace("\tB\n", "\tNA\n");
    zst(
        &p.join("inputs/metadata/species_metadata.tsv.zst"),
        &metadata,
    );
    for mode in ["expression", "amino_acid"] {
        fs::write(
            p.join("check.yml"),
            format!("feature_mode: {mode}\n{TRAIN}"),
        )
        .unwrap();
        let msg = cli(p, &["validate", "-c", "check.yml"], false);
        for part in ["5 samples", "C4", "0 of them", "phylogenetic_block_id"] {
            assert!(msg.contains(part), "{msg}");
        }
        if mode == "amino_acid" {
            // Input profiling needs neither a valid split nor fitted models.
            cli(
                p,
                &["prepare-aa", "-c", "check.yml", "--out", "inputs-only"],
                true,
            );
            assert!(p.join("inputs-only/amino_acid_inputs.tsv").is_file());
        }
    }
}

#[test]
fn validation_identifies_missing_and_duplicate_prep_columns_in_both_modes() {
    for (header, reason) in [
        ("family", "missing column"),
        (
            "phylogenetic_block_id\tphylogenetic_block_id",
            "duplicate column",
        ),
    ] {
        let tmp = fixture();
        let p = tmp.path();
        zst(
            &p.join("inputs/metadata/species_metadata.tsv.zst"),
            &META.replace("phylogenetic_block_id", header),
        );
        for mode in ["expression", "amino_acid"] {
            fs::write(
                p.join("check.yml"),
                format!("feature_mode: {mode}\n{TRAIN}"),
            )
            .unwrap();
            let msg = cli(p, &["validate", "-c", "check.yml"], false);
            for part in [
                "split_group_col",
                "species_metadata.tsv.zst",
                reason,
                "phylogenetic_block_id",
            ] {
                assert!(msg.contains(part), "{msg}");
            }
        }
    }
}
