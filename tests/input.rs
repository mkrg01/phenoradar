use flate2::{Compression, write::GzEncoder};
use phenoradar::{data::CacheStatus::*, pipeline::Inputs};
use std::{fs, io::Write, path::PathBuf, process::Command};
use tempfile::{TempDir, tempdir};

struct Fixture(TempDir);
impl Fixture {
    fn new() -> Self {
        let f = Self(tempdir().unwrap());
        for name in ["expression.yml", "metadata.tsv", "tpm.tsv"] {
            fs::copy(format!("examples/{name}"), f.path(name)).unwrap();
        }
        f
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }
    fn config(&self, from: &str, to: &str) {
        let file = self.path("expression.yml");
        let old = fs::read_to_string(&file).unwrap();
        assert!(old.contains(from));
        fs::write(file, old.replace(from, to)).unwrap();
    }
    fn read(&self) -> Inputs {
        Inputs::read(&self.path("expression.yml")).unwrap()
    }
    fn bin(&self) -> PathBuf {
        let bins: Vec<_> = fs::read_dir(self.path(".phenoradar-cache"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect();
        assert_eq!(bins.len(), 1);
        bins[0].clone()
    }
}

fn same_matrix(a: &Inputs, b: &Inputs) {
    assert_eq!(a.data.names, b.data.names);
    assert_eq!(a.data.recorded, b.data.recorded);
    assert_eq!(a.samples.len(), b.samples.len());
    for (x, y) in a.data.columns.iter().zip(&b.data.columns) {
        for i in 0..a.samples.len() {
            assert_eq!(x[i].to_bits(), y[i].to_bits());
            assert_eq!(x.is_recorded(i), y.is_recorded(i));
        }
    }
}

#[test]
fn fixed_pseudocount_must_be_positive_and_finite() {
    for q in ["0", "-1", ".inf", ".nan"] {
        let f = Fixture::new();
        f.config("pseudocount: auto", &format!("pseudocount: {q}"));
        assert!(Inputs::read(&f.path("expression.yml")).is_err(), "{q}");
    }
}

#[test]
fn hit_reuses_only_raw_values() {
    let f = Fixture::new();
    let initial = f.read();
    assert_eq!(initial.cache_status, Created);
    f.config("lambda: 0.01", "lambda: 0.02");
    f.config("pseudocount: auto", "pseudocount: 50");
    f.config("threads: 2", "threads: 1");
    f.config("training_group_ids: [A, B]", "training_group_ids: [B, C]");
    f.config("validation_group_ids: [C]", "validation_group_ids: [A]");
    let meta = f.path("metadata.tsv");
    fs::write(
        &meta,
        fs::read_to_string(&meta).unwrap().replace("a0\t0", "a0\t1"),
    )
    .unwrap();
    let hit = f.read();
    assert_eq!(hit.cache_status, Hit);
    assert!(matches!(
        hit.config.preprocess.pseudocount,
        phenoradar::config::Pseudocount::Fixed(50.)
    ));
    assert!(hit.samples[0].positive);
    same_matrix(&initial, &hit);
    assert!(hit.data.columns[0].is_recorded(2));
    assert!(!hit.data.columns[2].is_recorded(9));
    f.config("enabled: true", "enabled: false");
    let direct = f.read();
    assert_eq!(direct.cache_status, Disabled);
    same_matrix(&hit, &direct);
}

#[test]
fn stale_source_and_changed_column_mapping_cannot_hit() {
    let f = Fixture::new();
    let p = f.path("tpm.tsv");
    let old = fs::read_to_string(&p).unwrap();
    let expanded = old
        .lines()
        .enumerate()
        .map(|(i, line)| format!("{line}\t{}\n", if i == 0 { "alt" } else { "8" }))
        .collect::<String>();
    fs::write(&p, &expanded).unwrap();
    assert_eq!(f.read().data.columns[0][0], 2.);
    // Replace with another file of identical length and modification time.
    let modified = fs::metadata(&p).unwrap().modified().unwrap();
    let other = f.path("replacement");
    fs::write(&other, expanded.replace("a0\tup\t2", "a0\tup\t5")).unwrap();
    fs::File::options()
        .write(true)
        .open(&other)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    fs::rename(&other, &p).unwrap();
    let changed = f.read();
    assert_eq!(changed.cache_status, Rebuilt);
    assert_eq!(changed.data.columns[0][0], 5.);
    f.config("value_col: tpm", "value_col: alt");
    let alt = f.read();
    assert_eq!(alt.cache_status, Created);
    assert_eq!(alt.data.columns[0][0], 8.);
    fs::remove_file(p).unwrap();
    assert!(Inputs::read(&f.path("expression.yml")).is_err());
}

#[test]
fn order_and_subset_are_part_of_the_key() {
    let f = Fixture::new();
    let first = f.read();
    let path = f.path("metadata.tsv");
    let s = fs::read_to_string(&path).unwrap();
    let mut lines = s.lines().collect::<Vec<_>>();
    lines.swap(1, 2);
    fs::write(path, lines.join("\n")).unwrap();
    let swapped = f.read();
    assert_eq!(swapped.cache_status, Created);
    assert_eq!(swapped.data.columns[0][0], first.data.columns[0][1]);
    f.config("[A, B]", "[B]");
    let subset = f.read();
    assert_eq!(subset.cache_status, Created);
    assert_eq!(subset.samples.len(), 7);
    same_matrix(&subset, &f.read());
}

#[test]
fn corrupt_and_interrupted_cache_rebuild_atomically() {
    let f = Fixture::new();
    let first = f.read();
    let file = f.bin();
    let bytes = fs::read(&file).unwrap();
    let mut checksum = bytes.clone();
    *checksum.last_mut().unwrap() ^= 1;
    let mut obsolete = bytes.clone();
    obsolete[7] ^= 1;
    let mut bad_size = bytes.clone();
    bad_size[80..88].fill(255);
    let mut trailing = bytes.clone();
    trailing.push(0);
    for invalid in [
        vec![],
        bytes[..bytes.len() / 2].to_vec(),
        checksum,
        obsolete,
        bad_size,
        trailing,
    ] {
        fs::write(&file, invalid).unwrap();
        let fixed = f.read();
        assert_eq!(fixed.cache_status, Rebuilt);
        same_matrix(&first, &fixed);
        assert_eq!(fs::read(&file).unwrap(), bytes);
    }
}

#[test]
fn unavailable_directory_and_disabled_cache_are_nonfatal() {
    let f = Fixture::new();
    f.config("enabled: true", "enabled: false");
    let direct = f.read();
    assert_eq!(direct.cache_status, Disabled);
    assert!(!f.path(".phenoradar-cache").exists());
    f.config("enabled: false", "enabled: true");
    f.config("directory: .phenoradar-cache", "directory: tpm.tsv");
    let fallback = f.read();
    assert_eq!(fallback.cache_status, Unavailable);
    same_matrix(&direct, &fallback);
}

#[test]
fn concurrent_cli_processes_share_one_complete_entry() {
    use std::process::Stdio;
    let f = Fixture::new();
    let children: Vec<_> = (0..4)
        .map(|n| {
            Command::new(env!("CARGO_BIN_EXE_phenoradar"))
                .current_dir(f.0.path())
                .args([
                    "run",
                    "--execution-stage",
                    "cv_only",
                    "-c",
                    "expression.yml",
                    "--out",
                    &format!("run{n}"),
                ])
                .stderr(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut created = 0;
    for (i, p) in children.into_iter().enumerate() {
        let result = p.wait_with_output().unwrap();
        let log = String::from_utf8(result.stderr).unwrap();
        assert!(result.status.success(), "{log}");
        match log.lines().find(|s| s.starts_with("TPM cache:")).unwrap() {
            "TPM cache: Created" => created += 1,
            "TPM cache: Hit" => (),
            _ => panic!("{log}"),
        }
        for tab in [
            "fits.tsv.zst",
            "training_samples.tsv.zst",
            "prediction_cv.tsv.zst",
        ] {
            assert_eq!(
                fs::read(f.path(&format!("run{i}/cv/{tab}"))).unwrap(),
                fs::read(f.path(&format!("run0/cv/{tab}"))).unwrap()
            );
        }
    }
    assert_eq!(created, 1);
    assert!(f.bin().exists());
}

fn gz(bytes: &[u8]) -> Vec<u8> {
    let mut z = GzEncoder::new(Vec::new(), Compression::fast());
    z.write_all(bytes).unwrap();
    z.finish().unwrap()
}

#[test]
fn serial_and_parallel_handle_multi_member_gzip_unordered_ids_and_duplicates() {
    let f = Fixture::new();
    let original = f.read();
    let mut text = "tpm\torthogroup\tspecies\r\n".to_owned();
    text.push_str(&"1\tunused\tother\r\n".repeat(300_000));
    for line in fs::read_to_string(f.path("tpm.tsv"))
        .unwrap()
        .lines()
        .skip(1)
    {
        let parts = line.split('\t').collect::<Vec<_>>();
        text.push_str(&format!("{}\t\"{}\"\t{}\r\n", parts[2], parts[1], parts[0]));
        text.push_str("2\tunused\tother\r\n");
    }
    text.push_str(&"0\tup\ta0\n".repeat(80));
    let (a, b) = text.as_bytes().split_at(123_457);
    let mut bytes = gz(a);
    bytes.extend(gz(b));
    f.config("path: tpm.tsv", "path: table.tsv.gz");
    f.config("enabled: true", "enabled: false");
    let path = f.path("table.tsv.gz");
    fs::write(&path, &bytes).unwrap();
    for (from, to) in [("threads: 2", "threads: 1"), ("threads: 1", "threads: 2")] {
        f.config(from, to);
        same_matrix(&original, &f.read());
    }
    fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    assert!(Inputs::read(&f.path("expression.yml")).is_err());
    // An early parser error must also release the producer.
    fs::write(
        path,
        gz(&[b"wrong header\n".as_slice(), text.as_bytes()].concat()),
    )
    .unwrap();
    assert!(Inputs::read(&f.path("expression.yml")).is_err());
}

#[test]
fn bitset_counts_match_dense_across_word_boundaries() {
    use phenoradar::{features, split};
    use std::fmt::Write as _;
    let f = Fixture::new();
    let mut meta = String::from("species\ttrait\tblock\tpair\trepresentative\n");
    let mut table = String::from("species\torthogroup\ttpm\n");
    // Include the 63/64 and 127/128 boundaries, unequal group sizes,
    // overlapping trait masks, and a partial word at the end.
    for i in 0..161 {
        let group = if i < 41 {
            "A"
        } else if i < 155 {
            "B"
        } else {
            "C"
        };
        writeln!(meta, "s{i}\t{}\t{group}\tp\tr", i % 2).unwrap();
    }
    for i in (0..161).rev() {
        writeln!(table, "s{i}\talways\t{}", 1 + i % 2).unwrap();
        if i % 3 != 0 {
            writeln!(table, "s{i}\tsome\t1").unwrap();
        }
        writeln!(table, "s{i}\tmixed\t{}", usize::from(i < 41 || i % 5 == 0)).unwrap();
    }
    fs::write(f.path("metadata.tsv"), meta).unwrap();
    fs::write(f.path("tpm.tsv"), table).unwrap();
    let original = f.read();
    let mut hit = f.read();
    assert_eq!(hit.cache_status, Hit);
    same_matrix(&original, &hit);
    let rows = split::group_rows(&hit.samples, &hit.folds).unwrap();
    let stats = features::summarize(&hit.data, &hit.samples, &rows, &hit.folds, 0).unwrap();
    let groups = &hit.folds[0].training;
    for threshold in [0.0, 0.2, 0.6, 0.61, 0.65, 0.7, 0.8, 1.] {
        hit.config.preprocess.min_nonzero_fraction = threshold;
        let fit = features::fit(&hit.data, &stats, groups, &hit.config.preprocess).unwrap();
        let expected = hit
            .data
            .columns
            .iter()
            .filter(|col| {
                [true, false].iter().any(|&state| {
                    let sum: f64 = groups
                        .iter()
                        .map(|g| {
                            let selected: Vec<_> = rows[g]
                                .iter()
                                .copied()
                                .filter(|&i| hit.samples[i].positive == state)
                                .collect();
                            selected.iter().filter(|&&i| col[i] > 0.).count() as f64
                                / selected.len() as f64
                        })
                        .sum();
                    sum + 1e-12 >= threshold * groups.len() as f64
                })
            })
            .count();
        assert_eq!(fit.transform.filtered, expected);
    }
}

#[test]
fn exact_values_and_missingness_survive_noncontiguous_duplicate_runs() {
    let f = Fixture::new();
    let file = f.path("tpm.tsv");
    let mut s = fs::read_to_string(&file).unwrap();
    s.push_str("c1\tcustom\t0\na0\tcustom\t0\nc1\tcustom\t1.25\n");
    for _ in 0..100 {
        s.push_str("a1\tcustom\t0.125\nc1\tcustom\t0.5\n");
    }
    fs::write(&file, &s).unwrap();
    let a = f.read();
    let b = f.read();
    same_matrix(&a, &b);
    let col = b.data.columns.last().unwrap();
    assert!(col.is_recorded(0));
    assert!(!col.is_recorded(2));
    assert_eq!(col[0], 0.);
    assert_eq!(col[1], 12.5);
    assert_eq!(col[8], 51.25);
    assert_eq!(b.data.recorded, [4, 4, 3, 3, 3, 3, 3, 2, 3, 2]);
    s.push_str("a1\tcustom\t1e308\na1\tcustom\t1e308\n");
    fs::write(&file, s).unwrap();
    assert!(Inputs::read(&f.path("expression.yml")).is_err());
}

#[test]
fn high_sample_indices_do_not_alias_low_indices() {
    use phenoradar::data::{Sample, expression};
    use std::fmt::Write as _;
    let f = Fixture::new();
    let mut text = String::from("species\torthogroup\ttpm\n");
    let samples: Vec<_> = (0..=65536)
        .map(|i| {
            writeln!(text, "s{i}\tg\t{i}").unwrap();
            Sample {
                id: format!("s{i}"),
                group: "A".into(),
                positive: false,
                eligible: vec![],
            }
        })
        .collect();
    let spec = f.read().config.dataset.orthogroup_tpm;
    fs::write(&spec.path, text).unwrap();
    let matrix = expression(&spec, &samples).unwrap();
    let col = &matrix.columns[0];
    assert_eq!(col[0], 0.);
    assert_eq!(col[65535], 65535.);
    assert_eq!(col[65536], 65536.);
    assert!(col.is_recorded(0));
}
