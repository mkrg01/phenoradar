use flate2::{Compression, write::GzEncoder};
use phenoradar::amino::{ALPHABET, Store};
use std::{fs, io::Write, path::PathBuf, process::Command};
use tempfile::{TempDir, tempdir};

struct Fixture(TempDir);
impl Fixture {
    fn new() -> Self {
        let f = Self(tempdir().unwrap());
        fs::create_dir(f.p("alignments")).unwrap();
        for name in [
            "amino_acid.yml",
            "aa_samples.tsv",
            "sequence_tpm.tsv",
            "alignments/OG1.faa",
        ] {
            fs::copy(format!("examples/{name}"), f.p(name)).unwrap();
        }
        f
    }
    fn p(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }
    fn put(&self, name: &str, text: &str) {
        fs::write(self.p(name), text).unwrap();
    }
    fn change(&self, filename: &str, from: &str, to: &str) {
        let text = fs::read_to_string(self.p(filename)).unwrap();
        assert!(text.contains(from));
        self.put(filename, &text.replace(from, to));
    }
    fn config(&self, from: &str, to: &str) {
        self.change("amino_acid.yml", from, to);
    }
    fn read(&self) -> Store {
        Store::open(&self.p("amino_acid.yml")).unwrap()
    }
    fn error(&self, expected: &str) {
        let e = Store::open(&self.p("amino_acid.yml"))
            .err()
            .expect("should fail");
        assert!(format!("{e:#}").contains(expected), "{e:#}");
    }
    fn gzip(&self, name: &str) {
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&fs::read(self.p(name)).unwrap()).unwrap();
        fs::write(self.p(&format!("{name}.gz")), gz.finish().unwrap()).unwrap();
        fs::remove_file(self.p(name)).unwrap();
    }
    fn artifact(&self, kind: &str) -> PathBuf {
        fs::read_dir(self.p(".phenoradar-cache/amino-acid"))
            .unwrap()
            .flat_map(|entry| fs::read_dir(entry.unwrap().path()).unwrap())
            .map(|e| e.unwrap().path())
            .find(|p| p.file_name().unwrap().to_str().unwrap().starts_with(kind))
            .unwrap()
    }
}

type Calls = Vec<(usize, usize, Vec<(u8, f64)>)>;
fn calls(store: &Store, i: usize) -> Calls {
    let mut calls = vec![];
    store
        .read(i)
        .unwrap()
        .visit(|site, row, values| {
            calls.push((
                site,
                row,
                values
                    .iter()
                    .map(|&(a, v)| (ALPHABET[a as usize], v))
                    .collect(),
            ));
        })
        .unwrap();
    calls
}

#[test]
fn weighted_calls_and_gap_coordinates() {
    let f = Fixture::new();
    let x = f.read();
    assert_eq!(x.samples, ["s_1", "s2", "s3"]);
    assert_eq!(
        calls(&x, 0),
        vec![
            (0, 0, vec![(b'A', 0.75), (b'G', 0.25)]),
            (0, 1, vec![(b'A', 1.)]),
            (0, 2, vec![(b'C', 1.)]),
            (1, 0, vec![(b'C', 1.)]),
            (2, 0, vec![(b'D', 1.)]),
            (3, 0, vec![(b'D', 1.)]),
            (3, 2, vec![(b'K', 1.)]),
            (4, 1, vec![(b'Q', 1.)]),
            (4, 2, vec![(b'L', 1.)])
        ]
    );
    let p = &x.profiles[0];
    assert_eq!(
        (
            p.records,
            p.sites,
            p.missing,
            p.single,
            p.mixed,
            p.mixed_states
        ),
        (5, 5, 6, 8, 1, 2)
    );
    assert_eq!((p.passed_sites, p.passed_features), (1, 3));
    assert_eq!(&p.state_histogram[..4], &[0, 2, 2, 1]);
    assert_eq!(p.passed_histogram[3], 1);
    assert!(!p.cache_hit);
    assert!(x.read(1).is_err());
    let repeat = f.read();
    assert!(repeat.profiles[0].cache_hit);
    assert_eq!(calls(&x, 0), calls(&repeat, 0));
}

#[test]
fn gzip_and_shared_gene_across_ogs() {
    let f = Fixture::new();
    f.put("alignments/OG2.fa", ">s_1_b\nGW\n");
    for file in ["alignments/OG1.faa", "sequence_tpm.tsv", "aa_samples.tsv"] {
        f.gzip(file);
    }
    f.config(".tsv\n", ".tsv.gz\n");
    f.config("sequence_tpm.tsv  ", "sequence_tpm.tsv.gz  ");
    let x = f.read();
    assert_eq!(x.profiles[0].orthogroup, "OG1");
    assert_eq!(
        calls(&x, 1),
        vec![(0, 0, vec![(b'G', 1.)]), (1, 0, vec![(b'W', 1.)])]
    );
    f.change("alignments/OG2.fa", "GW", "-W");
    let y = f.read();
    assert!(y.profiles[0].cache_hit && !y.profiles[1].cache_hit);
    assert_eq!(y.profiles[1].single, 1);
}

#[test]
fn unweighted_and_scratch_only() {
    let f = Fixture::new();
    f.config("tpm_weighted_frequency", "aa_frequency");
    f.config("enabled: true", "enabled: false");
    fs::remove_file(f.p("sequence_tpm.tsv")).unwrap();
    let x = f.read();
    assert_eq!(
        calls(&x, 0)[0].2,
        vec![(b'A', 1. / 3.), (b'G', 1. / 3.), (b'T', 1. / 3.)]
    );
    assert!(!f.p(".phenoradar-cache").exists());
}

#[test]
fn read_only_profiles_never_change_compositions() {
    let f = Fixture::new();
    let before = f.read();
    f.put("train.tsv", "species\ns2\ns3\n");
    f.config("threads: 2", "profile_samples: train.tsv\nthreads: 1");
    let after = f.read();
    let p = &after.profiles[0];
    assert!(p.cache_hit);
    assert_eq!(
        (p.samples, p.mixed, p.passed_sites, p.passed_features),
        (2, 0, 2, 4)
    );
    assert_eq!(calls(&before, 0), calls(&after, 0));
    f.put("train.tsv", "species\nunknown\n");
    f.error("unknown profile sample");
}

#[test]
fn zstd_inputs_preserve_legacy_files_and_check_decoded_contents() {
    let f = Fixture::new();
    let expected = calls(&f.read(), 0);
    let raw = f.artifact("alignment-");
    let sites = f.artifact("sites-");
    let weights = f.artifact("weights-");
    assert_eq!(weights.extension().unwrap(), "bin");
    let decode = |path: &PathBuf| zstd::decode_all(fs::File::open(path).unwrap()).unwrap();
    let mut previous = Vec::new();
    for path in [&raw, &sites] {
        assert!(path.to_str().unwrap().ends_with(".bin.zst"));
        let bytes = decode(path);
        let old = path.with_extension("");
        fs::write(&old, &bytes).unwrap();
        fs::remove_file(path).unwrap();
        previous.push((path, old, bytes));
    }
    // Regenerate compressed entries without modifying the old files.
    let rebuilt = f.read();
    assert!(!rebuilt.profiles[0].cache_hit);
    assert_eq!(calls(&rebuilt, 0), expected);
    for (path, old, bytes) in previous {
        assert_eq!(fs::read(old).unwrap(), bytes);
        assert_eq!(decode(path), bytes);
    }
    // A valid frame can still carry data that fails the cache checksum.
    let mut damaged = decode(&sites);
    damaged[0] ^= 1;
    fs::write(&sites, zstd::encode_all(damaged.as_slice(), 1).unwrap()).unwrap();
    assert!(format!("{:#}", rebuilt.read(0).err().unwrap()).contains("checksum mismatch"));
    let repaired = f.read();
    assert!(!repaired.profiles[0].cache_hit);
    assert_eq!(calls(&repaired, 0), expected);
    assert!(f.read().profiles[0].cache_hit);
}

#[test]
fn corruption_and_source_changes() {
    let f = Fixture::new();
    let original = calls(&f.read(), 0);
    for kind in ["weights", "alignment", "sites"] {
        fs::write(f.artifact(kind), b"broken").unwrap();
    }
    let x = f.read();
    assert!(!x.profiles[0].cache_hit);
    assert_eq!(calls(&x, 0), original);
    f.change("sequence_tpm.tsv", "s_1_a\t3", "s_1_a\t1");
    let y = f.read();
    assert!(!y.profiles[0].cache_hit);
    assert_eq!(calls(&y, 0)[0].2[0].1, 0.5);
    f.change("aa_samples.tsv", "s2\ns3", "s3\ns2");
    assert_eq!(calls(&f.read(), 0)[1].2[0].0, b'C');
    f.config("tpm_weighted_frequency", "aa_frequency");
    assert!(!f.read().profiles[0].cache_hit);
}

#[test]
fn invalid_inputs_fail_before_publication() {
    for (text, err) in [
        ("AC\n", "before FASTA"),
        (">\nG\n", "empty FASTA"),
        (">s2\n", "empty sequence"),
        (">s2\nG\n>s2\nA", "duplicate FASTA"),
        (">s2\nGA\n>s3\nA", "unequal"),
        (">s2\n%", "invalid sequence"),
        (">s9\nG", "no matching sample"),
    ] {
        let f = Fixture::new();
        f.put("alignments/OG1.faa", text);
        f.error(err);
    }
    let f = Fixture::new();
    f.put("alignments/OG1.fasta", ">s2\nG");
    f.error("duplicate orthogroup");
    let f = Fixture::new();
    f.put("aa_samples.tsv", "species\ns\ns_1\ns2\ns3\n");
    f.error("ambiguous sample");
    for (to, err) in [
        ("s2\ts2\t1\ns2\ts2\t2", "duplicate sequence TPM"),
        ("s3\ts2\t1", "missing sequence TPM"),
        ("s2\ts2\tNaN", "invalid TPM"),
        ("s2\ts2\t-1", "invalid TPM"),
        ("s2\ts2\tinf", "invalid TPM"),
    ] {
        let f = Fixture::new();
        f.change("sequence_tpm.tsv", "s2\ts2\t1", to);
        f.error(err);
    }
}

#[test]
fn adaptive_columns_match_dense_reference_across_tiles() {
    let f = Fixture::new();
    f.config("tpm_weighted_frequency", "aa_frequency");
    let mut names = String::from("species\n");
    let mut fasta = String::new();
    let mut expected = vec![];
    for i in 0..85 {
        names.push_str(&format!("s{i}\n"));
        for r in 0..3 {
            fasta.push_str(&format!(">s{i}_{r}\n"));
            for j in 0..1025 {
                let c = if j < 510 || i >= [0, 1, 18, 30, 85][j % 5] || r == 1 && j % 2 == 0 {
                    b'-'
                } else {
                    ALPHABET[(i + j + r) % 20]
                };
                fasta.push(c as char);
            }
            fasta.push('\n');
        }
    }
    for j in 510..1025 {
        for i in 0..[0, 1, 18, 30, 85][j % 5] {
            let mut indices = vec![(i + j) % 20, (i + j + 2) % 20];
            if j % 2 != 0 {
                indices.push((i + j + 1) % 20);
            }
            indices.sort();
            let n = indices.len() as f64;
            expected.push((
                j,
                i,
                indices.iter().map(|&idx| (ALPHABET[idx], 1. / n)).collect(),
            ));
        }
    }
    f.put("aa_samples.tsv", &names);
    f.put("alignments/OG1.faa", &fasta);
    let x = f.read();
    assert_eq!(calls(&x, 0), expected);
    let p = &x.profiles[0];
    assert!(p.packed_bytes < p.dense_bytes.min(p.bitmap_bytes).min(p.list_bytes));
}

#[test]
fn cli_can_prepare_without_trait_labels() {
    let f = Fixture::new();
    let output = Command::new(env!("CARGO_BIN_EXE_phenoradar"))
        .arg("prepare-aa")
        .arg("-c")
        .arg(f.p("amino_acid.yml"))
        .arg("--out")
        .arg(f.p("out"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    assert!(f.p("out/amino_acid_inputs.tsv.zst").exists());
    assert!(f.p("out/timing.tsv.zst").exists());
}

#[test]
fn concurrent_readers_publish_consistent_artifacts() {
    let f = Fixture::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| calls(&f.read(), 0)))
            .collect();
        let expected = calls(&f.read(), 0);
        for h in handles {
            assert_eq!(h.join().unwrap(), expected);
        }
    });
    assert!(f.read().profiles[0].cache_hit);
}

#[test]
fn wide_axis_and_zero_tpm_og() {
    let f = Fixture::new();
    let mut samples = String::from("species\ns_1\ns2\n");
    for i in 0..65535 {
        samples.push_str(&format!("x{i}\n"));
    }
    samples.push_str("s3\n");
    f.put("aa_samples.tsv", &samples);
    f.put("alignments/OG2.fa", ">s_1_c\nAA\n");
    let x = f.read();
    assert_eq!(calls(&x, 0)[2].1, 65537);
    assert_eq!(x.profiles[1].missing, 65538 * 2);
    assert!(calls(&x, 1).is_empty());
    assert_eq!(x.profiles[1].state_histogram[0], 2);
}
