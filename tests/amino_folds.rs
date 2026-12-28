use flate2::read::MultiGzDecoder;
use phenoradar::amino::{
    Store, prepare,
    transform::{BlockPlan, Partition, Site, SiteFilter},
};
use std::{fs, io::Read, path::PathBuf};
use tempfile::{TempDir, tempdir};

struct Fixture(TempDir);
const META: &str = "id\ttrait\tblock\tpair\nignored\tNA\tM\tp\na\t0\tA\tp\nb\t1\tA\tNA\nc\t0\tB\tp\nd\t1\tC\tNA\ne\t0\tC\tp\nf\t1\tC\tNA\nu\t1\tNA\tp\n";
const FASTA: &str = ">a\nAAG-\n>b\nAG--\n>c\nCAG-\n>d_one\nACGT\n>d_two\nTCGT\n>e\nTCGT\n>f\n-GGA\n>u\nSSSS\n>ignored\nQQQQ";
const FOLD: &str =
    "split: {strategy: fixed_holdout, training_group_ids: [A, B], validation_group_ids: [C]}";
impl Fixture {
    fn new() -> Self {
        let f = Self(tempdir().unwrap());
        fs::create_dir(f.p("og")).unwrap();
        f.put("meta.tsv", META);
        f.put("og/X.fa", FASTA);
        f.put("og/Y.fa", ">a\n--\n>f\nAC");
        f.configure("");
        f
    }
    fn p(&self, file: &str) -> PathBuf {
        self.0.path().join(file)
    }
    fn put(&self, file: &str, text: &str) {
        fs::write(self.p(file), text).unwrap();
    }
    fn configure(&self, extra: &str) {
        self.put(
            "config.yml",
            &format!(
                "dataset:
  metadata: {{path: meta.tsv, sample_id_col: id, trait_state_col: trait, split_group_col: block}}
  amino_acid: {{alignment_dir: og, aggregation: aa_frequency}}
{extra}
"
            ),
        );
    }
    fn run(&self, extra: &str, out: &str) {
        self.configure(&format!("output_compression: none\n{extra}"));
        prepare(&self.p("config.yml"), &self.p(out)).unwrap();
    }
    fn error(&self, extra: &str, msg: &str) {
        self.configure(extra);
        let e = prepare(&self.p("config.yml"), &self.p("fail")).unwrap_err();
        assert!(format!("{e:#}").contains(msg), "{e:#}");
    }
    fn table(&self, file: &str) -> Vec<csv::StringRecord> {
        csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .from_path(self.p(file))
            .unwrap()
            .records()
            .map(Result::unwrap)
            .collect()
    }
    fn means(&self, folder: &str) -> String {
        let mut data = String::new();
        MultiGzDecoder::new(
            fs::File::open(self.p(&format!("{folder}/amino_acid_site_means.tsv.gz"))).unwrap(),
        )
        .read_to_string(&mut data)
        .unwrap();
        data
    }
}
fn partition(t: &[usize], v: &[usize]) -> Partition {
    Partition {
        training: t.to_vec(),
        validation: v.to_vec(),
    }
}
fn groups() -> Vec<Vec<usize>> {
    vec![vec![1, 2], vec![3], vec![4, 5, 6]]
}
fn plan(sets: &[Partition]) -> BlockPlan {
    BlockPlan::new(&groups(), &[true; 8], sets, SiteFilter::default()).unwrap()
}

#[test]
fn learned_support_and_centered_missing_mass() {
    let f = Fixture::new();
    let x = Store::open(&f.p("config.yml")).unwrap().read(0).unwrap();
    let p = plan(&[partition(&[0, 1], &[2])]);
    let mut sites = vec![];
    let s = p
        .scan(&x, |_, site| {
            sites.push(site.clone());
            Ok(())
        })
        .unwrap();
    let r = &s[0];
    assert_eq!((r.callable_sites, r.retained_sites, r.features), (2, 2, 4));
    assert_eq!(
        (
            r.validation_observed,
            r.validation_partial,
            r.validation_novel_only
        ),
        (5, 1, 3)
    );
    assert_eq!(sites.len(), 2);
    let a = &sites[0];
    assert_eq!((a.position, a.known, a.observed), (0, 3, 3));
    assert_eq!(a.means[0], 2. / 3.);
    assert_eq!(a.means[1], 1. / 3.);
    let partial = a.center(&[(0, 0.5), (16, 0.5)]);
    assert_eq!(partial.known_mass, 0.5);
    assert!(partial.has_novel);
    assert!((partial.values[0] - 1. / 6.).abs() < 1e-15);
    assert_eq!(partial.values[1], -1. / 6.);
    assert_eq!(partial.values[16], 0.);
    assert_eq!(a.center(&[]).values, [0.; 20]);
    assert_eq!(a.center(&[(16, 1.)]).values, [0.; 20]);
    assert!((r.validation_sum_squares - (1. / 18. + 8. / 9.)).abs() < 1e-14);
    for site in &sites {
        let mut sums = [0.; 20];
        x.visit(|j, row, call| {
            if j == site.position && (1..=3).contains(&row) {
                let z = site.center(call);
                for a in site.residues() {
                    sums[a] += z.values[a];
                }
            }
        })
        .unwrap();
        assert!(sums.iter().all(|s| s.abs() < 1e-15));
    }
}

#[test]
fn same_training_sets_only_fit_once_but_score_separate_holdouts() {
    let f = Fixture::new();
    let x = Store::open(&f.p("config.yml")).unwrap().read(0).unwrap();
    let p = plan(&[
        partition(&[0], &[1]),
        partition(&[0], &[2]),
        partition(&[0, 1], &[]),
        partition(&[1, 0], &[2]),
    ]);
    assert_eq!(p.fit_count(), 2);
    assert_eq!(p.fit_id(0), p.fit_id(1));
    assert_eq!(p.fit_id(2), p.fit_id(3));
    let mut visits = [0; 2];
    let s = p
        .scan(&x, |i, _| {
            visits[i] += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(visits, [1, 2]);
    assert_eq!(s[0].validation_observed, 1);
    assert_eq!(s[1].validation_observed, 3);
    assert_eq!(s[2].validation_observed, 0);
    assert_eq!(s[3].validation_observed, 5);
}

#[test]
fn cli_subsets_change_training_only_and_diagnostics_do_not_drive_filtering() {
    let f = Fixture::new();
    f.put("subset.tsv", "id\nf\n");
    let extra = format!(
        "{FOLD}\nconditions: [{{name: All}}, {{name: Pair, training_subset_col: pair}}]\nwrite_site_means: true"
    );
    f.run(&extra, "audit");
    let rows = f.table("audit/amino_acid_folds.tsv");
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[0].iter().skip(3).take(9).collect::<Vec<_>>(),
        ["3", "3", "2", "2", "4", "1", "3", "1", "1"]
    );
    assert_eq!(
        rows[1].iter().skip(3).take(9).collect::<Vec<_>>(),
        ["2", "3", "3", "1", "2", "1", "1", "1", "0"]
    );
    let audit = f.means("audit");
    assert_eq!(audit.lines().count(), 7);
    assert!(audit.contains("Pair\t1\tX\t1\tA\t2\t0.5"));
    assert!(!audit.contains("\tT\t"));
    f.run(
        &format!(
            "{}\nthreads: 3\nprofile_samples: subset.tsv",
            extra.replace("means: true", "means: false")
        ),
        "plain",
    );
    assert_eq!(rows, f.table("plain/amino_acid_folds.tsv"));
    assert!(
        f.table("plain/amino_acid_inputs.tsv")
            .iter()
            .all(|r| &r[1] == "true" && &r[3] == "1")
    );
    assert!(!f.p("plain/amino_acid_site_means.tsv.gz").exists());
}

#[test]
fn heldout_mutation_cannot_affect_filter_or_means() {
    let f = Fixture::new();
    let extra = format!("{FOLD}\nwrite_site_means: true");
    f.run(&extra, "before");
    let first = f.means("before");
    f.put(
        "og/X.fa",
        ">a\nAAG-\n>b\nAG--\n>c\nCAG-\n>d_one\n----\n>f\n----\n>e\n----",
    );
    f.put("meta.tsv", &META.replace("d\t1", "d\t0"));
    f.run(&extra, "after");
    assert_eq!(first, f.means("after"));
    assert_eq!(&f.table("after/amino_acid_folds.tsv")[0][8], "6");
}

#[test]
fn threshold_boundary_uses_only_callable_rows_in_mean() {
    let f = Fixture::new();
    f.put("og/X.fa", ">a\nA\n>b\nA\n>c\nC\n>d_one\nD\n>e\n-\n>f\nN");
    let x = Store::open(&f.p("config.yml")).unwrap().read(0).unwrap();
    let fit = |fraction, states| {
        let p = BlockPlan::new(
            &[vec![1, 2, 3, 4, 5], vec![6]],
            &[true; 8],
            &[partition(&[0], &[1])],
            SiteFilter {
                min_sample_fraction: fraction,
                min_residue_states: states,
            },
        )
        .unwrap();
        let mut sites = Vec::<Site>::new();
        p.scan(&x, |_, s| {
            sites.push(s.clone());
            Ok(())
        })
        .unwrap();
        sites
    };
    let pass = fit(0.8, 3);
    assert_eq!(pass[0].observed, 4);
    assert_eq!(&pass[0].means[..3], &[0.5, 0.25, 0.25]);
    assert!(fit(0.80001, 2).is_empty());
    assert!(fit(0.8, 4).is_empty());
}

#[test]
fn split_replay_and_learning_curve_preserve_training_membership() {
    let f = Fixture::new();
    f.run(
        "split: {strategy: logo}\nstudy: {training_group_counts: [1,2], repeats: 2, seed: 2}",
        "study",
    );
    f.run(
        "split: {strategy: plan, path: study/plan.tsv}\nthreads: 2",
        "replay",
    );
    let rows = f.table("study/amino_acid_folds.tsv");
    assert_eq!(rows.len(), 12);
    assert_eq!(rows, f.table("replay/amino_acid_folds.tsv"));
    assert_eq!(f.table("study/study_folds.tsv").len(), 12);
    for strategy in ["group_kfold", "stratified_group_kfold"] {
        f.run(
            &format!("split: {{strategy: {strategy}, n_splits: 2}}"),
            strategy,
        );
        assert_eq!(
            f.table(&format!("{strategy}/amino_acid_folds.tsv")).len(),
            2
        );
    }
}

#[test]
fn invalid_splits_filters_and_empty_training_groups_are_rejected() {
    let f = Fixture::new();
    for (extra, msg) in [
        (
            "preprocess: {site_filter: {min_sample_fraction: 0}}",
            "min_sample_fraction",
        ),
        (
            "preprocess: {site_filter: {min_residue_states: 21}}",
            "min_residue_states",
        ),
        (
            "split: {strategy: fixed_holdout, training_group_ids: [A], validation_group_ids: [A]}",
            "overlapping",
        ),
        (
            "split: {strategy: fixed_holdout, training_group_ids: [A], validation_group_ids: [X]}",
            "no labeled",
        ),
        ("conditions: [{name: All}]", "split is required"),
    ] {
        f.error(extra, msg);
    }
    f.put("meta.tsv", &META.replace("B\tp", "B\tNA"));
    f.error(
        &format!("{FOLD}\nconditions: [{{name: pair, training_subset_col: pair}}]"),
        "no eligible",
    );
    let partitions = [partition(&[0], &[1])];
    for groups in [
        vec![vec![1], vec![1]],
        vec![vec![10], vec![2]],
        vec![vec![], vec![1]],
    ] {
        assert!(BlockPlan::new(&groups, &[true; 8], &partitions, SiteFilter::default()).is_err());
    }
}

#[test]
fn training_rare_states_survive_when_the_held_out_mass_is_large() {
    let f = Fixture::new();
    f.put("og/X.fa", ">a_main\nA\n>a_rare\nC\n>b\nA\n>c\nC");
    f.put("og/Y.fa", ">a_main\nA\n>c\nC");
    f.put(
        "tpm.tsv",
        "species\tsequence_id\ttpm\na\ta_main\t1\na\ta_rare\t1e-25\nb\tb\t1\nc\tc\t1",
    );
    f.configure("");
    let cfg = fs::read_to_string(f.p("config.yml")).unwrap();
    f.put(
        "config.yml",
        &cfg.replace("aggregation: aa_frequency", "sequence_tpm_path: tpm.tsv"),
    );
    let store = Store::open(&f.p("config.yml")).unwrap();
    let p = plan(&[partition(&[0], &[1]), partition(&[1], &[0])]);
    let mut sites = vec![];
    let s = p
        .scan(&store.read(0).unwrap(), |id, site| {
            sites.push((id, site.clone()));
            Ok(())
        })
        .unwrap();
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].0, 0);
    assert_eq!(sites[0].1.known, 3);
    assert_eq!(sites[0].1.means[1], 5e-26);
    assert_eq!(s[1].retained_sites, 0);
}

#[test]
fn profile_thresholds_change_without_invalidating_packed_inputs() {
    let f = Fixture::new();
    f.put("selected.tsv", "id\na\nc\nf\n");
    f.run("profile_samples: selected.tsv\npreprocess: {site_filter: {min_sample_fraction: 0.5, min_residue_states: 2}}","pass");
    f.run("profile_samples: selected.tsv\npreprocess: {site_filter: {min_sample_fraction: 0.5, min_residue_states: 3}}","reject");
    let before = f.table("pass/amino_acid_inputs.tsv");
    let after = f.table("reject/amino_acid_inputs.tsv");
    assert_eq!(&before[0][9], "2");
    assert_eq!(&after[0][9], "0");
    assert!(after.iter().all(|r| &r[1] == "true"));
}

#[test]
fn compressed_plan_replays_and_means_match_gzip() {
    let f = Fixture::new();
    f.run("", "warmup"); // Compare cache_hit under identical conditions.
    f.run(&format!("{FOLD}\nwrite_site_means: true"), "plain");
    f.configure(&format!("{FOLD}\nwrite_site_means: true"));
    prepare(&f.p("config.yml"), &f.p("compressed")).unwrap();
    let decode = |name: &str| {
        zstd::stream::decode_all(
            fs::File::open(f.p(&format!("compressed/{name}.tsv.zst"))).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(decode("amino_acid_site_means"), f.means("plain").as_bytes());
    f.run(
        "split: {strategy: plan, path: compressed/plan.tsv.zst}",
        "replay",
    );
    for name in [
        "plan",
        "amino_acid_folds",
        "amino_acid_inputs",
        "amino_acid_state_counts",
    ] {
        let expected = fs::read(f.p(&format!("plain/{name}.tsv"))).unwrap();
        assert_eq!(decode(name), expected);
        assert_eq!(
            fs::read(f.p(&format!("replay/{name}.tsv"))).unwrap(),
            expected
        );
    }
}
