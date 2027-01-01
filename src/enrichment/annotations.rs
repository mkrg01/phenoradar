//! Collection-specific backgrounds. A known KO with no linked pathway is
//! eligible, whereas an OG with no accepted KO is outside the KEGG universe.
use super::Options;
use crate::data::{col, metadata_reader};
use anyhow::{Context, Result, bail, ensure};
use std::{collections::BTreeMap, path::Path};

#[derive(Default)]
pub(super) struct Collection {
    pub names: BTreeMap<String, String>,
    pub rows: BTreeMap<String, BTreeMap<String, f64>>,
    pub cell: bool,
    pub cpm: BTreeMap<String, BTreeMap<String, f64>>,
}
impl Collection {
    pub(super) fn add(&mut self, og: &str, term: &str) {
        let row = self.rows.entry(og.to_owned()).or_default();
        if !term.is_empty() {
            row.insert(term.to_owned(), 1.);
        }
    }
}

fn read<const N: usize>(
    path: &Path,
    columns: [&str; N],
    mut accept: impl FnMut([&str; N]) -> Result<()>,
) -> Result<()> {
    let mut r = metadata_reader(path)?;
    let mut index = [0; N];
    for (i, k) in columns.iter().enumerate() {
        index[i] = col(r.headers()?, k).with_context(|| path.display().to_string())?;
    }
    let mut row = csv::StringRecord::new();
    while r.read_record(&mut row)? {
        let fields = index.map(|i| row[i].trim());
        ensure!(
            !fields[0].is_empty(),
            "empty {} in {}",
            columns[0],
            path.display()
        );
        accept(fields).with_context(|| {
            format!("{} line {}", path.display(), row.position().unwrap().line())
        })?;
    }
    Ok(())
}

type Collections = BTreeMap<String, Collection>;

pub(crate) fn kegg_names(dir: &Path, kind: &str) -> Result<BTreeMap<String, String>> {
    let path = dir.join(format!("{kind}_names.tsv"));
    let mut names = BTreeMap::new();
    if path.try_exists()? {
        read(&path, [kind, "name"], |[id, name]| {
            ensure!(
                names.insert(id.to_owned(), name.to_owned()).is_none(),
                "duplicate KEGG {kind} {id}"
            );
            Ok(())
        })?;
    }
    Ok(names)
}

pub(super) struct Kos {
    pub accepted: BTreeMap<String, Vec<String>>,
    pub names: BTreeMap<String, String>,
}

pub(super) fn load(options: &Options) -> Result<(Collections, Option<Kos>)> {
    let mut ko_table = None;
    let mut all = Collections::new();
    if let Some(dir) = &options.kegg_dir {
        let mut accepted = BTreeMap::<String, Vec<String>>::new();
        read(
            &dir.join("og_kos.tsv"),
            ["orthogroup", "ko", "accepted"],
            |[og, ko, a]| {
                match a {
                    "1" => {
                        ensure!(!ko.is_empty(), "missing accepted KO");
                        accepted
                            .entry(og.to_owned())
                            .or_default()
                            .push(ko.to_owned());
                    }
                    "0" => (),
                    _ => bail!("expected accepted=0 or 1"),
                }
                Ok(())
            },
        )?;
        for kind in ["module", "pathway"] {
            let mut links = BTreeMap::<String, Vec<String>>::new();
            read(
                &dir.join(format!("ko_{kind}s.tsv")),
                ["ko", kind],
                |[ko, term]| {
                    ensure!(!term.is_empty(), "empty KEGG {kind}");
                    links
                        .entry(ko.to_owned())
                        .or_default()
                        .push(term.to_owned());
                    Ok(())
                },
            )?;
            let c = all.entry(format!("kegg_{kind}")).or_default();
            c.names = kegg_names(dir, kind)?;
            for (og, kos) in &accepted {
                c.add(og, "");
                for term in kos.iter().filter_map(|ko| links.get(ko)).flatten() {
                    c.add(og, term);
                }
            }
        }
        let names = kegg_names(dir, "ko")?;
        for entries in accepted.values_mut() {
            entries.sort();
            entries.dedup();
        }
        ko_table = Some(Kos { accepted, names });
    }
    if let Some(dir) = &options.mapman_dir {
        let depth = options.bin_depth;
        let c = all.entry(format!("mapman_depth_{depth}")).or_default();
        read(&dir.join("bins.tsv"), ["bin_id", "name"], |[bin, name]| {
            ensure!(
                c.names.insert(bin.into(), name.into()).is_none(),
                "duplicate BIN {bin}"
            );
            Ok(())
        })?;
        read(
            &dir.join("og_mapman.tsv"),
            ["orthogroup", "bin_id", "assignment_status"],
            |[og, bin, status]| {
                match status {
                    "unassigned" | "no_representative" => {
                        ensure!(bin.is_empty(), "unexpected MapMan BIN")
                    }
                    "assigned" | "ancestor" => {
                        ensure!(c.names.contains_key(bin), "unknown MapMan BIN {bin}");
                        let parts: Vec<_> = bin.split('.').take(depth).collect();
                        if parts.len() == depth {
                            let term = parts.join(".");
                            ensure!(
                                c.names.contains_key(&term),
                                "missing MapMan ancestor {term}"
                            );
                            c.add(og, &term);
                        }
                    }
                    _ => bail!("unknown MapMan status {status}"),
                }
                Ok(())
            },
        )?;
    }
    if let Some(path) = &options.annotations {
        read(
            path,
            ["orthogroup", "collection", "term"],
            |[og, collection, term]| {
                ensure!(
                    !collection.is_empty()
                        && !matches!(collection, "kegg_module" | "kegg_pathway" | "cell_type")
                        && !(options.go.is_some() && collection == "go")
                        && !collection.starts_with("mapman_depth_"),
                    "empty or reserved collection {collection}"
                );
                all.entry(collection.to_string()).or_default().add(og, term);
                Ok(())
            },
        )?;
    }
    if let Some(path) = &options.cell_type_cpm {
        let c = all.entry("cell_type".into()).or_default();
        c.cell = true;
        read(
            path,
            ["orthogroup", "cell_type", "cpm"],
            |[og, label, x]| {
                let x = x.parse::<f64>()?;
                ensure!(
                    !label.is_empty() && x.is_finite() && x >= 0.,
                    "invalid cell type or CPM"
                );
                ensure!(
                    c.rows
                        .entry(og.into())
                        .or_default()
                        .insert(label.into(), x)
                        .is_none(),
                    "duplicate OG and cell type"
                );
                Ok(())
            },
        )?;
        c.cpm = c.rows.clone();
        for row in c.rows.values_mut() {
            let total = row.values().sum::<f64>();
            ensure!(total.is_finite(), "CPM overflow");
            row.retain(|_, v| *v > 0.);
            for x in row.values_mut() {
                *x /= total;
            }
        }
        c.rows.retain(|_, row| !row.is_empty());
    }
    ensure!(
        options.go.is_some() || !all.is_empty(),
        "no annotation collections"
    );
    Ok((all, ko_table))
}
