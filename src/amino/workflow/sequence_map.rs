//! Coordinates in each input copy are independent of the optional UniProt map.
use super::{Config, input};
use crate::{
    amino::{ALPHABET, Store},
    output::{Reports, read},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize)]
struct Site {
    condition: String,
    orthogroup: String,
    position_1based: usize,
    importance: f64,
}

pub(super) fn write<C>(store: &Store, c: &Config<C>, out: Reports<'_>) -> Result<()> {
    let mut selected = BTreeMap::<String, BTreeMap<String, Vec<Site>>>::new();
    read(out.path, "alignment_importance", |row: Site| {
        if row.importance > 0. {
            selected
                .entry(row.orthogroup.clone())
                .or_default()
                .entry(row.condition.clone())
                .or_default()
                .push(row);
        }
        Ok(())
    })?;
    let axis: input::Axis<'_> = store
        .samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as u32))
        .collect();
    let entries = store
        .entries
        .iter()
        .filter(|e| selected.contains_key(&e.og))
        .collect::<Vec<_>>();
    let missing = crate::amino::external_tpm::prepare(
        entries.iter().copied(),
        &axis,
        c.dataset.amino_acid.external_table(),
        c.threads,
    )?;
    let mut table = out.writer("selected_site_sequence_map.tsv")?;
    table.write_record([
        "condition",
        "orthogroup",
        "site_rank",
        "position_1based",
        "importance",
        "sample_id",
        "sequence_id",
        "residue",
        "sequence_pos_1based",
        "is_canonical",
        "sequence_tpm",
        "site_fraction",
    ])?;
    for entry in entries {
        entry.verify()?;
        let header = matches!(entry.weights, crate::amino::cache::Weights::Header);
        let mut alignment = input::Alignment::sequences(&entry.path, &axis, header)?;
        crate::amino::external_tpm::apply(entry, &mut alignment, &missing)?;
        let weights = alignment.tpm.as_deref().unwrap_or_default();
        let mut sites = BTreeMap::<usize, Vec<_>>::new();
        for rows in selected.get_mut(&entry.og).unwrap().values_mut() {
            rows.sort_unstable_by(|a, b| {
                b.importance
                    .total_cmp(&a.importance)
                    .then(a.position_1based.cmp(&b.position_1based))
            });
            for (rank, s) in rows.iter().take(c.sequence_map_top_sites).enumerate() {
                ensure!(
                    (1..=alignment.width).contains(&s.position_1based),
                    "invalid mapped position"
                );
                sites
                    .entry(s.position_1based)
                    .or_default()
                    .push((rank + 1, s));
            }
        }
        let mut totals = HashMap::new();
        for (i, record) in alignment.records.iter().enumerate() {
            for &pos in sites.keys() {
                if ALPHABET.contains(&record.codes[pos - 1]) {
                    *totals.entry((record.row, pos)).or_insert(0.) +=
                        weights.get(i).copied().unwrap_or(1.);
                }
            }
        }
        for (i, record) in alignment.records.iter().enumerate() {
            let sample = &store.samples[record.row as usize];
            if store.excluded.contains(sample) {
                continue;
            }
            let tpm = weights.get(i).copied();
            let (mut last, mut ungapped) = (0, 0usize);
            for (&pos, keys) in &sites {
                let gap = |b: u8| matches!(b, b'-' | b'.');
                ungapped += record.codes[last..pos].iter().filter(|&&b| !gap(b)).count();
                last = pos;
                let aa = record.codes[pos - 1];
                let canonical = ALPHABET.contains(&aa);
                let total = totals.get(&(record.row, pos)).copied().unwrap_or_default();
                let fraction = if canonical && total > 0. {
                    tpm.unwrap_or(1.) / total
                } else {
                    0.
                };
                for &(rank, s) in keys {
                    table.serialize((
                        &s.condition,
                        &entry.og,
                        rank,
                        pos,
                        s.importance,
                        sample,
                        &record.id,
                        aa as char,
                        (!gap(aa)).then_some(ungapped),
                        canonical,
                        tpm,
                        fraction,
                    ))?;
                }
            }
        }
    }
    table.flush()?;
    Ok(())
}
