//! Optional block-local statistics. Lookup combines only the groups in the
//! requested training set. The support table supplies counts and state masks.
use super::{Bounds, Compositions, MASK, STATES, Selection, Table};
use crate::amino::{
    contrast::{Contrast, Cross},
    transform::Site,
};
use anyhow::Result;

const PAIRED: u32 = 1 << 31;

// Each site/block offset points to sums in residue order, interleaved with
// differences when both classes were observed. Invariant blocks need no
// values, but their paired flag still matters for cross weighting.
pub(super) struct Statistics {
    cross: bool,
    offsets: Box<[u32]>,
    values: Box<[f64]>,
}

#[derive(Default, Clone)]
struct Totals {
    sums: [f64; 20],
    contrast: Contrast,
}

impl Statistics {
    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.offsets) + size_of_val(&*self.values)
    }
    pub(super) fn build(
        x: &Compositions,
        table: &Table,
        bounds: &Bounds<'_>,
        labels: Option<&[bool]>,
        limit: usize,
    ) -> Result<Option<Self>> {
        let m = bounds.count;
        let rows = table.rows.chunks_exact(m + 2);
        let entries = rows.len() * m;
        let Some(space) = limit.checked_sub(entries * size_of::<u32>()) else {
            return Ok(None);
        };
        let max_values = (space / size_of::<f64>()).min(PAIRED as usize - 1);
        let mut offsets = Vec::with_capacity(entries);
        let mut values = Vec::new();
        let mut blocks = vec![Totals::default(); m];
        let mut extra = Vec::new();
        for row in rows {
            blocks.fill(Totals::default());
            x.visit_selected(
                std::iter::once((row[0] as usize, row[1] as usize)),
                |_, i, call| {
                    let g = bounds.blocks[i];
                    if g == usize::MAX {
                        return;
                    }
                    let b = &mut blocks[g];
                    for &(a, v) in call {
                        b.sums[a as usize] += v;
                    }
                    if let Some(labels) = labels {
                        let c = labels[i] as usize;
                        b.contrast.count[c] += 1;
                        if call.len() == 1 {
                            b.contrast.sums[c][call[0].0 as usize] += 1.;
                        } else {
                            extra.extend(call.iter().map(|&(a, v)| (g, c, a, v)));
                        }
                    }
                },
            )?;
            // Direct centering uses row order, whereas site_cross counts
            // single calls first and adds mixtures in a second pass.
            for (g, c, a, v) in extra.drain(..) {
                blocks[g].contrast.sums[c][a as usize] += v;
            }
            for (b, &word) in blocks.iter().zip(&row[2..]) {
                let paired = b.contrast.paired();
                offsets.push(values.len() as u32 | if paired { PAIRED } else { 0 });
                let mut bits = word & MASK;
                let states = bits.count_ones() as usize;
                if states < 2 {
                    continue;
                }
                if states * (1 + usize::from(paired)) > max_values - values.len() {
                    return Ok(None);
                }
                while bits != 0 {
                    let a = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    values.push(b.sums[a]);
                    if paired {
                        values.push(b.contrast.difference(a));
                    }
                }
            }
        }
        Ok(Some(Self {
            cross: labels.is_some(),
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
        }))
    }
}

impl Selection<'_> {
    pub(in crate::amino) fn summaries(
        &self,
        og: usize,
    ) -> Option<impl Iterator<Item = (Site, usize, Option<f64>)> + '_> {
        let t = self.tables.get(og)?.as_ref()?;
        let stats = t.stats.as_ref()?;
        Some(
            t.rows
                .chunks_exact(self.stride)
                .zip(stats.offsets.chunks_exact(self.stride - 2))
                .filter_map(move |(row, offsets)| {
                    let (observed, known) = self.support(row)?;
                    let mut means = [0.; 20];
                    let mut cross = Cross::default();
                    for &g in &self.groups {
                        let w = row[g + 2];
                        let mut bits = w & MASK;
                        let start = offsets[g];
                        let paired = start & PAIRED != 0;
                        if paired {
                            cross.begin_group();
                        }
                        if bits.count_ones() == 1 {
                            means[bits.trailing_zeros() as usize] += (w >> STATES) as f64;
                            continue;
                        }
                        let mut pos = (start & !PAIRED) as usize;
                        while bits != 0 {
                            let a = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            means[a] += stats.values[pos];
                            pos += 1;
                            if paired {
                                cross.add(a, stats.values[pos]);
                                pos += 1;
                            }
                        }
                    }
                    for v in &mut means {
                        *v /= observed as f64;
                    }
                    let site = Site {
                        position: row[0] as usize,
                        observed,
                        known,
                        means,
                    };
                    Some((
                        site,
                        row[1] as usize,
                        stats.cross.then(|| cross.score(self.training_pairs)),
                    ))
                }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amino::packed::Projection;

    #[test]
    fn only_training_blocks_contribute_and_partial_budgets_keep_support() -> Result<()> {
        let blocks = [0, 0, 1, 1, 2, 2, 3, 3, usize::MAX];
        let labels = [false, true, false, true, false, true, false, true, false];
        let mut p = Projection::new(blocks.len());
        for (i, a) in [0, 1, 0, 1, 2, 2, 1, 0, 19].into_iter().enumerate() {
            p.push(0, i, &[(a, 1.)]);
        }
        let x = p.finish(1, blocks.len());
        let bounds = Bounds {
            blocks: &blocks,
            count: 4,
            required: 2,
            states: 2,
        };
        let mut t = Table::build(&x, &bounds, usize::MAX)?.unwrap();
        let base = t.bytes();
        let build = |t: &Table, budget| Statistics::build(&x, t, &bounds, Some(&labels), budget);
        let stats = build(&t, usize::MAX)?.unwrap();
        let bytes = stats.bytes();
        assert!(build(&t, bytes - 1)?.is_none());
        t.stats = build(&t, bytes)?;
        let mut tables = [Some(t)];
        let get = |groups, training_pairs| {
            let s = Selection {
                tables: &tables,
                stride: 6,
                training_pairs,
                groups,
                required: 2,
                states: 2,
            };
            s.summaries(0).unwrap().next().unwrap()
        };
        let (site, _, score) = get(vec![2, 0, 1], 3);
        assert_eq!(site.known, 7);
        assert_eq!(&site.means[..3], &[1. / 3.; 3]);
        assert_eq!(score, Some(2. / 3.));
        assert_eq!(get(vec![0], 1).2, Some(2.));
        assert_eq!(get(vec![0, 3], 2).2, Some(0.));
        // Same sites, but now block 3 has a single label even before masking.
        let mut single = labels;
        single[7] = false;
        let t = tables[0].as_mut().unwrap();
        t.stats = Statistics::build(&x, t, &bounds, Some(&single), bytes)?;
        let mixed = Selection {
            tables: &tables,
            stride: 6,
            training_pairs: 1,
            groups: vec![0, 3],
            required: 2,
            states: 2,
        };
        assert_eq!(mixed.summaries(0).unwrap().next().unwrap().2, Some(2.));
        let t = tables[0].as_mut().unwrap();
        let actual = t.stats.as_ref().unwrap().bytes();
        assert_eq!(t.retain_statistics(actual - 1), 0);
        assert!(t.stats.is_none());
        assert_eq!(t.bytes(), base);
        Ok(())
    }
}
