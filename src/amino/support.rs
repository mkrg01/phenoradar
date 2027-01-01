//! Reusable support for a fixed projection and training subset. Optionally
//! cache block statistics to avoid decoding zero-weight sites on every fit.
mod statistics;
use super::{
    Compositions, SiteFilter,
    views::{Scope, Views},
};
use anyhow::{Context, Result, ensure};
use statistics::Statistics;
use std::collections::BTreeMap;

const STATES: u32 = 20;
const ONE: u32 = 1 << STATES;
const MASK: u32 = ONE - 1;

// Each row holds a position, its byte offset and one count/mask per block.
// Empty tables are useful too: the entire OG can be skipped in every fold.
pub(super) struct Table {
    rows: Box<[u32]>,
    stats: Option<Statistics>,
}

struct Bounds<'a> {
    blocks: &'a [usize],
    count: usize,
    required: usize,
    states: u32,
}

impl Table {
    fn build(x: &Compositions, bounds: &Bounds<'_>, limit: usize) -> Result<Option<Self>> {
        if x.data.len() > u32::MAX as usize {
            return Ok(None);
        }
        let mut table = Vec::new();
        let mut row = vec![0u32; bounds.count + 2];
        let mut observed = 0;
        let mut states = 0u32;
        let mut fits = true;
        let mut flush = |row: &[u32], n, mask: u32| {
            // Neither support nor the state union can increase in a subset.
            if n >= bounds.required && mask.count_ones() >= bounds.states {
                if row.len() > limit / size_of::<u32>() - table.len() {
                    return false;
                }
                table.extend_from_slice(row);
            }
            true
        };
        x.scan_offsets(|site, offset, i, call| {
            let block = bounds.blocks[i];
            if !fits || block == usize::MAX {
                return;
            }
            if site != row[0] as usize {
                fits = flush(&row, observed, states);
                row.fill(0);
                row[0] = site as u32;
                row[1] = offset as u32;
                observed = 0;
                states = 0;
            }
            let mut mask = 0;
            for &(a, _) in call {
                mask |= 1u32 << a;
            }
            observed += 1;
            states |= mask;
            // The planner checks the maximum block size before packing.
            row[block + 2] = (row[block + 2] + ONE) | mask;
        })?;
        if fits && flush(&row, observed, states) {
            Ok(Some(Self {
                rows: table.into_boxed_slice(),
                stats: None,
            }))
        } else {
            Ok(None)
        }
    }

    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.rows) + self.stats.as_ref().map_or(0, Statistics::bytes)
    }
    pub(super) fn retain_statistics(&mut self, spare: usize) -> usize {
        let bytes = self.stats.as_ref().map_or(0, Statistics::bytes);
        if bytes > spare {
            self.stats = None;
            0
        } else {
            bytes
        }
    }
}

#[derive(Default)]
pub(super) struct Plan {
    group_ids: BTreeMap<String, usize>,
    lookup: BTreeMap<(Scope, usize), usize>,
    sets: Vec<Set>,
}

struct Set {
    axis: usize,
    blocks: Vec<usize>,
    labels: Option<Vec<bool>>,
    paired: Vec<bool>,
    min_rows: usize,
    uses: usize,
    tables: Vec<Option<Table>>,
}

impl Plan {
    pub fn new<'a>(groups: impl Iterator<Item = &'a String>) -> Self {
        Self {
            group_ids: groups.cloned().enumerate().map(|(g, id)| (id, g)).collect(),
            ..Self::default()
        }
    }

    pub fn request<'a>(
        &mut self,
        views: &Views,
        scope: Scope,
        arm: usize,
        cross: bool,
        rows: impl Iterator<Item = (&'a String, usize, bool)>,
        training: impl Iterator<Item = &'a [String]>,
    ) -> Result<()> {
        let Some(view) = views.get(scope) else {
            return Ok(());
        };
        let mut blocks = vec![usize::MAX; view.rows()];
        let mut sizes = vec![0usize; self.group_ids.len()];
        let mut labels = cross.then(|| vec![false; view.rows()]);
        for (id, raw, positive) in rows {
            if let Some(i) = view.projected(raw) {
                let g = self.group_ids[id];
                blocks[i] = g;
                if let Some(y) = &mut labels {
                    y[i] = positive;
                }
                sizes[g] += 1;
            }
        }
        // Larger blocks follow the original scan, without truncating counts.
        if sizes.iter().any(|&n| n > (u32::MAX >> STATES) as usize) {
            return Ok(());
        }
        let mut uses = 0;
        let mut min_rows = usize::MAX;
        for groups in training {
            uses += 1;
            let n = groups.iter().map(|g| sizes[self.group_ids[g]]).sum();
            min_rows = min_rows.min(n);
        }
        if uses == 0 || min_rows == 0 {
            return Ok(());
        }
        let axis = view.axis();
        let idx = if let Some(i) = self
            .sets
            .iter()
            .position(|s| s.axis == axis && s.blocks == blocks)
        {
            let s = &mut self.sets[i];
            s.min_rows = s.min_rows.min(min_rows);
            s.uses += uses;
            if s.labels != labels {
                s.labels = None;
            }
            i
        } else {
            self.sets.push(Set {
                axis,
                blocks,
                labels,
                paired: vec![],
                min_rows,
                uses,
                tables: vec![],
            });
            self.sets.len() - 1
        };
        self.lookup.insert((scope, arm), idx);
        Ok(())
    }

    pub fn prepare(&mut self, views: &mut Views, filter: SiteFilter) -> Result<()> {
        let mut order = self
            .sets
            .iter_mut()
            .filter(|s| s.uses > 1)
            .collect::<Vec<_>>();
        order.sort_by_key(|s| std::cmp::Reverse(s.uses));
        for set in order {
            let bounds = Bounds {
                blocks: &set.blocks,
                count: self.group_ids.len(),
                required: filter.required(set.min_rows),
                states: filter.min_residue_states,
            };
            if let Some(labels) = &set.labels {
                set.paired = super::contrast::paired_blocks(bounds.count, &set.blocks, labels);
            }
            let row_bytes = (bounds.count + 2) * size_of::<u32>();
            set.tables = views.summarize(set.axis, row_bytes, |x, bytes, spare| {
                let Some(mut table) = Table::build(x, &bounds, bytes)? else {
                    return Ok(None);
                };
                if spare > 0 && !table.rows.is_empty() {
                    table.stats =
                        Statistics::build(x, &table, &bounds, set.labels.as_deref(), spare)?;
                }
                Ok(Some(table))
            })?;
        }
        // Membership is needed only when constructing the index.
        for set in &mut self.sets {
            set.blocks = Vec::new();
            set.labels = None;
        }
        Ok(())
    }

    /// Bound the number of sites in any planned training split. For each
    /// uncached OG use its complete alignment, even with a partial index.
    pub fn site_bound(&self, scope: Scope, arm: usize, profiles: &[super::Profile]) -> usize {
        let tables = self
            .lookup
            .get(&(scope, arm))
            .map(|&i| self.sets[i].tables.as_slice())
            .unwrap_or_default();
        let stride = self.group_ids.len() + 2;
        profiles.iter().enumerate().fold(0usize, |total, (j, p)| {
            let n = match tables.get(j) {
                Some(Some(table)) => table.rows.len() / stride,
                _ => usize::try_from(p.sites).unwrap_or(usize::MAX),
            };
            total.saturating_add(n)
        })
    }

    pub fn select(
        &self,
        scope: Scope,
        arm: usize,
        groups: &[String],
        rows: usize,
        filter: SiteFilter,
    ) -> Result<Option<Selection<'_>>> {
        let Some(&i) = self.lookup.get(&(scope, arm)) else {
            return Ok(None);
        };
        let set = &self.sets[i];
        if set.tables.is_empty() {
            return Ok(None);
        }
        ensure!(rows >= set.min_rows, "training set smaller than planned");
        let groups: Vec<_> = groups
            .iter()
            .map(|id| {
                self.group_ids
                    .get(id)
                    .copied()
                    .context("unplanned training group")
            })
            .collect::<Result<_>>()?;
        Ok(Some(Selection {
            training_pairs: groups
                .iter()
                .filter(|&&i| set.paired.get(i) == Some(&true))
                .count(),
            tables: &set.tables,
            stride: self.group_ids.len() + 2,
            groups,
            required: filter.required(rows),
            states: filter.min_residue_states,
        }))
    }
}

pub(super) struct Selection<'a> {
    training_pairs: usize,
    tables: &'a [Option<Table>],
    stride: usize,
    groups: Vec<usize>,
    required: usize,
    states: u32,
}

impl Selection<'_> {
    pub fn sites(&self, og: usize) -> Option<impl Iterator<Item = (usize, usize)> + '_> {
        let table = self.tables.get(og)?.as_ref()?;
        Some(table.rows.chunks_exact(self.stride).filter_map(|row| {
            self.support(row)
                .map(|_| (row[0] as usize, row[1] as usize))
        }))
    }
    fn support(&self, row: &[u32]) -> Option<(usize, u32)> {
        let mut count = 0;
        let mut union = 0;
        for &g in &self.groups {
            let info = row[g + 2];
            count += (info >> STATES) as usize;
            union |= info;
        }
        (count >= self.required && (union & MASK).count_ones() >= self.states)
            .then_some((count, union & MASK))
    }
}

impl Plan {
    /// Conservative intersection for repeated leave-one/leave-two-out fits.
    /// Integer support decides whether to cache a raw product, never whether
    /// to keep a feature. Missing support tables take the direct path.
    pub(super) fn common<'a>(
        &self,
        arm: usize,
        sizes: &[usize],
        folds: impl Iterator<Item = &'a [String]>,
        filter: SiteFilter,
    ) -> Option<Vec<Vec<usize>>> {
        use rayon::prelude::*;
        let set = &self.sets[*self.lookup.get(&(Scope::Inner(arm), arm))?];
        if set.tables.is_empty() || self.group_ids.len() != sizes.len() {
            return None;
        }
        let n = sizes.iter().sum::<usize>();
        let mut omitted = vec![];
        let mut worst = 0;
        for train in folds {
            let mut absent = [None; 2];
            let mut count = 0;
            let mut rows = n;
            for (g, &i) in &self.group_ids {
                if sizes[i] > 0 && !train.contains(g) {
                    *absent.get_mut(count)? = Some(i);
                    rows -= sizes[i];
                    count += 1;
                }
            }
            if rows < super::design::gram::LARGE_GRAM {
                return None;
            }
            worst = worst.max(count);
            omitted.push((absent, filter.required(rows)));
        }
        if omitted.len() < 4 {
            return None;
        }
        let required = filter.required(n);
        let kept: Vec<_> = set
            .tables
            .par_iter()
            .map(|t| {
                let mut positions = Vec::new();
                if let Some(t) = t {
                    for row in t.rows.chunks_exact(sizes.len() + 2) {
                        let part = &row[2..];
                        // At least one of these polymorphic blocks must remain.
                        if part
                            .iter()
                            .filter(|&&x| (x & MASK).count_ones() >= filter.min_residue_states)
                            .nth(worst)
                            .is_none()
                        {
                            continue;
                        }
                        let total = part.iter().map(|x| (x >> STATES) as usize).sum::<usize>();
                        if total >= required
                            && omitted.iter().all(|(absent, min)| {
                                let removed = absent
                                    .iter()
                                    .flatten()
                                    .map(|&i| (part[i] >> STATES) as usize)
                                    .sum::<usize>();
                                total - removed >= *min
                            })
                        {
                            positions.push(row[0] as usize);
                        }
                    }
                }
                positions
            })
            .collect();
        kept.iter().any(|k| !k.is_empty()).then_some(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amino::packed::Projection;

    #[test]
    fn common_products_require_support_in_every_planned_training_set() {
        let groups: Vec<_> = (0..6).map(|i| i.to_string()).collect();
        let folds: Vec<Vec<_>> = (0..6)
            .map(|i| (0..4).map(|j| groups[(i + j) % 6].clone()).collect())
            .collect();
        let filter = SiteFilter {
            min_sample_fraction: 0.8,
            min_residue_states: 2,
        };
        let mut plan = Plan::new(groups.iter());
        let poly = 130 * ONE + 3;
        let mono = 130 * ONE + 1;
        let rows = [
            [1, 0, poly, poly, poly, poly, poly, poly],
            // Both variable blocks can be held out together.
            [2, 0, poly, poly, mono, mono, mono, mono],
            // Observed in 5/6 blocks overall but only 3/4 in a fold.
            [3, 0, 0, poly, poly, poly, poly, poly],
        ];
        plan.lookup.insert((Scope::Inner(0), 0), 0);
        plan.sets.push(Set {
            axis: 0,
            blocks: vec![],
            labels: None,
            paired: vec![],
            min_rows: 520,
            uses: folds.len(),
            tables: vec![
                Some(Table {
                    rows: rows.concat().into_boxed_slice(),
                    stats: None,
                }),
                None,
            ],
        });
        // One indexed OG, one skipped OG and one beyond the partial index.
        let profiles = [20, 10, 30].map(|sites| crate::amino::Profile {
            sites,
            ..Default::default()
        });
        assert_eq!(plan.site_bound(Scope::Inner(0), 0, &profiles), 3 + 10 + 30);
        assert_eq!(plan.site_bound(Scope::Inner(1), 1, &profiles), 60);
        let common = |n| {
            plan.common(
                0,
                &[130; 6],
                folds.iter().take(n).map(Vec::as_slice),
                filter,
            )
        };
        assert_eq!(common(6), Some(vec![vec![1], vec![]]));
        assert!(common(3).is_none());
        assert!(
            plan.common(0, &[200; 6], std::iter::repeat_n(&groups[..3], 4), filter)
                .is_none()
        );
    }

    #[test]
    fn candidate_bound_and_fold_support_match_an_independent_scan() -> Result<()> {
        let blocks = [2, 1, usize::MAX, 0, 1, 0, 0, 2];
        let mut p = Projection::new(blocks.len());
        for site in 0..64 {
            for i in 0..blocks.len() {
                if (site + 1) * (i + 3) % 7 < 2 {
                    continue;
                }
                if (site + i) % 5 == 0 {
                    p.push(site, i, &[(1, 0.25), (19, 0.75)]);
                } else {
                    p.push(site, i, &[(((site * i + 1) % 6) as u8, 1.)]);
                }
            }
        }
        let x = p.finish(66, 8);
        for fraction in [0.4, 0.8, 1.] {
            for states in [2, 3, 20] {
                let filter = SiteFilter {
                    min_sample_fraction: fraction,
                    min_residue_states: states,
                };
                let bounds = Bounds {
                    blocks: &blocks,
                    count: 3,
                    required: filter.required(2),
                    states,
                };
                let tables = [Table::build(&x, &bounds, usize::MAX)?];
                for groups in [vec![1], vec![2], vec![2, 0], vec![0, 2, 1]] {
                    let rows = blocks.iter().filter(|g| groups.contains(g)).count();
                    let required = filter.required(rows);
                    let mut counts = vec![0; x.width];
                    let mut masks = vec![0u32; x.width];
                    x.visit(|s, i, call| {
                        if groups.contains(&blocks[i]) {
                            counts[s] += 1;
                            for &(a, _) in call {
                                masks[s] |= 1 << a;
                            }
                        }
                    })?;
                    let keep = |s: usize| counts[s] >= required && masks[s].count_ones() >= states;
                    let selection = Selection {
                        tables: &tables,
                        stride: 5,
                        training_pairs: 0,
                        groups,
                        required,
                        states,
                    };
                    let sites = selection.sites(0).unwrap().map(|r| r.0).collect::<Vec<_>>();
                    assert_eq!(sites, (0..x.width).filter(|&s| keep(s)).collect::<Vec<_>>());
                    let mut direct = Vec::new();
                    x.visit(|s, i, c| {
                        if keep(s) {
                            direct.push((s, i, c.to_vec()))
                        }
                    })?;
                    let mut indexed = Vec::new();
                    x.visit_selected(selection.sites(0).unwrap(), |s, i, c| {
                        indexed.push((s, i, c.to_vec()))
                    })?;
                    assert_eq!(indexed, direct);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn count_and_mask_do_not_overlap_at_the_packing_limit() -> Result<()> {
        let n = (u32::MAX >> STATES) as usize;
        let mut p = Projection::new(n);
        for i in 0..n {
            p.push(0, i, &[((i % 20) as u8, 1.)]);
        }
        let x = p.finish(1, n);
        let bounds = Bounds {
            blocks: &vec![0; n],
            count: 1,
            required: n,
            states: 20,
        };
        assert!(Table::build(&x, &bounds, 11)?.is_none());
        let table = Table::build(&x, &bounds, 12)?.unwrap();
        assert_eq!(&table.rows[..], &[0, 0, u32::MAX]);
        Ok(())
    }
}
