//! Share raw columns across q and log values within each exact q. Fold-specific filtering, clipping
//! bounds, contrasts and row norms always use the original training order.
use super::{Expression, Group, Preprocess, Pseudocount, Training, fit_cached, median_q};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

type Slot = OnceLock<Option<Box<[f64]>>>;

struct Layout {
    rows: Vec<usize>,
    index: Vec<usize>,
    remaining: AtomicUsize,
    raw: Box<[Slot]>,
}

impl Layout {
    fn new(data: &Expression, stats: &BTreeMap<String, Group>, budget: usize) -> Option<Self> {
        let n = data.recorded.len();
        let remaining = budget.checked_sub(n.checked_mul(2 * size_of::<usize>())?)?;
        let mut rows = Vec::with_capacity(n);
        let mut index = vec![usize::MAX; n];
        for &i in stats.values().flat_map(|g| g.rows.iter().flatten()) {
            index[i] = rows.len();
            rows.push(i);
        }
        Some(Self {
            raw: Box::default(),
            rows,
            index,
            remaining: AtomicUsize::new(remaining),
        })
    }

    fn enable_raw(&mut self, n: usize) {
        let bytes = n.saturating_mul(size_of::<Slot>());
        // Leave space for at least one column after allocating the slots.
        if self.remaining.load(Relaxed).saturating_sub(bytes)
            >= self.rows.len().saturating_mul(size_of::<f64>())
            && self.reserve(bytes)
        {
            self.raw = (0..n).map(|_| Slot::new()).collect();
        }
    }

    fn reserve(&self, bytes: usize) -> bool {
        self.remaining
            .try_update(Relaxed, Relaxed, |n| n.checked_sub(bytes))
            .is_ok()
    }
}

// One cache per eligibility mask and weighting. Fixed q also permits reuse
// between lambda rounds and during refits. A single fit needs no cache.
pub(crate) struct Cache {
    budget: usize,
    fixed: OnceLock<Option<LogTable>>,
}

impl Cache {
    pub(crate) fn new(mib: usize) -> Self {
        Self {
            budget: mib.saturating_mul(1 << 20),
            fixed: OnceLock::new(),
        }
    }

    pub(super) fn table(&self) -> Option<&LogTable> {
        self.fixed.get()?.as_ref()
    }
}

struct Block {
    start: usize,
    split: Option<usize>,
    end: usize,
}

pub(super) struct LogTable {
    pub(super) q: f64,
    layout: Arc<Layout>,
    columns: Box<[Slot]>,
    blocks: Box<[Block]>,
}

impl LogTable {
    fn new(q: f64, layout: &Arc<Layout>, n: usize) -> Option<Self> {
        layout
            .reserve(n.checked_mul(size_of::<Slot>())?)
            .then(|| Self {
                q,
                layout: Arc::clone(layout),
                columns: (0..n).map(|_| Slot::new()).collect(),
                blocks: Box::default(),
            })
    }

    fn fixed(
        data: &Expression,
        stats: &BTreeMap<String, Group>,
        budget: usize,
        q: f64,
        weighting: super::ExpressionWeighting,
    ) -> Option<Self> {
        let layout = Arc::new(Layout::new(data, stats, budget)?);
        let mut table = Self::new(q, &layout, data.columns.len())?;
        // Store one (min, max, contrast) triple per block with each
        // requested column. Keep a log-only table if even one full
        // column with summaries would exceed the remaining budget.
        let extra = stats.len().checked_mul(size_of::<Block>())?;
        let len = layout.rows.len().checked_add(stats.len().checked_mul(3)?)?;
        if len.saturating_mul(size_of::<f64>())
            <= layout.remaining.load(Relaxed).saturating_sub(extra)
            && layout.reserve(extra)
        {
            let mut end = 0;
            table.blocks = stats
                .values()
                .map(|g| {
                    let start = end;
                    let mid = start + g.rows[0].len();
                    end = mid + g.rows[1].len();
                    let split = (weighting == super::ExpressionWeighting::Cross
                        && start < mid
                        && mid < end)
                        .then_some(mid);
                    Block { start, split, end }
                })
                .collect();
        }
        Some(table)
    }

    pub(super) fn summarized(&self, data: &Expression, j: usize) -> Option<(&[f64], &[[f64; 3]])> {
        if self.blocks.is_empty() {
            return None;
        }
        let (values, triples) = self.column(data, j)?.split_at(self.layout.rows.len());
        Some((values, triples.as_chunks::<3>().0))
    }

    pub(super) fn indices(&self, rows: &[usize]) -> Vec<usize> {
        rows.iter().map(|&i| self.layout.index[i]).collect()
    }

    pub(super) fn raw(&self, data: &Expression, j: usize) -> Option<&[f64]> {
        let layout = &self.layout;
        layout
            .raw
            .get(j)?
            .get_or_init(|| {
                layout
                    .reserve(layout.rows.len().checked_mul(size_of::<f64>())?)
                    .then(|| layout.rows.iter().map(|&i| data.columns[j][i]).collect())
            })
            .as_deref()
    }

    pub(super) fn column(&self, data: &Expression, j: usize) -> Option<&[f64]> {
        self.columns
            .get(j)?
            .get_or_init(|| {
                let rows = &self.layout.rows;
                let len = rows.len() + self.blocks.len() * 3;
                self.layout
                    .reserve(len.checked_mul(size_of::<f64>())?)
                    .then(|| {
                        let mut values = Vec::with_capacity(len);
                        if let Some(raw) = self.raw(data, j) {
                            values.extend(raw.iter().map(|&v| (v / self.q).ln_1p()));
                        } else {
                            values.extend(
                                rows.iter().map(|&i| (data.columns[j][i] / self.q).ln_1p()),
                            );
                        }
                        for b in &self.blocks {
                            let (low, high) = super::bounds(&values[b.start..b.end]);
                            let contrast = b.split.map_or(0., |m| {
                                super::mean(&values[m..b.end]) - super::mean(&values[b.start..m])
                            });
                            values.extend([low, high, contrast]);
                        }
                        values.into_boxed_slice()
                    })
            })
            .as_deref()
    }
}

// Coalesce adjacent training blocks once per fit. Each selected column
// can then be gathered in contiguous slices with scaling folded into the copy.
#[derive(Default)]
pub(super) struct Runs(Vec<(usize, usize, usize)>);

impl Runs {
    pub(super) fn new(indices: &[usize]) -> Self {
        let mut runs: Vec<(usize, usize, usize)> = vec![];
        for (dst, &src) in indices.iter().enumerate() {
            if let Some((_, start, len)) = runs.last_mut()
                && *start + *len == src
            {
                *len += 1;
            } else {
                runs.push((dst, src, 1));
            }
        }
        Self(runs)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn copy(&self, values: &[f64], column: &mut [f64], scale: f64) {
        debug_assert!(!self.is_empty());
        for &(dst, src, n) in &self.0 {
            let output = &mut column[dst..dst + n];
            let input = &values[src..src + n];
            if scale == 1. {
                output.copy_from_slice(input);
            } else {
                for (v, &x) in output.iter_mut().zip(input) {
                    *v = x * scale;
                }
            }
        }
    }
}

impl Drop for LogTable {
    fn drop(&mut self) {
        let bytes = self
            .columns
            .iter()
            .filter(|v| matches!(v.get(), Some(Some(_))))
            .count()
            * (self.layout.rows.len() + 3 * self.blocks.len())
            * size_of::<f64>()
            + size_of_val(&*self.columns)
            + size_of_val(&*self.blocks);
        self.columns = Box::default();
        self.blocks = Box::default();
        self.layout.remaining.fetch_add(bytes, Relaxed);
    }
}

// Resolve auto independently for every training set, then batch only exact
// matches. Return jobs in their original order, irrespective of scheduling.
pub(crate) fn map_fits<T: Send>(
    data: &Expression,
    stats: &BTreeMap<String, Group>,
    opts: &Preprocess,
    weighting: super::ExpressionWeighting,
    cache: &Cache,
    sets: &[super::FitSet<'_>],
    visit: impl Fn(usize, Training, f64) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let run = |i: usize, logs: Option<&LogTable>| {
        let start = Instant::now();
        let fit = fit_cached(data, stats, sets[i], opts, weighting, logs)
            .with_context(|| format!("training groups {}", sets[i].ids.join(" ")))?;
        visit(i, fit, start.elapsed().as_secs_f64())
    };
    let batch = |logs: Option<&LogTable>| {
        (0..sets.len())
            .into_par_iter()
            .map(|i| run(i, logs))
            .collect::<Result<Vec<_>>>()
    };
    if sets.len() < 2 || cache.budget == 0 {
        return batch(cache.table());
    }
    if let Pseudocount::Fixed(q) = opts.pseudocount {
        let table = cache
            .fixed
            .get_or_init(|| LogTable::fixed(data, stats, cache.budget, q, weighting));
        return batch(table.as_ref());
    }
    let Some(mut layout) = Layout::new(data, stats, cache.budget) else {
        return batch(None);
    };
    let mut groups = BTreeMap::<u64, Vec<usize>>::new();
    for (i, set) in sets.iter().enumerate() {
        let rows = set
            .ids
            .iter()
            .flat_map(|id| stats[id].rows.iter().flatten().copied())
            .collect::<Vec<_>>();
        if rows.is_empty() {
            return batch(None);
        }
        let q = median_q(data, &rows);
        groups.entry(q.to_bits()).or_default().push(i);
    }
    let mut groups = groups.into_iter().collect::<Vec<_>>();
    groups.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    if groups.len() > 1 {
        layout.enable_raw(data.columns.len());
        if layout.raw.is_empty() && groups.len() == sets.len() {
            return batch(None);
        }
    }
    let layout = Arc::new(layout);
    let parts = groups
        .par_iter()
        .map(|&(bits, ref jobs)| {
            let q = f64::from_bits(bits);
            let mut table = None;
            if jobs.len() > 1 {
                table = LogTable::new(q, &layout, data.columns.len());
            }
            if table.is_none() && !layout.raw.is_empty() {
                table = LogTable::new(q, &layout, 0);
            }
            jobs.par_iter()
                .map(|&i| run(i, table.as_ref()).map(|value| (i, value)))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut ordered = parts.into_iter().flatten().collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|v| v.0);
    Ok(ordered.into_iter().map(|(_, value)| value).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Expression {
        use crate::{config::Tpm, data::read_selected};
        read_selected(
            &Tpm {
                path: "examples/new_tpm.tsv".into(),
                sample_id_col: "species".into(),
                orthogroup_col: "orthogroup".into(),
                value_col: "tpm".into(),
            },
            1,
            &mut Vec::new(),
            Some(&std::collections::HashSet::from([&b"up"[..], &b"down"[..]])),
        )
        .unwrap()
    }

    #[test]
    fn fixed_q_reuses_only_requested_blocks_and_counts_summary_bytes() -> Result<()> {
        use crate::{
            config::{ExpressionWeighting, Tpm},
            data::{Sample, read_selected},
            features::{FitSet, Recipe, summarize},
            split::Fold,
        };
        let mut ids = ["a0", "a1", "a2", "b0", "b1", "b2", "b3", "c0", "c1", "c2"]
            .map(String::from)
            .to_vec();
        let data = read_selected(
            &Tpm {
                path: "examples/tpm.tsv".into(),
                sample_id_col: "species".into(),
                orthogroup_col: "orthogroup".into(),
                value_col: "tpm".into(),
            },
            1,
            &mut ids,
            None,
        )?;
        // C only has positives in training. c0 is validation-only.
        let samples = ids
            .iter()
            .enumerate()
            .map(|(i, id)| Sample {
                id: id.clone(),
                group: id[..1].to_uppercase(),
                positive: matches!(i, 1 | 4 | 6 | 8 | 9),
                eligible: vec![i != 7],
            })
            .collect::<Vec<_>>();
        let rows = BTreeMap::from([
            ("A".into(), vec![0, 1, 2]),
            ("B".into(), vec![3, 4, 5, 6]),
            ("C".into(), vec![7, 8, 9]),
        ]);
        let fold = Fold {
            id: "all".into(),
            training: rows.keys().cloned().collect(),
            validation: vec![],
        };
        let stats = summarize(&data, &samples, &rows, &[fold], 0)?;
        let opts = Preprocess {
            pseudocount: Pseudocount::Fixed(50.),
            clip_to_training_range: true,
            min_nonzero_fraction: 0.,
        };
        let sets = [
            FitSet {
                ids: &["B".into(), "A".into()],
                recipe: None,
            },
            FitSet {
                ids: &["C".into(), "A".into()],
                recipe: None,
            },
        ];
        let base = 2 * ids.len() * size_of::<usize>()
            + data.columns.len() * size_of::<Slot>()
            + stats.len() * size_of::<Block>();
        let bytes = (ids.len() - 1 + 3 * stats.len()) * size_of::<f64>();
        for weighting in [ExpressionWeighting::Cross, ExpressionWeighting::None] {
            for n in [1, data.columns.len()] {
                let cache = Cache {
                    budget: base + n * bytes,
                    fixed: OnceLock::new(),
                };
                let fits = map_fits(
                    &data,
                    &stats,
                    &opts,
                    weighting,
                    &cache,
                    &sets,
                    |_, fit, _| Ok(fit),
                )?;
                let table = cache.table().unwrap();
                assert_eq!(table.blocks.len(), stats.len());
                assert_eq!(table.layout.remaining.load(Relaxed), 0);
                for (set, fit) in sets.iter().zip(fits) {
                    let direct = fit_cached(&data, &stats, *set, &opts, weighting, None)?;
                    assert_eq!(direct.retained, fit.retained);
                    assert_eq!(direct.x, fit.x);
                    let held = [7, 8, 3, 0];
                    assert_eq!(
                        direct.transform.apply(&data, &held),
                        cache.apply(&fit.transform, &data, &held)
                    );
                    for (a, b) in direct
                        .transform
                        .features
                        .iter()
                        .zip(&fit.transform.features)
                    {
                        assert_eq!(
                            (a.index, a.low, a.high, a.scale),
                            (b.index, b.low, b.high, b.scale)
                        );
                    }
                    let recipe = Recipe {
                        transform: fit.transform,
                        retained: fit.retained,
                    };
                    let again = FitSet {
                        ids: set.ids,
                        recipe: Some(&recipe),
                    };
                    let restored = map_fits(
                        &data,
                        &stats,
                        &opts,
                        weighting,
                        &cache,
                        &[again],
                        |_, fit, _| Ok(fit.x),
                    )?;
                    assert_eq!(restored[0], direct.x);
                    assert!(std::ptr::eq(table, cache.table().unwrap()));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn different_q_share_only_the_raw_column_within_one_budget() {
        let data = fixture();
        let bytes = 2 * size_of::<f64>();
        let slots = 2 * size_of::<Slot>();
        let mut layout = Layout {
            raw: Box::default(),
            rows: vec![1, 0],
            index: vec![1, 0],
            remaining: AtomicUsize::new(slots + bytes - 1),
        };
        layout.enable_raw(2);
        assert!(layout.raw.is_empty());
        assert_eq!(layout.remaining.load(Relaxed), slots + bytes - 1);
        let budget = 2 * slots + 2 * bytes;
        layout.remaining.store(budget, Relaxed);
        layout.enable_raw(2);
        let layout = Arc::new(layout);
        let a = LogTable::new(1., &layout, 0).unwrap();
        let b = LogTable::new(2., &layout, 2).unwrap();
        assert!(a.column(&data, 0).is_none());
        let raw = a.raw(&data, 0).unwrap();
        assert_eq!(raw, &[data.columns[0][1], data.columns[0][0]]);
        assert!(std::ptr::eq(raw, b.raw(&data, 0).unwrap()));
        assert_eq!(
            b.column(&data, 0).unwrap(),
            &[(raw[0] / 2.).ln_1p(), (raw[1] / 2.).ln_1p()]
        );
        assert_eq!(layout.remaining.load(Relaxed), 0);
        assert!(a.raw(&data, 1).is_none());
        drop(b);
        assert_eq!(layout.remaining.load(Relaxed), slots + bytes);
        assert_eq!(a.raw(&data, 0).unwrap(), raw);
    }

    #[test]
    fn partial_cache_uses_the_available_column_and_falls_back_for_the_rest() {
        let data = fixture();
        let budget = 2 * size_of::<Slot>() + 2 * size_of::<f64>();
        let layout = Layout {
            raw: Box::default(),
            rows: vec![1, 0],
            index: vec![1, 0],
            remaining: AtomicUsize::new(budget),
        };
        let layout = Arc::new(layout);
        let table = LogTable::new(0.5, &layout, 2).unwrap();
        let values = table.column(&data, 0).unwrap();
        for (i, &j) in table.indices(&[0, 1]).iter().enumerate() {
            assert_eq!(values[j], (data.columns[0][i] / 0.5).ln_1p());
        }
        assert!(table.column(&data, 1).is_none());
        assert!(table.column(&data, 0).is_some());
        drop(table);
        assert_eq!(layout.remaining.load(Relaxed), budget);
    }

    #[test]
    fn tables_compete_for_one_budget_and_release_it() {
        let budget = size_of::<Slot>() * 2;
        let layout = Layout {
            raw: Box::default(),
            rows: vec![],
            index: vec![],
            remaining: AtomicUsize::new(budget),
        };
        let layout = Arc::new(layout);
        assert!(LogTable::new(1., &layout, 3).is_none());
        let a = LogTable::new(1., &layout, 2).unwrap();
        assert!(!layout.reserve(1));
        assert!(LogTable::new(0.5, &layout, 1).is_none());
        drop(a);
        assert_eq!(layout.remaining.load(Relaxed), budget);
    }
}
