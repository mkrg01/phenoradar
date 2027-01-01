//! Training-only expression transforms. Group summaries are immutable and
//! shared only by conditions with identical eligible rows.
mod reuse;
use crate::{
    config::{ExpressionWeighting, Preprocess, Pseudocount},
    data::{Expression, Sample},
    split::Fold,
};
use anyhow::{Result, ensure};
use faer::Mat;
pub(crate) use reuse::{Cache, map_fits};
use std::collections::{BTreeMap, BTreeSet};

pub struct Group {
    ordinal: usize,
    rows: [Vec<usize>; 2],
    prevalence: [Vec<f64>; 2],
}

pub fn summarize(
    data: &Expression,
    samples: &[Sample],
    rows: &BTreeMap<String, Vec<usize>>,
    folds: &[Fold],
    condition: usize,
) -> Result<BTreeMap<String, Group>> {
    let mut stats = BTreeMap::new();
    for id in folds
        .iter()
        .flat_map(|f| &f.training)
        .collect::<BTreeSet<_>>()
    {
        let mut states = [vec![], vec![]];
        for &i in &rows[id] {
            if samples[i].eligible[condition] {
                states[usize::from(samples[i].positive)].push(i);
            }
        }
        ensure!(
            states.iter().any(|s| !s.is_empty()),
            "empty training subset for group {id}"
        );
        stats.insert(
            id.clone(),
            Group {
                ordinal: stats.len(),
                rows: states,
                prevalence: Default::default(),
            },
        );
    }

    // Tile by OG so that all groups read the same packed words while hot.
    let mut masks = vec![];
    for g in stats.values_mut() {
        for (members, values) in g.rows.iter().zip(&mut g.prevalence) {
            if members.is_empty() {
                continue;
            }
            let mut words = vec![0_u64; samples.len().div_ceil(64)];
            for &i in members {
                words[i / 64] |= 1 << (i % 64);
            }
            let used = words
                .into_iter()
                .enumerate()
                .filter(|&(_, m)| m != 0)
                .collect::<Vec<_>>();
            values.resize(data.columns.len(), 0.);
            masks.push((used, members.len() as f64, values));
        }
    }
    let output = masks
        .iter_mut()
        .map(|(bits, n, v)| (bits.as_slice(), *n, v.as_mut_slice()))
        .collect();
    prevalence(&data.columns, output);
    Ok(stats)
}

type FrequencyRow<'a> = (&'a [(usize, u64)], f64, &'a mut [f64]);

fn prevalence(cols: &[crate::data::Column], output: Vec<FrequencyRow<'_>>) {
    const TILE: usize = 2048;
    if cols.len() <= TILE {
        for (mask, n, values) in output {
            for (value, col) in values.iter_mut().zip(cols) {
                *value = col.count_in(mask) as f64 / n;
            }
        }
        return;
    }
    let mid = cols.len() / 2;
    let (a, b) = output
        .into_iter()
        .map(|(mask, n, values)| {
            let (l, r) = values.split_at_mut(mid);
            ((mask, n, l), (mask, n, r))
        })
        .unzip();
    rayon::join(
        || prevalence(&cols[..mid], a),
        || prevalence(&cols[mid..], b),
    );
}

pub struct Training {
    pub x: Mat<f64>,
    pub rows: Vec<usize>,
    pub labels: Vec<bool>,
    pub weights: Vec<f64>,
    pub transform: Transform,
    pub retained: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Feature {
    pub index: usize,
    pub low: f64,
    pub high: f64,
    pub scale: f64,
}
#[derive(Clone)]
pub struct Transform {
    pub q: f64,
    pub features: Vec<Feature>,
    pub filtered: usize,
    pub(crate) clip: bool,
}

pub(crate) fn normalize(x: &mut Mat<f64>) {
    let mut norm = vec![0.; x.nrows()];
    for j in 0..x.ncols() {
        for (n, &v) in norm.iter_mut().zip(x.col_as_slice(j)) {
            *n += v * v;
        }
    }
    for n in &mut norm {
        *n = if *n > 0. { 1. / n.sqrt() } else { 0. };
    }
    for j in 0..x.ncols() {
        for (v, &s) in x.col_as_slice_mut(j).iter_mut().zip(&norm) {
            *v *= s;
        }
    }
}

#[inline]
pub(crate) fn scaled(tpm: f64, q: f64, clip: bool, low: f64, high: f64, scale: f64) -> f64 {
    scale_log((tpm / q).ln_1p(), clip, low, high, scale)
}

#[inline]
fn scale_log(v: f64, clip: bool, low: f64, high: f64, scale: f64) -> f64 {
    let z = if clip { v.clamp(low, high) } else { v };
    z * scale
}

impl Cache {
    // Validation may include samples outside this training layout. Always
    // use the fold's own clipping bounds and compute missing logs directly.
    pub(crate) fn apply(
        &self,
        transform: &Transform,
        data: &Expression,
        rows: &[usize],
    ) -> Mat<f64> {
        let Some(table) = self.table() else {
            return transform.apply(data, rows);
        };
        debug_assert_eq!(table.q, transform.q);
        let indices = table.indices(rows);
        let mut x = Mat::zeros(rows.len(), transform.features.len());
        for (j, f) in transform.features.iter().enumerate() {
            let logs = table.column(data, f.index);
            for ((v, &idx), &row) in x.col_as_slice_mut(j).iter_mut().zip(&indices).zip(rows) {
                let value = logs
                    .and_then(|col| col.get(idx))
                    .copied()
                    .unwrap_or_else(|| (data.columns[f.index][row] / transform.q).ln_1p());
                *v = scale_log(value, transform.clip, f.low, f.high, f.scale);
            }
        }
        normalize(&mut x);
        x
    }
}

impl Transform {
    pub fn apply(&self, data: &Expression, rows: &[usize]) -> Mat<f64> {
        let mut x = Mat::from_fn(rows.len(), self.features.len(), |i, j| {
            let f = &self.features[j];
            scaled(
                data.columns[f.index][rows[i]],
                self.q,
                self.clip,
                f.low,
                f.high,
                f.scale,
            )
        });
        normalize(&mut x);
        x
    }
}

fn median_q(data: &Expression, rows: &[usize]) -> f64 {
    let mut q: Vec<_> = rows
        .iter()
        .map(|&r| 1e6 / data.recorded[r] as f64)
        .collect();
    q.sort_unstable_by(f64::total_cmp);
    (q[(q.len() - 1) / 2] + q[q.len() / 2]) * 0.5
}

fn bounds(column: &[f64]) -> (f64, f64) {
    let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
    for &v in column {
        low = low.min(v);
        high = high.max(v);
    }
    (low, high)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn cross_weight(d: &[f64]) -> f64 {
    if d.len() == 1 {
        return d[0] * d[0];
    }
    // A single nonzero contrast gives exactly zero pair products. Avoid
    // promoting roundoff to a full-length vector in row normalization.
    if d.iter().filter(|&&x| x != 0.).take(2).count() < 2 {
        return 0.;
    }
    let m = mean(d);
    let var = d.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / ((d.len() - 1) * d.len()) as f64;
    (m * m - var).max(0.)
}

pub fn fit(
    data: &Expression,
    stats: &BTreeMap<String, Group>,
    ids: &[String],
    opts: &Preprocess,
) -> Result<Training> {
    fit_weighted(
        data,
        stats,
        ids,
        opts,
        ExpressionWeighting::Cross,
        &Cache::new(0),
    )
}

pub(crate) fn fit_weighted(
    data: &Expression,
    stats: &BTreeMap<String, Group>,
    ids: &[String],
    opts: &Preprocess,
    weighting: ExpressionWeighting,
    cache: &Cache,
) -> Result<Training> {
    fit_cached(
        data,
        stats,
        FitSet { ids, recipe: None },
        opts,
        weighting,
        cache.table(),
    )
}

// A recipe belongs to one inner training fold. Row order, labels and
// observation weights are always reconstructed from that fold's groups.
pub(crate) struct Recipe {
    pub transform: Transform,
    pub retained: Vec<usize>,
}
#[derive(Clone, Copy)]
pub(crate) struct FitSet<'a> {
    pub ids: &'a [String],
    pub recipe: Option<&'a Recipe>,
}

// Omitting a group can only decrease either sum of prevalences. A valid
// refit retains at least one group per class, and loses at most one per
// class. Applying those lower cutoffs to the full sums bounds the width
// of every refit, including OGs that fail the full training filter.
pub(crate) fn refit_column_bound(
    stats: &BTreeMap<String, Group>,
    ids: &[String],
    columns: usize,
    fraction: f64,
) -> usize {
    let groups: Vec<_> = ids.iter().map(|g| &stats[g]).collect();
    let minimum = std::array::from_fn(|state| {
        groups
            .iter()
            .filter(|g| !g.rows[state].is_empty())
            .count()
            .saturating_sub(1)
            .max(1)
    });
    passing_columns(&groups, columns, minimum, fraction).count()
}

fn passing_columns(
    groups: &[&Group],
    columns: usize,
    counts: [usize; 2],
    fraction: f64,
) -> impl Iterator<Item = usize> {
    // Scan each block contiguously, preserving the sum order within each OG.
    let mut sums = [vec![0.; columns], vec![0.; columns]];
    for group in groups {
        for (sum, fractions) in sums.iter_mut().zip(&group.prevalence) {
            for (value, &fraction) in sum.iter_mut().zip(fractions) {
                *value += fraction;
            }
        }
    }
    let cutoff = counts.map(|n| n as f64 * fraction);
    (0..columns)
        .filter(move |&j| sums[0][j] + 1e-12 >= cutoff[0] || sums[1][j] + 1e-12 >= cutoff[1])
}

fn fit_cached(
    data: &Expression,
    stats: &BTreeMap<String, Group>,
    FitSet { ids, recipe }: FitSet<'_>,
    opts: &Preprocess,
    weighting: ExpressionWeighting,
    logs: Option<&reuse::LogTable>,
) -> Result<Training> {
    let groups: Vec<_> = ids.iter().map(|id| &stats[id]).collect();
    let (mut rows, mut labels, mut weights) = (vec![], vec![], vec![]);
    let mut pairs = vec![];
    let mut counts = [0usize; 2];
    for group in &groups {
        let lo = rows.len();
        for (state, members) in group.rows.iter().enumerate() {
            if !members.is_empty() {
                counts[state] += 1;
                for &i in members {
                    rows.push(i);
                    labels.push(state == 1);
                    weights.push(1. / members.len() as f64);
                }
            }
        }
        let mid = lo + group.rows[0].len();
        if weighting == ExpressionWeighting::Cross && mid > lo && rows.len() > mid {
            pairs.push((lo, mid, rows.len(), group.ordinal));
        }
    }
    ensure!(!counts.contains(&0), "training requires both classes");
    ensure!(
        weighting == ExpressionWeighting::None || !pairs.is_empty(),
        "cross weighting requires a training group containing both states"
    );
    let q = logs.map_or_else(
        || match opts.pseudocount {
            Pseudocount::Fixed(q) => q,
            Pseudocount::Auto(_) => median_q(data, &rows),
        },
        |table| table.q,
    );
    let lookup = logs.map(|table| table.indices(&rows));
    let runs = match (&lookup, &opts.pseudocount) {
        (Some(indices), Pseudocount::Fixed(_)) => reuse::Runs::new(indices),
        _ => reuse::Runs::default(),
    };
    // Read only surviving OGs when a previous lambda round already
    // determined their exact training bounds and cross weights.
    let fill = |j: usize, column: &mut [f64], scale: f64| {
        if let (Some(values), Some(indices)) = (logs.and_then(|l| l.column(data, j)), &lookup) {
            if !runs.is_empty() {
                runs.copy(values, column, scale);
                return;
            }
            for (v, &i) in column.iter_mut().zip(indices) {
                *v = values[i];
            }
        } else if let (Some(values), Some(indices)) = (logs.and_then(|l| l.raw(data, j)), &lookup) {
            for (v, &i) in column.iter_mut().zip(indices) {
                *v = (values[i] / q).ln_1p();
            }
        } else {
            for (v, &i) in column.iter_mut().zip(&rows) {
                *v = (data.columns[j][i] / q).ln_1p();
            }
        }
        if scale != 1. {
            for v in column {
                *v *= scale;
            }
        }
    };
    if let Some(recipe) = recipe {
        let transform = recipe.transform.clone();
        debug_assert_eq!(q.to_bits(), transform.q.to_bits());
        let mut x = Mat::zeros(rows.len(), transform.features.len());
        for (j, f) in transform.features.iter().enumerate() {
            let column = x.col_as_slice_mut(j);
            fill(f.index, column, f.scale);
        }
        normalize(&mut x);
        return Ok(Training {
            rows,
            labels,
            weights,
            x,
            retained: recipe.retained.clone(),
            transform,
        });
    }
    let keep: Vec<_> = passing_columns(
        &groups,
        data.columns.len(),
        counts,
        opts.min_nonzero_fraction,
    )
    .collect();
    ensure!(!keep.is_empty(), "no OG passed the prevalence filter");
    let filtered = keep.len();
    let mut features = Vec::with_capacity(filtered);
    let mut x = Mat::zeros(rows.len(), filtered);
    let mut diff = vec![0.; pairs.len()];
    for &j in &keep {
        let column = x.col_as_slice_mut(features.len());
        let cached = logs.and_then(|table| table.summarized(data, j));
        let (low, high) = if let Some((_, blocks)) = cached {
            // Single-state blocks contribute bounds but never contrasts.
            for (d, &(_, _, _, i)) in diff.iter_mut().zip(&pairs) {
                *d = blocks[i][2];
            }
            let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
            for g in &groups {
                let [min, max, _] = blocks[g.ordinal];
                low = low.min(min);
                high = high.max(max);
            }
            (low, high)
        } else {
            fill(j, column, 1.);
            for (d, &(a, b, c, _)) in diff.iter_mut().zip(&pairs) {
                *d = mean(&column[b..c]) - mean(&column[a..b]);
            }
            bounds(column)
        };
        ensure!(high.is_finite(), "overflow transforming TPM");
        let scale = match weighting {
            ExpressionWeighting::Cross => cross_weight(&diff).sqrt(),
            ExpressionWeighting::None => 1.,
        };
        if scale == 0. {
            continue;
        }
        if let Some((values, _)) = cached {
            runs.copy(values, column, scale);
        } else if scale != 1. {
            for v in column {
                *v *= scale;
            }
        }
        features.push(Feature {
            index: j,
            low,
            high,
            scale,
        });
    }
    x.truncate(rows.len(), features.len());
    normalize(&mut x);
    Ok(Training {
        retained: keep,
        x,
        rows,
        labels,
        weights,
        transform: Transform {
            q,
            features,
            filtered,
            clip: opts.clip_to_training_range,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Tpm, data::read_selected};
    use std::io::Write;
    #[test]
    fn refit_bound_includes_ogs_rescued_by_an_omission() {
        let mut stats = BTreeMap::new();
        let ids = ["A".to_owned(), "B".to_owned(), "C".to_owned()];
        for (i, id) in ids.iter().enumerate() {
            // OG 0 passes only after dropping C. OG 1 never passes.
            // Only the first group has positive samples.
            let pos = i == 0;
            stats.insert(
                id.clone(),
                Group {
                    ordinal: i,
                    rows: [vec![i], if pos { vec![3] } else { vec![] }],
                    prevalence: [
                        vec![if i == 2 { 0. } else { 1. }, 0., 0.],
                        if pos { vec![0., 0., 1.] } else { vec![] },
                    ],
                },
            );
        }
        let groups: Vec<_> = stats.values().collect();
        assert_eq!(
            passing_columns(&groups, 3, [3, 1], 0.8).collect::<Vec<_>>(),
            [2]
        );
        assert_eq!(
            passing_columns(&groups[..2], 3, [2, 1], 0.8).collect::<Vec<_>>(),
            [0, 2]
        );
        assert_eq!(refit_column_bound(&stats, &ids, 3, 0.8), 2);
        assert_eq!(refit_column_bound(&stats, &ids, 3, 0.), 3);
    }

    #[test]
    fn prevalence_matches_scalar_counts_across_tiles_and_word_boundaries() -> Result<()> {
        let n: usize = 197;
        let samples: Vec<_> = (0..n)
            .map(|i| Sample {
                id: i.to_string(),
                group: if i % 3 == 0 { "G".into() } else { "H".into() },
                positive: i % 3 == 0 && i % 2 == 0,
                eligible: vec![!(64..128).contains(&i) && i % 7 != 0],
            })
            .collect();
        let mut rows = BTreeMap::<String, Vec<usize>>::new();
        for (i, s) in samples.iter().enumerate() {
            rows.entry(s.group.clone()).or_default().push(i);
        }
        let mut tpm = tempfile::NamedTempFile::new()?;
        writeln!(tpm, "id\tog\tx")?;
        for j in 0..4101 {
            for i in (j % 17..n).step_by(17) {
                writeln!(tpm, "{i}\t{j}\t2")?;
            }
        }
        let spec = Tpm {
            path: tpm.path().into(),
            sample_id_col: "id".into(),
            orthogroup_col: "og".into(),
            value_col: "x".into(),
        };
        let mut ids = samples.iter().map(|s| s.id.clone()).collect();
        let data = read_selected(&spec, 1, &mut ids, None)?;
        assert_eq!(data.columns.len(), 4101);
        let f = Fold {
            id: "f".into(),
            training: vec!["G".into(), "H".into()],
            validation: vec![],
        };
        let stats = summarize(&data, &samples, &rows, &[f], 0)?;
        for (id, g) in stats {
            for state in 0..2 {
                let expected: Vec<_> = rows[&id]
                    .iter()
                    .copied()
                    .filter(|&i| samples[i].eligible[0] && samples[i].positive == (state == 1))
                    .collect();
                assert_eq!(g.rows[state], expected);
                if expected.is_empty() {
                    assert!(g.prevalence[state].is_empty());
                    continue;
                }
                for (j, c) in data.columns.iter().enumerate() {
                    let count = expected.iter().filter(|&&i| c[i] > 0.).count();
                    assert_eq!(g.prevalence[state][j], count as f64 / expected.len() as f64);
                }
            }
        }
        Ok(())
    }
}
