//! Cached working columns for wide amino-acid tuning paths. The original
//! columns remain authoritative for the primal refresh and KKT checks.
use super::{MIN_COLUMNS, dot};
use rayon::prelude::*;
use std::borrow::Cow;

const CHUNK: usize = 512;

enum Column {
    Dense,
    Differences {
        base: f64,
        rows: Box<[u16]>,
        values: Box<[f64]>,
    },
}

impl Column {
    fn encode(x: &[f64]) -> Self {
        // A cheap estimate of the common value. A poor estimate only
        // affects storage: retain the dense column above half density.
        let n = x.len();
        let mut sample = [x[0], x[n / 4], x[n / 2], x[3 * n / 4], x[n - 1]];
        sample.sort_unstable_by(f64::total_cmp);
        let base = sample[2];
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for (i, &v) in x.iter().enumerate() {
            if v != base {
                if rows.len() == n / 2 {
                    return Self::Dense;
                }
                rows.push(i as u16);
                values.push(v - base);
            }
        }
        Self::Differences {
            base,
            rows: rows.into_boxed_slice(),
            values: values.into_boxed_slice(),
        }
    }

    fn project(&self, x: &[f64], v: &[f64], total: f64) -> f64 {
        let Self::Differences { base, rows, values } = self else {
            return dot(x, v);
        };
        let mut result = base * total;
        for (&i, &a) in rows.iter().zip(values) {
            result += a * v[i as usize];
        }
        result
    }

    // Keep the shared part separate until every chunk has been reduced.
    fn add(&self, x: &[f64], b: f64, out: &mut [f64]) -> f64 {
        let Self::Differences { base, rows, values } = self else {
            for (o, &u) in out.iter_mut().zip(x) {
                *o += b * u;
            }
            return 0.;
        };
        for (&i, &a) in rows.iter().zip(values) {
            out[i as usize] += b * a;
        }
        base * b
    }
}

#[derive(Default)]
pub(in crate::sparse) struct Compact {
    keys: Vec<usize>,
    cols: Vec<Column>,
}

impl Compact {
    pub(in crate::sparse) fn update(
        &mut self,
        keys: &[usize],
        x: &[Cow<'_, [f64]>],
    ) -> Option<&Self> {
        if keys.len() < MIN_COLUMNS || !(1..=u16::MAX as usize).contains(&x[0].len()) {
            return None;
        }
        // Working sets grow monotonically in sorted global column order.
        // Move existing encodings into their new positions without cloning.
        if self.keys.len() != keys.len() {
            let mut old = self.keys.drain(..).zip(self.cols.drain(..)).peekable();
            let mut cols = Vec::with_capacity(keys.len());
            let mut added = Vec::new();
            for (j, &key) in keys.iter().enumerate() {
                if let Some((_, column)) = old.next_if(|&(k, _)| k == key) {
                    cols.push(column);
                } else {
                    added.push(j);
                    cols.push(Column::Dense);
                }
            }
            assert!(old.next().is_none());
            drop(old);
            let encoded: Vec<_> = added.par_iter().map(|&j| Column::encode(&x[j])).collect();
            for (j, col) in added.into_iter().zip(encoded) {
                cols[j] = col;
            }
            self.keys.extend_from_slice(keys);
            self.cols = cols;
        }
        debug_assert_eq!(self.keys, keys);
        Some(self)
    }

    pub(super) fn transpose(&self, x: &[Cow<'_, [f64]>], v: &[f64], out: &mut [f64]) {
        let total = v.iter().sum();
        out.par_iter_mut()
            .enumerate()
            .with_min_len(CHUNK)
            .for_each(|(j, o)| {
                *o = self.cols[j].project(&x[j], v, total);
            });
    }

    pub(super) fn multiply(
        &self,
        x: &[Cow<'_, [f64]>],
        active: &[usize],
        beta: &[f64],
        out: &mut [f64],
    ) {
        self.accumulate(x, active, |j, _| beta[j], out);
    }

    pub(super) fn active_product(
        &self,
        x: &[Cow<'_, [f64]>],
        active: &[usize],
        v: &[f64],
        out: &mut [f64],
    ) {
        // Fuse the two passes of X_active (X_active' v) for each column.
        let total = v.iter().sum();
        self.accumulate(x, active, |j, col| col.project(&x[j], v, total), out);
    }

    fn accumulate(
        &self,
        x: &[Cow<'_, [f64]>],
        active: &[usize],
        coefficient: impl Fn(usize, &Column) -> f64 + Sync,
        out: &mut [f64],
    ) {
        let n = out.len();
        out.fill(0.);
        let mut common = 0.;
        // Fixed chunks and ordered reduction make results independent of
        // scheduling. Bound the partial row vectors to 32 MiB per solve.
        let width = ((32 << 20) / std::mem::size_of_val(out)).max(1) * CHUNK;
        for window in active.chunks(width) {
            let partials: Vec<_> = window
                .par_chunks(CHUNK)
                .map(|chunk| {
                    let mut piece = vec![0.; n];
                    let mut shared = 0.;
                    for &j in chunk {
                        let col = &self.cols[j];
                        shared += col.add(&x[j], coefficient(j, col), &mut piece);
                    }
                    (piece, shared)
                })
                .collect();
            for (piece, shared) in partials {
                common += shared;
                for (dest, value) in out.iter_mut().zip(piece) {
                    *dest += value;
                }
            }
        }
        for value in out {
            *value += common;
        }
    }
}

#[test]
fn mixed_columns_reuse_encodings_and_reduce_in_order() {
    let mut cache = Compact::default();
    let mut keys: Vec<_> = (0..MIN_COLUMNS).map(|j| 2 * j).collect();
    let constant = [0.25; 7];
    let rare = [-1., -1., 2., 0., -1., -1., -1.];
    let dense = [2., 1., 3., 5., 7., 0., -1.];
    let mut x: Vec<Cow<'_, [f64]>> = (0..MIN_COLUMNS)
        .map(|j| Cow::Borrowed(if j % 2 == 0 { &constant[..] } else { &rare[..] }))
        .collect();
    assert!(cache.update(&keys[1..], &x[1..]).is_none());
    cache.update(&keys, &x).unwrap();
    keys.insert(1, 1);
    x.insert(1, Cow::Borrowed(&dense));
    let c = cache.update(&keys, &x).unwrap();
    assert!(matches!(c.cols[1], Column::Dense));
    assert!(matches!(c.cols[2], Column::Differences { .. }));
    let active: Vec<_> = (0..x.len()).filter(|j| j % 4 != 3).collect();
    let v = [0.25, -0.5, -1., 2., 3., 0., 4.];
    let mut expected = [0.; 7];
    super::pair_product(&x, &active, &v, &mut expected);
    for threads in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut projection = vec![0.; x.len()];
                c.transpose(&x, &v, &mut projection);
                for (col, &z) in x.iter().zip(&projection) {
                    assert_eq!(dot(col, &v), z);
                }
                let mut out = [0.; 7];
                c.multiply(&x, &active, &projection, &mut out);
                assert_eq!(expected, out);
                c.active_product(&x, &active, &v, &mut out);
                assert_eq!(expected, out);
            });
    }
}
