//! Rank net logit contributions at each resolution. Keep the original
//! nonzero slopes and the effects of all training-supported residues separate.
use super::{ALPHABET, AminoDesign, NO_SINGLE, Segment};
use crate::{
    matrix::weighted_sd,
    output::{Reports, Sink, Table},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::io::Write;

pub(in crate::amino) type SelectedSites = std::collections::HashMap<(usize, String), Vec<usize>>;

#[derive(Default)]
pub(in crate::amino) struct SiteReports {
    pub compact: Option<Table>,
    pub selected: Option<SelectedSites>,
}

pub(in crate::amino) struct Effects {
    residue_tables: Option<(Sink, Sink)>,
    pub tree_sites: Option<crate::workflow::phylogeny::features::Sites>,
    sites: Table,
    ogs: Table,
}

#[derive(Clone, Copy)]
pub(in crate::amino) enum Slopes<'a> {
    Dense(&'a [f64]),
    Sparse(&'a [(usize, f64)]),
}

impl<'a> Slopes<'a> {
    pub(super) fn sites(
        self,
        seg: &'a Segment,
    ) -> impl Iterator<Item = (&'a super::Index, [f64; 20], bool)> {
        let mut sparse = match self {
            Slopes::Sparse(b) => &b[b.partition_point(|&(j, _)| j < seg.first)..],
            Slopes::Dense(_) => &[][..],
        }
        .iter()
        .peekable();
        seg.sites.iter().map(move |idx| {
            let mut beta = [0.; 20];
            let mut active = false;
            for (d, a) in idx.residues().enumerate() {
                let j = seg.first + idx.first + d;
                beta[a] = match self {
                    Slopes::Dense(b) => b[j],
                    Slopes::Sparse(_) => sparse
                        .next_if(|&&(col, _)| col == j)
                        .map_or(0., |&(_, b)| b),
                };
                active |= beta[a] != 0.;
            }
            (idx, beta, active)
        })
    }
}

struct Part<'a> {
    sites: Vec<Score<'a>>,
    og: Score<'a>,
    coefficients: Vec<u8>,
    residues: Vec<u8>,
    nonzero: usize,
}

struct Score<'a> {
    og: &'a str,
    index: usize,
    raw: f64,
}

// Retain only two positive scores per OG while the fitted scores are in memory.
fn leading_sites(scores: &[Score<'_>]) -> Vec<usize> {
    let best = |skip| {
        scores
            .iter()
            .filter(|s| s.raw > 0. && s.index != skip)
            .max_by(|a, b| a.raw.total_cmp(&b.raw).then(b.index.cmp(&a.index)))
    };
    let Some(first) = best(0) else { return vec![] };
    let mut sites = vec![first.index];
    if let Some(next) = best(first.index) {
        sites.push(next.index);
        sites.sort_unstable();
    }
    sites
}

fn ranks(out: &mut Table, model: usize, mut scores: Vec<Score<'_>>) -> Result<()> {
    let total = scores.iter().map(|s| s.raw).sum::<f64>();
    ensure!(total.is_finite(), "nonfinite amino-acid importance");
    scores.par_sort_unstable_by(|a, b| {
        b.raw
            .total_cmp(&a.raw)
            .then(a.og.cmp(b.og))
            .then(a.index.cmp(&b.index))
    });
    let mut cumulative = 0.;
    for (i, (s, midrank)) in crate::importance::midranks(&scores, |s| s.raw).enumerate() {
        let share = if total > 0. { s.raw / total } else { 0. };
        cumulative += share;
        out.serialize((
            model,
            i + 1,
            s.og,
            s.index,
            s.raw,
            share,
            cumulative.min(1.),
            midrank,
        ))?;
    }
    Ok(())
}

impl Effects {
    pub fn open(out: Reports<'_>, write_residues: bool) -> Result<Self> {
        let residue_tables = if write_residues {
            let mut coefficients = out.stream("amino_acid_coefficients.tsv")?;
            let mut residues = out.stream("residue_effects.tsv")?;
            coefficients.write_all(b"model_id\torthogroup\tposition_1based\tresidue\ttraining_mean\tcoefficient\tfeature_scale\n")?;
            residues.write_all(b"model_id\torthogroup\tposition_1based\tresidue\ttraining_mean\tcoefficient\teffect\tfeature_scale\n")?;
            Some((coefficients, residues))
        } else {
            None
        };
        let mut sites = out.writer("site_importance.tsv")?;
        let mut ogs = out.writer("orthogroup_importance.tsv")?;
        for (file, index) in [
            (&mut sites, "position_1based"),
            (&mut ogs, "retained_sites"),
        ] {
            file.write_record([
                "model_id",
                "rank",
                "orthogroup",
                index,
                "raw_importance",
                "importance",
                "cumulative_importance",
                "midrank",
            ])?;
        }
        Ok(Self {
            residue_tables,
            sites,
            tree_sites: None,
            ogs,
        })
    }

    pub fn flush(&mut self) -> Result<()> {
        if let Some((coefficients, residues)) = &mut self.residue_tables {
            coefficients.flush()?;
            residues.flush()?;
        }
        self.sites.flush()?;
        self.ogs.flush()?;
        Ok(())
    }

    pub fn summarize(
        mut tables: Option<&mut Self>,
        model: usize,
        x: &AminoDesign<'_>,
        w: &[f64],
        slopes: Slopes<'_>,
        enrichment: Option<(&mut crate::enrichment::Report, &str)>,
        reports: &mut SiteReports,
    ) -> Result<(usize, Vec<crate::importance::Score>)> {
        match slopes {
            Slopes::Dense(b) => ensure!(b.len() == x.features, "invalid coefficient count"),
            Slopes::Sparse(b) => ensure!(
                b.windows(2).all(|v| v[0].0 < v[1].0) && b.last().is_none_or(|v| v.0 < x.features),
                "invalid coefficient order"
            ),
        }
        let mass = w.iter().sum::<f64>();
        let mut nonzero = 0;
        let write_residues = tables.as_ref().is_some_and(|t| t.residue_tables.is_some());
        let detail = tables.is_some();
        let collect = detail
            || enrichment.is_some()
            || reports.compact.is_some()
            || reports.selected.is_some();
        let mut raw = Vec::new();
        if enrichment.is_some() {
            raw.reserve_exact(x.site_count());
        }
        let mut sites = if detail {
            Vec::with_capacity(x.site_count())
        } else {
            Vec::new()
        };
        let mut ogs = Vec::with_capacity(x.segments.len());
        // Bound serialized rows in flight, allowing one large OG on its own.
        // Collect in input order so summation and output are deterministic.
        let mut remaining = x.segments.as_slice();
        while let Some(first) = remaining.first() {
            let mut n = 1;
            while n < remaining.len().min(32)
                && remaining[n].first + remaining[n].means.len() - first.first <= 128 * 1024
            {
                n += 1;
            }
            let (batch, tail) = remaining.split_at(n);
            remaining = tail;
            let parts = batch
                .par_iter()
                .map(|seg| {
                    let og = x.store.profiles[seg.og].orthogroup.as_str();
                    report(model, seg, og, w, mass, slopes, (write_residues, collect))
                })
                .collect::<Result<Vec<_>>>()?;
            for part in parts {
                if let Some(keys) = &mut reports.selected
                    && part.og.raw > 0.
                {
                    keys.insert((model, part.og.og.to_owned()), leading_sites(&part.sites));
                }
                if let Some(out) = reports.compact.as_mut() {
                    for s in &part.sites {
                        out.serialize((model, s.og, s.index, s.raw))?;
                    }
                }
                if enrichment.is_some() {
                    raw.extend(part.sites.iter().map(|s| s.raw));
                }
                if let Some(t) = tables.as_mut() {
                    if let Some((coefficients, residues)) = &mut t.residue_tables {
                        coefficients.write_all(&part.coefficients)?;
                        residues.write_all(&part.residues)?;
                    }
                    if let Some(keys) = &mut t.tree_sites
                        && part.og.raw > 0.
                        && let Some(site) = part
                            .sites
                            .iter()
                            .max_by(|a, b| a.raw.total_cmp(&b.raw).then(b.index.cmp(&a.index)))
                    {
                        keys.insert((model, site.og.to_owned()), site.index);
                    }
                    sites.extend(part.sites);
                }
                ogs.push(part.og);
                nonzero += part.nonzero;
            }
        }
        if let Some((r, name)) = enrichment {
            let mut start = 0;
            r.add(
                name,
                ogs.iter().map(|og| {
                    let end = start + og.index;
                    let group = &raw[start..end];
                    start = end;
                    (og.og, group)
                }),
            )?;
        }
        let scores = x
            .segments
            .iter()
            .zip(&ogs)
            .map(|(seg, s)| crate::importance::Score {
                index: seg.og,
                raw: s.raw,
                expression: None,
            })
            .collect();
        if let Some(t) = tables {
            ranks(&mut t.sites, model, sites)?;
            ranks(&mut t.ogs, model, ogs)?;
        }
        Ok((nonzero, scores))
    }
}

fn report<'a>(
    model: usize,
    seg: &Segment,
    og: &'a str,
    w: &[f64],
    mass: f64,
    slopes: Slopes<'_>,
    (detail, collect): (bool, bool),
) -> Result<Part<'a>> {
    let rows = || {
        csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_writer(Vec::new())
    };
    let mut coefficients = detail.then(rows);
    let mut residues = detail.then(rows);
    let mut nonzero = 0;
    let mut sites = if collect {
        Vec::with_capacity(seg.sites.len())
    } else {
        Vec::new()
    };
    let mut site_score = vec![0.; w.len()];
    let mut og_score = vec![0.; w.len()];
    for (k, (idx, beta, active)) in slopes.sites(seg).enumerate() {
        let position = idx.position + 1;
        // Shift before centering so a common slope at a site
        // contributes exactly zero even for rounded frequencies.
        let anchor = beta[idx.mask.trailing_zeros() as usize];
        let offset = idx
            .residues()
            .zip(&seg.means[idx.first..])
            .map(|(a, &mu)| (beta[a] - anchor) * mu)
            .sum::<f64>();
        let mut effect = [0.; NO_SINGLE as usize + 1];
        for (a, &mu) in idx.residues().zip(&seg.means[idx.first..]) {
            effect[a] = ((beta[a] - anchor) - offset) * idx.scale;
            ensure!(effect[a].is_finite(), "nonfinite amino-acid effect");
            let fields = (model, og, position, ALPHABET[a] as char, mu, beta[a]);
            if beta[a] != 0. {
                if let Some(coefficients) = &mut coefficients {
                    coefficients.serialize((fields, idx.scale))?;
                }
                nonzero += usize::from(crate::solver::is_reported_nonzero(beta[a]));
            }
            if let Some(residues) = &mut residues {
                residues.serialize((fields, effect[a], idx.scale))?;
            }
        }
        let raw = if active {
            // For a mixture, sum_a f_ia (beta_a - muᵀbeta).
            // The NO_SINGLE slot leaves truly missing calls neutral.
            let start = k * w.len();
            for (u, &code) in site_score.iter_mut().zip(&seg.codes[start..]) {
                *u = effect[code as usize];
            }
            seg.mixtures(k, |i, call| {
                site_score[i] = call.iter().map(|&(a, f)| f * effect[a as usize]).sum();
            });
            for (z, u) in og_score.iter_mut().zip(&site_score) {
                *z += u;
            }
            if collect {
                weighted_sd(&site_score, w, mass)
            } else {
                0.
            }
        } else {
            0.
        };
        if collect {
            sites.push(Score {
                og,
                index: position,
                raw,
            });
        }
    }
    let finish = |writer: Option<csv::Writer<Vec<u8>>>| -> Result<Vec<u8>> {
        Ok(match writer {
            Some(out) => out.into_inner()?,
            None => Vec::new(),
        })
    };
    Ok(Part {
        sites,
        og: Score {
            og,
            index: seg.sites.len(),
            raw: weighted_sd(&og_score, w, mass),
        },
        coefficients: finish(coefficients)?,
        residues: finish(residues)?,
        nonzero,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amino::Store;
    use std::fs;

    #[test]
    fn top_two_active_sites_break_ties_by_position_then_display_in_sequence_order() {
        let make = |index, raw| Score {
            og: "a",
            index,
            raw,
        };
        assert_eq!(
            leading_sites(&[make(5, 3.), make(6, 2.), make(1, 2.), make(2, 0.)]),
            [1, 5]
        );
        assert_eq!(leading_sites(&[make(8, 0.), make(2, 1.)]), [2]);
        assert!(leading_sites(&[make(4, 0.)]).is_empty());
    }

    #[test]
    fn common_offsets_and_cancelling_sites() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path();
        fs::create_dir(p.join("og")).unwrap();
        fs::write(p.join("meta.tsv"), "id\na\nb\nc\n").unwrap();
        fs::write(p.join("og/OG.fa"), ">a\nAA\n>b\nCC\n>c_1\nAA\n>c_2\nCC\n").unwrap();
        fs::write(p.join("data.yml"),"dataset:\n  metadata: {path: meta.tsv, sample_id_col: id}\n  amino_acid: {alignment_dir: og, aggregation: aa_frequency}\n").unwrap();
        let store = Store::open(&p.join("data.yml")).unwrap();
        let x = AminoDesign::build(&store, &[vec![0, 1, 2]], Default::default()).unwrap();
        let mut t = Effects::open(
            Reports {
                path: p,
                compression: crate::config::OutputCompression::None,
            },
            true,
        )
        .unwrap();
        for (k, b) in [[2., 0., 0., 2.], [0., -2., 4., 6.]]
            .into_iter()
            .enumerate()
        {
            Effects::summarize(
                Some(&mut t),
                k + 1,
                &x,
                &[1., 1., 2.],
                Slopes::Dense(&b),
                None,
                &mut SiteReports::default(),
            )
            .unwrap();
        }
        t.flush().unwrap();
        let read = |name| {
            csv::ReaderBuilder::new()
                .delimiter(b'\t')
                .from_path(p.join(name))
                .unwrap()
                .records()
                .map(Result::unwrap)
                .collect::<Vec<_>>()
        };
        let sites = read("site_importance.tsv");
        assert_eq!(sites.len(), 4);
        for row in &sites {
            assert!((row[4].parse::<f64>().unwrap() - 0.5f64.sqrt()).abs() < 1e-12);
            assert_eq!(row[5].parse::<f64>().unwrap(), 0.5);
        }
        let ogs = read("orthogroup_importance.tsv");
        assert_eq!(ogs.len(), 2);
        for row in ogs {
            for j in 4..7 {
                assert_eq!(row[j].parse::<f64>().unwrap(), 0.);
            }
        }
        // The two sites cancel in the net OG report but retain their full
        // positive masses in the site-level enrichment, even without detail.
        fs::write(
            p.join("terms.tsv"),
            "orthogroup\tcollection\tterm\nOG\tcustom\tX\n",
        )
        .unwrap();
        let mut settings: crate::enrichment::Options =
            serde_saphyr::from_str("annotations: terms.tsv\nn_draws: 19").unwrap();
        settings.resolve(p).unwrap();
        let mut r = crate::enrichment::Report::open(
            Reports {
                path: p,
                compression: crate::config::OutputCompression::None,
            },
            Some(&settings),
            true,
            std::iter::empty(),
        )
        .unwrap()
        .unwrap();
        Effects::summarize(
            None,
            3,
            &x,
            &[1., 1., 2.],
            Slopes::Dense(&[2., 0., 0., 2.]),
            Some((&mut r, "cancelling")),
            &mut SiteReports::default(),
        )
        .unwrap();
        let enrichment = read("enrichment.tsv");
        assert_eq!(enrichment.len(), 1);
        assert_eq!(&enrichment[0][8], "2");
        assert_eq!(enrichment[0][9].parse::<f64>().unwrap(), 1.);
        assert_eq!(enrichment[0][12].parse::<f64>().unwrap(), 1.);
        let effects = read("residue_effects.tsv");
        assert_eq!(effects.len(), 8);
        for j in 0..4 {
            assert_eq!(&effects[j][6], &effects[4 + j][6]);
        }
    }
}
