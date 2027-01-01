//! Compare whole tie groups. Pairwise skipping of incomparable resolutions
//! could make the result depend on the order in which candidates arrive.
use super::{Candidate, Reference, Source, coordinates::Residue};
use serde::Serialize;
use std::collections::BTreeMap;

pub(super) struct Site {
    pub position: usize,
    pub weight: f64,
}

#[derive(Serialize, Clone)]
pub(super) struct Mapped {
    pub position_1based: usize,
    pub raw_importance: f64,
    pub uniprot_position: Option<usize>,
    pub reference_aa: Option<char>,
    pub auth_residue: Option<String>,
    pub observed_aa: Option<char>,
    pub status: &'static str,
    pub plddt: Option<f64>,
    pub displayed: bool,
}
pub(super) struct Score {
    mass: f64,
    pub coverage: f64,
    pub plddt: Option<f64>,
    pub sites: Vec<Mapped>,
}

impl Score {
    pub(super) fn ordered(&self) -> Vec<&Mapped> {
        let mut ordered: Vec<_> = self.sites.iter().collect();
        ordered.sort_by(|a, b| {
            b.raw_importance
                .total_cmp(&a.raw_importance)
                .then(a.position_1based.cmp(&b.position_1based))
        });
        ordered
    }
}

// Sum in alignment-column order, including very small positive contributions.
fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut err) = (0_f64, 0.);
    for v in values {
        let next = s + v;
        err += if s >= v {
            (s - next) + v
        } else {
            (v - next) + s
        };
        s = next;
    }
    s + err
}

pub(super) fn evaluate(
    sites: &[Site],
    map: &BTreeMap<usize, usize>,
    residues: &BTreeMap<usize, Residue>,
    reference: &Reference,
) -> Score {
    let rows: Vec<_> = sites
        .iter()
        .map(|site| {
            let pos = map.get(&site.position).copied();
            let aa = pos.map(|p| reference.sequence.as_bytes()[p - 1] as char);
            let r = pos.and_then(|p| residues.get(&p));
            let status = match (aa, r) {
                (None, _) => "unmapped",
                (_, None) => "unobserved",
                (_, Some(r)) if r.ambiguous => "ambiguous",
                (Some(a), Some(r)) if !r.matches(a) => "mismatch",
                _ => "match",
            };
            Mapped {
                position_1based: site.position,
                raw_importance: site.weight,
                uniprot_position: pos,
                reference_aa: aa,
                auth_residue: r.filter(|r| !r.ambiguous).map(|r| r.auth.clone()),
                observed_aa: r.filter(|r| !r.ambiguous).map(|r| r.aa),
                status,
                plddt: r.and_then(|r| r.plddt),
                displayed: false,
            }
        })
        .collect();
    let total = sum(sites.iter().map(|s| s.weight));
    let positive = || {
        rows.iter()
            .filter(|r| r.status == "match" && r.raw_importance > 0.)
    };
    let mass = sum(positive().map(|r| r.raw_importance));
    let plddt = (mass > 0. && positive().all(|r| r.plddt.is_some()))
        .then(|| sum(positive().map(|r| r.raw_importance * r.plddt.unwrap())) / mass);
    Score {
        mass,
        coverage: if total > 0. { mass / total } else { 0. },
        plddt,
        sites: rows,
    }
}

pub(super) fn choose(
    source: Source,
    refs: &[Reference],
    all: &[Candidate],
    i: usize,
) -> (Option<usize>, &'static str) {
    let mut tied: Vec<_> = (0..all.len())
        .filter(|&k| all[k].structure.source == source && all[k].scores[i].mass > 0.)
        .collect();
    if tied.is_empty() {
        return (None, "");
    }
    if tied.len() == 1 {
        return (Some(tied[0]), "only_eligible");
    }
    // Identical denominator within a fitted OG. No rounding, cutoffs or site counts.
    let mass = |k: usize| all[k].scores[i].mass;
    let max = tied.iter().map(|&k| mass(k)).fold(0., f64::max);
    tied.retain(|&k| mass(k) == max);
    if tied.len() == 1 {
        return (Some(tied[0]), "weighted_coverage");
    }
    let method = all[tied[0]].structure.method.as_deref();
    let quality = |k: usize| match source {
        Source::Predicted => all[k].scores[i].plddt,
        Source::Experimental => {
            let st = &all[k].structure;
            match (method, st.method.as_deref()) {
                (Some(a), Some(b))
                    if !a.trim().is_empty() && a.trim().eq_ignore_ascii_case(b.trim()) =>
                {
                    st.resolution.map(|x| -x)
                }
                _ => None,
            }
        }
    };
    if tied.iter().all(|&k| quality(k).is_some()) {
        let best = tied
            .iter()
            .filter_map(|&k| quality(k))
            .fold(f64::NEG_INFINITY, f64::max);
        tied.retain(|&k| quality(k) == Some(best));
        if tied.len() == 1 {
            return (
                Some(tied[0]),
                if source == Source::Predicted {
                    "weighted_plddt"
                } else {
                    "resolution"
                },
            );
        }
    }
    let winner = tied.into_iter().min_by_key(|&k| {
        let c = &all[k];
        (
            &refs[c.reference].accession,
            &c.structure.structure_id,
            &c.structure.chain,
        )
    });
    (winner, "identifier")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::structure::Structure;

    fn reference(id: &str) -> Reference {
        Reference {
            orthogroup: "og".into(),
            accession: id.into(),
            orthodb_gene_ids: vec!["gene".into()],
            membership_verified: true,
            fragment: false,
            sequence: "ACDE".into(),
            uniprot_json: None,
            structures: None,
        }
    }
    fn scored(weights: [f64; 4], observed: &[(usize, f64)]) -> Score {
        let sites: Vec<_> = weights
            .into_iter()
            .enumerate()
            .map(|(j, w)| Site {
                position: j + 1,
                weight: w,
            })
            .collect();
        let r = reference("P");
        let map = (1..=4).map(|p| (p, p)).collect();
        let residues = observed
            .iter()
            .map(|&(p, q)| {
                (
                    p,
                    Residue {
                        auth: p.to_string(),
                        aa: r.sequence.as_bytes()[p - 1] as char,
                        plddt: Some(q),
                        ambiguous: false,
                        ca: Some([0.; 3]),
                    },
                )
            })
            .collect();
        evaluate(&sites, &map, &residues, &r)
    }
    fn candidate(id: &str, resolution: Option<f64>, score: Score) -> Candidate {
        Candidate {
            reference: 0,
            sha: String::new(),
            sifts_sha: None,
            scores: vec![score],
            coordinates: BTreeMap::new(),
            structure: Structure {
                source: Source::Experimental,
                structure_id: id.to_owned(),
                chain: "A".into(),
                path: Default::default(),
                method: Some("X-ray diffraction".into()),
                resolution,
                sifts: None,
                sequence_start: None,
                sequence_end: None,
            },
        }
    }
    #[test]
    fn strict_coverage_precedes_quality_and_zero_weight_sites_never_decide() {
        let refs = [reference("P")];
        let weights = [1., 1e-12, 0., 0.];
        let mut a = candidate(
            "A",
            Some(1.),
            scored(weights, &[(1, 99.), (3, 99.), (4, 99.)]),
        );
        let b = candidate("B", Some(3.), scored(weights, &[(1, 80.), (2, 80.)]));
        let mut choices = vec![b];
        choices.push(a);
        assert_eq!(
            choose(Source::Experimental, &refs, &choices, 0),
            (Some(0), "weighted_coverage")
        );
        a = choices.pop().unwrap();
        a.scores[0] = scored(weights, &[(1, 90.), (2, 90.), (3, 90.), (4, 90.)]);
        a.structure.resolution = Some(4.);
        choices.push(a);
        assert_eq!(
            choose(Source::Experimental, &refs, &choices, 0),
            (Some(0), "resolution")
        );
        for c in &mut choices {
            c.structure.source = Source::Predicted;
        }
        assert_eq!(
            choose(Source::Predicted, &refs, &choices, 0),
            (Some(1), "weighted_plddt")
        );
    }
    #[test]
    fn weighted_local_confidence_uses_mapped_importance_only() {
        let s = scored([6., 2., 8., 0.], &[(1, 90.), (2, 10.), (4, 0.)]);
        assert_eq!(s.coverage, 0.5);
        assert_eq!(s.plddt, Some(70.));
        for weights in [[0.; 4], [0., 1., 0., 0.]] {
            let c = candidate("A", Some(1.), scored(weights, &[(1, 100.)]));
            assert_eq!(
                choose(Source::Experimental, &[reference("P")], &[c], 0).0,
                None
            );
        }
    }
    #[test]
    fn mixed_or_missing_resolution_skips_quality_for_the_whole_tie() {
        let refs = [reference("P2"), reference("P1")];
        let c = |id, res| candidate(id, res, scored([1.; 4], &[(1, 90.)]));
        let mut all = vec![
            c("1BBB", Some(3.)),
            c("1AAA", Some(1.)),
            c("1CCC", Some(2.)),
        ];
        all[0].reference = 1;
        all[2].structure.method = Some("EM".into());
        for _ in 0..3 {
            let (i, basis) = choose(Source::Experimental, &refs, &all, 0);
            assert_eq!(basis, "identifier");
            assert_eq!(all[i.unwrap()].reference, 1);
            all.rotate_left(1);
        }
        all[2].structure.method = all[0].structure.method.clone();
        all[2].structure.resolution = None;
        assert_eq!(
            choose(Source::Experimental, &refs, &all, 0),
            (Some(0), "identifier")
        );
        all[0].reference = 0;
        assert_eq!(
            choose(Source::Experimental, &refs, &all, 0),
            (Some(1), "identifier")
        );
        all[0].structure.structure_id = "1AAA".into();
        all[1].structure.chain = "B".into();
        assert_eq!(
            choose(Source::Experimental, &refs, &all, 0),
            (Some(0), "identifier")
        );
    }
}
