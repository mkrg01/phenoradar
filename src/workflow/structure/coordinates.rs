//! PDB residue numbers are author IDs, possibly negative or with insertions.
//! Use residue-level SIFTS links, never a chain-wide numbering offset.
use super::{Reference, Source, Structure};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use pdbtbx::{ReadOptions, StrictnessLevel};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::Path,
};

pub(super) struct Residue {
    pub auth: String,
    pub aa: char,
    pub plddt: Option<f64>,
    pub ambiguous: bool,
    pub ca: Option<[f64; 3]>,
}

impl Residue {
    pub(super) fn matches(&self, aa: char) -> bool {
        !self.ambiguous && self.aa == aa && crate::amino::ALPHABET.contains(&(aa as u8))
    }
}
fn letter(name: &str) -> char {
    let triplets = [
        "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO",
        "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
    ];
    triplets
        .iter()
        .position(|&s| s == name)
        .map_or('X', |i| crate::amino::ALPHABET[i] as char)
}

struct Atom {
    auth: String,
    aa: char,
    number: isize,
    b: f64,
    ca: [f64; 3],
}
// Some ModelCIF files explicitly mark crystal symmetry as unknown.
// pdbtbx 0.12 panics on this optional value. Omit only the missing item
// from the parser input, keeping the downloaded coordinates untouched.
fn model_cif(text: &str) -> String {
    text.split_inclusive('\n')
        .filter(|line| {
            let mut fields = line.split_whitespace();
            !(fields.next() == Some("_symmetry.space_group_name_H-M")
                && matches!(fields.next(), Some("?" | "."))
                && fields.next().is_none())
        })
        .collect()
}

fn atoms(st: &Structure) -> Result<Vec<Atom>> {
    let path = st.path.to_str().context("invalid coordinate path")?;
    let predicted = (st.source == Source::Predicted && path.ends_with(".cif"))
        .then(|| std::fs::read_to_string(path))
        .transpose()?;
    let (pdb, _) = std::panic::catch_unwind(|| {
        let mut options = ReadOptions::default();
        options
            .set_level(StrictnessLevel::Loose)
            .set_only_first_model(true)
            .set_only_atomic_coords(true);
        if let Some(text) = predicted {
            options
                .set_format(pdbtbx::Format::Mmcif)
                .read_raw(std::io::BufReader::new(model_cif(&text).as_bytes()))
        } else {
            options.read(path)
        }
    })
    .map_err(|_| anyhow::anyhow!("coordinate parser failed"))?
    .map_err(|e| anyhow::anyhow!("cannot read {path}: {:?}", e.first()))?;
    let mut result = vec![];
    for chain in pdb.chains().filter(|c| c.id() == st.chain) {
        for r in chain.residues() {
            // Select alternate locations independently of the file's row order.
            let ca = r
                .conformers()
                .flat_map(|c| c.atoms().map(move |a| (c.alternative_location(), a)))
                .filter(|(_, a)| {
                    let (x, y, z) = a.pos();
                    a.name() == "CA"
                        && a.occupancy() > 0.
                        && x.is_finite()
                        && y.is_finite()
                        && z.is_finite()
                })
                .min_by(|(id_a, a), (id_b, b)| {
                    b.occupancy().total_cmp(&a.occupancy()).then(id_a.cmp(id_b))
                });
            let Some((_, ca)) = ca else {
                continue;
            };
            let (x, y, z) = ca.pos();
            let number = r.serial_number();
            let auth = format!("{number}{}", r.insertion_code().unwrap_or(""));
            let aa = letter(r.name().unwrap_or(""));
            result.push(Atom {
                auth,
                aa,
                number,
                b: ca.b_factor(),
                ca: [x, y, z],
            });
        }
    }
    ensure!(
        !result.is_empty(),
        "no C-alpha coordinates for chain {}",
        st.chain
    );
    Ok(result)
}
pub(super) fn read(r: &Reference, st: &Structure) -> Result<BTreeMap<usize, Residue>> {
    let atoms = atoms(st)?;
    match st.source {
        Source::Experimental => {
            let p = st
                .sifts
                .as_deref()
                .context("SIFTS mapping required for experimental structures")?;
            let xml = xml(p)?;
            experimental(&xml, r, st, &atoms)
        }
        Source::Predicted => predicted(r, st, &atoms),
    }
}

fn xml(path: &Path) -> Result<String> {
    let mut text = String::new();
    let file = File::open(path)?;
    if path.extension().is_some_and(|s| s == "gz") {
        MultiGzDecoder::new(file).read_to_string(&mut text)?;
    } else {
        let mut file = file;
        file.read_to_string(&mut text)?;
    }
    Ok(text)
}

fn experimental(
    xml: &str,
    r: &Reference,
    st: &Structure,
    atoms: &[Atom],
) -> Result<BTreeMap<usize, Residue>> {
    let doc = roxmltree::Document::parse(xml)?;
    let mut coords = BTreeMap::new();
    for a in atoms {
        coords
            .entry(a.auth.as_str())
            .and_modify(|a| *a = None)
            .or_insert(Some(a));
    }
    let mut links = BTreeMap::<usize, BTreeSet<&str>>::new();
    let mut inverse = BTreeMap::<&str, BTreeSet<usize>>::new();
    for row in doc
        .descendants()
        .filter(|n| n.tag_name().name() == "residue")
    {
        if row
            .children()
            .any(|n| n.text().is_some_and(|t| t.trim() == "Not_Observed"))
        {
            continue;
        }
        let xrefs = || {
            row.children()
                .filter(|n| n.tag_name().name() == "crossRefDb")
        };
        for u in xrefs().filter(|n| {
            n.attribute("dbSource") == Some("UniProt")
                && n.attribute("dbAccessionId") == Some(&r.accession)
        }) {
            let Some(pos) = u
                .attribute("dbResNum")
                .and_then(|s| s.parse::<usize>().ok())
            else {
                continue;
            };
            if !(1..=r.sequence.len()).contains(&pos) {
                continue;
            }
            if let Some(aa) = u.attribute("dbResName")
                && aa.len() == 1
                && aa.as_bytes()[0] != r.sequence.as_bytes()[pos - 1]
            {
                continue;
            }
            for p in xrefs().filter(|n| {
                n.attribute("dbSource") == Some("PDB")
                    && n.attribute("dbChainId") == Some(&st.chain)
                    && n.attribute("dbAccessionId")
                        .is_some_and(|s| s.eq_ignore_ascii_case(&st.structure_id))
            }) {
                let Some(auth) = p.attribute("dbResNum").filter(|s| *s != "null") else {
                    continue;
                };
                links.entry(pos).or_default().insert(auth);
                inverse.entry(auth).or_default().insert(pos);
            }
        }
    }
    ensure!(
        !links.is_empty(),
        "no residue links for this accession, structure and chain in SIFTS"
    );
    let mut map = BTreeMap::new();
    for (pos, ids) in links {
        let auth = *ids.first().unwrap();
        let ambiguous = ids.len() != 1 || inverse[auth].len() != 1;
        if ambiguous || coords.contains_key(auth) {
            let atom = coords.get(auth).copied().flatten();
            map.insert(
                pos,
                Residue {
                    auth: auth.to_owned(),
                    aa: atom.map_or('X', |a| a.aa),
                    ca: atom.map(|a| a.ca),
                    plddt: None,
                    ambiguous,
                },
            );
        }
    }
    Ok(map)
}

fn predicted(r: &Reference, st: &Structure, atoms: &[Atom]) -> Result<BTreeMap<usize, Residue>> {
    let first = st.sequence_start.unwrap_or(1);
    let last = st.sequence_end.unwrap_or(r.sequence.len());
    ensure!(
        first > 0 && last <= r.sequence.len() && last >= first,
        "unexpected predicted sequence span"
    );
    // A fragment can start at residue 1 or at its UniProt position. Require
    // a unique numbering scheme. Missing Cα atoms must leave gaps in the map.
    let matches = |offset: usize| {
        atoms.iter().all(|a| {
            let Some(pos) = usize::try_from(a.number)
                .ok()
                .and_then(|n| n.checked_add(offset))
            else {
                return false;
            };
            a.number > 0
                && a.auth == a.number.to_string()
                && (first..=last).contains(&pos)
                && r.sequence.as_bytes()[pos - 1] == a.aa as u8
        })
    };
    let offset = match (matches(0), first > 1 && matches(first - 1)) {
        (true, false) => 0,
        (false, true) => first - 1,
        (true, true) => anyhow::bail!("ambiguous predicted residue numbering"),
        (false, false) => anyhow::bail!("predicted coordinates differ from the reference"),
    };
    let mut map = BTreeMap::new();
    for a in atoms {
        let pos = a.number as usize + offset;
        ensure!(
            !map.contains_key(&pos),
            "duplicate predicted residue at {pos}"
        );
        ensure!((0.0..=100.).contains(&a.b), "invalid pLDDT at {pos}");
        map.insert(
            pos,
            Residue {
                auth: a.auth.clone(),
                aa: a.aa,
                ca: Some(a.ca),
                plddt: Some(a.b),
                ambiguous: false,
            },
        );
    }
    Ok(map)
}

#[test]
fn alternate_ca_uses_occupancy_then_location_id_in_either_order() {
    let dir = tempfile::tempdir().unwrap();
    let st = Structure {
        source: Source::Experimental,
        structure_id: "1ABC".into(),
        chain: "A".into(),
        path: dir.path().join("alternate.pdb"),
        method: None,
        resolution: None,
        sifts: None,
        sequence_start: None,
        sequence_end: None,
    };
    for (a, b, expected) in [(0.5, 0.5, 1.), (0.4, 0.6, 2.)] {
        let first = format!(
            "ATOM      1  CA AGLY A 522       1.000   0.000   0.000{a:6.2} 29.74           C  \n"
        );
        let second = format!(
            "ATOM      2  CA BGLY A 522       2.000   0.000   0.000{b:6.2} 29.08           C  \n"
        );
        for rows in [format!("{first}{second}"), format!("{second}{first}")] {
            std::fs::write(&st.path, rows + "END\n").unwrap();
            let found = atoms(&st).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].ca[0], expected);
        }
    }
}

#[test]
fn sifts_author_insertions_unobserved_and_ambiguous_links() {
    let r = Reference {
        orthogroup: "og".into(),
        orthodb_gene_ids: vec!["gene".into()],
        membership_verified: true,
        accession: "U".into(),
        sequence: "ACTS".into(),
        fragment: false,
        uniprot_json: None,
        structures: None,
    };
    let s = Structure {
        source: Source::Experimental,
        structure_id: "1ABC".into(),
        chain: "A".into(),
        path: Default::default(),
        method: None,
        resolution: None,
        sifts: None,
        sequence_start: None,
        sequence_end: None,
    };
    let mut xml = "<entry xmlns=\"https://example.org/sifts\">".to_string();
    for (p, a) in [(1, "-2A"), (2, "1"), (3, "3"), (3, "4"), (4, "10")] {
        let detail = if p == 2 {
            "<residueDetail>Not_Observed</residueDetail>"
        } else {
            ""
        };
        xml += &format!(
            r#"<residue><crossRefDb dbSource="UniProt" dbAccessionId="U" dbResNum="{p}"/><crossRefDb dbSource="PDB" dbAccessionId="1abc" dbChainId="A" dbResNum="{a}"/>{detail}</residue>"#
        );
    }
    let atoms = ["-2A", "1", "3", "4"].map(|id| Atom {
        auth: id.to_owned(),
        aa: 'A',
        number: 0,
        b: 90.,
        ca: [1., 2., 3.],
    });
    let mapped = experimental(&(xml + "</entry>"), &r, &s, &atoms).unwrap();
    assert_eq!(mapped.len(), 2);
    assert_eq!(mapped[&1].auth, "-2A");
    assert!(mapped[&1].plddt.is_none());
    assert_eq!(mapped[&1].ca, Some([1., 2., 3.]));
    assert!(mapped[&3].ambiguous);
}

#[test]
fn predicted_gaps_preserve_positions_and_low_confidence() {
    let r = Reference {
        orthogroup: "og".into(),
        orthodb_gene_ids: vec!["g".into()],
        membership_verified: true,
        accession: "U".into(),
        sequence: "TACDS".into(),
        fragment: false,
        uniprot_json: None,
        structures: None,
    };
    let st = Structure {
        source: Source::Predicted,
        structure_id: "AF-U-F1".into(),
        chain: "A".into(),
        path: Default::default(),
        method: None,
        resolution: None,
        sifts: None,
        sequence_start: Some(2),
        sequence_end: Some(4),
    };
    let mut atoms = [
        Atom {
            auth: "1".into(),
            number: 1,
            aa: 'A',
            b: 20.,
            ca: [1., 2., 3.],
        },
        Atom {
            auth: "3".into(),
            number: 3,
            aa: 'D',
            b: 85.,
            ca: [4., 5., 6.],
        },
    ];
    let result = predicted(&r, &st, &atoms).unwrap();
    assert!(!result.contains_key(&3));
    assert_eq!(result[&2].plddt, Some(20.));
    assert_eq!(result[&4].auth, "3");
    assert_eq!(result[&4].ca, Some([4., 5., 6.]));
    atoms[1].aa = 'W';
    assert!(predicted(&r, &st, &atoms).is_err());
}

#[test]
fn omit_only_unassigned_symmetry_in_model_cif() {
    let data = "_symmetry.space_group_name_H-M   ? \n_atom_site.foo ?\n";
    assert_eq!(model_cif(data), "_atom_site.foo ?\n");
    let known = "_symmetry.space_group_name_H-M 'P 1'\n";
    assert_eq!(model_cif(known), known);
}
