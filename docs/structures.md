# Mapping amino-acid sites to protein structures

For automatic structure lookup, use OrthoDB orthogroup IDs and specify
the exact release used to assign them. The [quickstart](quickstart.md)
uses synthetic IDs. For custom IDs, supply a [local reference catalog](#local-reference-catalog).

Add `structure` to an [amino-acid training configuration](../examples/run_amino_acid.yml)
for `full_run` or `final_fit`. The default alignment uses representatives
marked in `representative_pair_id`. If your metadata lacks that column,
use all training samples as in this example.

```yaml
structure:
  orthodb_release: v12.2
  mafft_backbone: training
```

To annotate a completed fit, save just the `structure` section as
`structures.yml`. Keep the original alignments available and replace
`runs/amino_acid` with your run directory.

```sh
phenoradar annotate-sites runs/amino_acid -c structures.yml --out runs/structures
```

Both detailed and compact site reports work. For each condition the default
is the top 20 positive-importance OGs.
By default the command queries OrthoDB and UniProt for non-fragment
references with identical member sequences, then PDBe, PDB, SIFTS and
AlphaFold DB for available structures. These requests use public IDs.
Large OGs can require many requests. Keep the cache to reuse downloads and
alignments, use a new directory to refresh them, or set `offline: true`
to prevent requests.

PhenoRadar uses the bundled MAFFT implementation to add each reference separately.
Choose the rows of the original alignment with `structure.mafft_backbone`.

- `representatives` (default) keeps only final training samples with nonempty,
  non-`NA` IDs in `representative_pair_col` (default `representative_pair_id`).
  Mark at most one sample per group and trait state. Missing representatives
  are reported and never replaced. Keep the original metadata for replay.
- `training` uses all final training samples for the condition. Choose this
  if your metadata has no representative column.
- `all` uses every non-excluded sample, including non-training rows.

All copies and original columns are retained for the chosen samples.
These options affect only reference mapping. They do not rebuild the
original alignment or change the fit. See `structures/mafft_backbones.tsv`
for row counts and alignment hashes. Identical backbones share cached maps.

For each OG and source, maximize the fraction
of **all** retained site importance mapped to matching residues with Cα
coordinates in the first model. Experimental chains use SIFTS author
residue IDs including insertion codes. Predicted chains must match the
declared UniProt sequence span. Candidates need positive mapped importance.

- For exact ties among experimental chains, prefer smaller Å values when
  all tied candidates share a known method and have reported resolutions.
- For exact ties among predictions, prefer higher mean pLDDT weighted by
  the importance of matched sites. Remaining ties use accession, structure
  ID and chain ID in ascending order.

Read `structures/summary.tsv` for selections and `issues.tsv` for incomplete
lookups. Each condition and OG has a candidate table. Selected structures
include the reference, coordinates, `sites.tsv` and a PyMOL script. The
display limit affects only the highest-ranked matched positive sites.

## Draw the selected chain

Set `structure.render: true` or run `pymol -cq render.py` in a selected
directory. Only drawing needs PyMOL. The three perpendicular overviews
(`front.png`, `side.png`, `top.png`) are transparent 2000 × 1500 PNGs.
The camera is chosen separately for each structure to reduce overlap.

- Cα spheres show the top three mapped sites in dark green and the rest
  in teal. Verified single-residue UniProt active sites are orange and
  binding sites violet. At shared positions the first applicable color
  wins. Labels use UniProt numbering, with `*` for an overlapping active
  site and `+` for an overlapping binding site. Labels may be omitted
  when space is tight.
- Prediction overviews omit consecutive terminal residues below
  `focus_min_plddt` (default 50) while retaining every marker. Set it to
  0 to keep the whole chain. This only affects the display.
- Open `pymol sites.pse` to rotate or edit. Recall `front`, `side` or `top`
  for the labeled views. Use `rotate` or `back` without fixed labels,
  `full_chain` for all coordinates or `markers` for spheres alone.
  Named selections use `site_<alignment column>`, `active_sites` and
  `binding_sites` when present. `render_views.json` records each camera,
  residue range and label list.

Use `site_context.tsv` to check apparent proximity in 3D. Distances are
between Cα atoms and do not establish direct ligand contact.

## Reference features and distances

With structure mapping enabled, `functional_annotation` defaults to `true`.
These annotations describe the selected UniProt reference. They do not
establish function in the training species or affect structure selection.

- `reference_features.tsv` lists exact canonical sites and regions, including
  active and binding sites, modifications, domains, transmembrane segments
  and targeting peptides. Each row retains available ligand and evidence
  identifiers (ECO codes and sources such as PubMed).
- `site_context.tsv` links every retained alignment column to overlapping
  features by index. Sequence annotations can be present without coordinates.
  Distances in Å are to the nearest single-residue active and binding sites
  on the same chain, including sites outside the fitted columns. Both Cα
  atoms must be observed and match the reference unambiguously. Alternate
  locations use highest occupancy, then ascending location ID. Equal distances
  use the smaller UniProt position. Zero means coincident coordinates and a
  blank means no distance could be measured.
- `structures/annotation_status.tsv` records the reference species, taxon ID,
  UniProt entry type, versions, JSON hash and counts per selection. Missing
  entries or mismatched accessions or sequences yield `unavailable` and skip
  the two annotation tables for that selection.

## Local OrthoDB tables

To avoid per-gene OrthoDB requests, supply the matching release's files
(or extracts for the OGs of interest) in plain text, gzip or Zstandard format.

```yaml
structure:
  orthodb_release: v12.2
  orthodb_tables:
    members: odb12v2_OG2genes.tab.gz
    genes: odb12v2_genes.tab.gz
    proteins: odb12v2_og_aa_fasta.gz
```

The first two inputs are the original headerless tables. Supply all members
of each requested OG and a gene record for each member. The genes table
provides the UniProt IDs in column 5. Each FASTA header starts with the
OrthoDB gene ID or the exact versioned original protein accession from
column 3 (e.g. `NP_123456.2`). The command reads each file once across
conditions for matching. Check the release yourself for renamed extracts.

UniProt and structure lookups still use the network or cache. Only
non-fragment UniProt entries matching the full protein sequence qualify.
Check `structures/reference_discovery.tsv` for the IDs, matches and exclusion
reasons. Missing sequences for linked genes flag the affected OG in
`issues.tsv`. The command cannot detect members omitted from an extract.

## Local reference catalog

Use `structure.catalog` instead of `orthodb_tables` for previously verified OG membership.
Use one entry per OG and accession. For offline annotations, supply a UniProtKB
JSON file via `uniprot_json` relative to the catalog, or use a populated cache.
Without a file, the command checks the cache and, if online, queries UniProt.
Omit `structures` to look up structures, or list coordinate files relative to
the catalog. Use PDB or mmCIF and
SIFTS XML (optionally gzipped) for experimental chains. Predicted coordinates
use the Cα B-factor field for pLDDT and default to the complete reference.
For a fragment set `sequence_start` and `sequence_end` (1-based inclusive).
The following illustrates the file layout with example IDs and sequences.

```json
{
  "orthodb_release": "v12.2",
  "references": [{
    "orthogroup": "example_og", "orthodb_gene_ids": ["example_gene"],
    "membership_verified": true, "accession": "EXAMPLE",
    "sequence": "ACDEFGHIK", "fragment": false, "uniprot_json": "EXAMPLE.json",
    "structures": [
      {"source": "experimental", "structure_id": "1XYZ", "chain": "A",
       "path": "1xyz.cif", "sifts": "1xyz.xml.gz",
       "method": "X-ray diffraction", "resolution": 2.3},
      {"source": "predicted", "structure_id": "AF-EXAMPLE-F1", "chain": "A",
       "path": "example.cif"}
    ]
  }]
}
```

[All guides](guide.md)
