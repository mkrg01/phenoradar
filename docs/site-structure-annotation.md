# Map selected sites onto protein structures

Use this report after an amino-acid or combined run to find full-length
residue numbers for selected alignment columns and locate them on available
protein structures.

## Annotate a run

Install `phenoradar[structure]` and put MAFFT on `PATH`. PyMOL is required
to render structures. For an existing run, prepare the reference catalog
using the run's OrthoDB release, then map the selected sites.

```bash
phenoradar prepare-site-references \
  --run-dir runs/RUN_ID --orthodb-release v12.2 --out references.json

phenoradar annotate-sites \
  --run-dir runs/RUN_ID --catalog references.json --out site_annotations
```

For a CV-only run, pass `--scope cv` to both commands. To generate the report
during model fitting, set `report.structure.enabled: true`. It goes to
`site_annotations/` in the run directory. Use `--no-render` with
`annotate-sites` to save the mappings without PyMOL.

## Find structures for particular sites

To look for an experimental structure covering a site of interest,
pass `--pdb-query-fasta queries.fa` to `prepare-site-references`. Each
record must be an ungapped protein sequence with its OG ID as the first
header token. The query is sent to the RCSB PDB search service. Use
`--sites sites.tsv` with `annotate-sites` to specify alignment columns.
The table needs `orthogroup` and `alignment_pos_1based` and can include a
boolean `required` column. Mark a site as required when the displayed chain
must contain a deposited Cα at that position.

The search path ranks experimental matches that cover the requested sites.
Check `pdb_site_candidates.tsv` for sequence and projection details before
interpreting the structure. Search matches can come from other species.
If no experimental chain qualifies, the workflow can use AlphaFold models
linked to verified OG members.

## Check coordinate mappings

The default OrthoDB reference workflow adds full-length verified OG members
to the original alignment with MAFFT while preserving the alignment columns.
It uses core columns callable in at least 80% of training species. Each
species contributes its best-matching gene to the median similarity used
to rank references. A reference must be full length and pass the coverage
and identity checks. The default minimum core coverage is 80% and the
minimum median identity is 30%. Check `selected_reference.json` and
`reference_species_matches.tsv` for the choice and its evidence.

Use `site_reference_map.tsv` to translate alignment columns into full-length
residue numbers. For structures, use `site_structure_map.tsv` to check the
chain, deposited residue number, and mapping status. Experimental mappings
use residue-level SIFTS. Unresolved sites remain in the tables.
See the [SIFTS documentation](https://www.ebi.ac.uk/pdbe/docs/sifts/methodology.html).

Open `sites.pdf` or `sites.pse` from the chosen structure's directory. Keep
the run, the prepared reference catalog, and its resource cache for replay.
The output's `reference_catalog.json` also retains the selected references
and structure inputs for `--offline` replay with the same alignment, split,
and policy. Pass the same sites TSV if you chose a subset.
