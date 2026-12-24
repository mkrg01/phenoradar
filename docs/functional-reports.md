# Functional and cell-type reports

## Test functional categories

GO, KEGG, and MapMan reports test whether the OGs selected by expression or
amino-acid models are over-represented in functional categories. You can run
them on completed fits.

```bash
phenoradar go-enrichment runs/RUN_ID
phenoradar kegg-enrichment runs/RUN_ID --annotation-dir data/kegg
phenoradar mapman-enrichment runs/RUN_ID --annotation-dir data/mapman
```

Use the exact `dataset.orthodb_release` used to assign your OGs. The GO report
downloads annotations and the ontology release set in
`report.go_enrichment.ontology_release`. Pick a date from the
[GO ontology releases](https://github.com/geneontology/go-ontology/releases/).
Use the same PhenoRadar Prep analysis for KEGG and MapMan inputs. The KEGG
directory contains `og_kos.tsv`, `ko_modules.tsv`, and `ko_pathways.tsv`. The
MapMan directory contains the Mercator assignments, bin names, and provenance.

To produce a report during training, enable it under `report` in the run YAML.
For example, this tests the positive and negative coefficient groups separately
at depth 2 of the MapMan hierarchy.

```yaml
report:
  mapman_enrichment:
    enabled: true
    annotation_dir: data/mapman
    bin_depth: 2
    coefficient_groups: [positive, negative]
```

### Read the enrichment tests

Each fold and final fit has its own background of retained, annotated OGs.
Expression models select OGs by the sign of the mean coefficient. Amino-acid
models select an OG when any member of the fit has a nonzero residue coefficient
of the tested sign. The two sign groups can overlap in amino-acid mode, where
the default `[all]` tests their union. An OG counts once per category.
GO propagates annotations along `is_a` and `part_of`. KEGG tests module or pathway
membership. MapMan uses the requested bin depth.

The tests use one-sided hypergeometric P values with Benjamini–Hochberg
correction within each fit, coefficient group, and annotation collection.
`coverage.tsv` shows how many OGs had usable annotations. The `cv/` tables
report significant folds out of the folds tested for each category.
`final_refit/` holds final-model results. For MapMan, `mapman_enrichment/enrichment_summary.tsv`
contains the OG counts, fold enrichments, P values, and CV counts used in the
combined enrichment figure.

## Describe cell-type expression

Install the atlas reader and add a count atlas and gene-to-OG mapping
to the run.

```bash
pip install 'phenoradar[atlas]'
```

```yaml
report:
  cell_type_expression:
    enabled: true
    atlas:
      h5ad_path: atlas.h5ad
      gene_to_orthogroup_path: gene_to_orthogroup.tsv.gz
```

Use raw counts in the AnnData matrix `X` or specify a `counts_layer`.
The atlas can contain individual cells or pre-summed counts by cell type.
Gene IDs in `var_names` must match `gene_id` in the mapping, and cell-type
names go in `obs["cell_type"]` by default. The mapping has `gene_id` and
`orthogroup` columns. Set `cell_types` when you want a particular subset and
plotting order.

The heatmaps use counts per million (CPM) and per-OG z-scores across cell
types. CPM divides OG counts by the total library counts for the cell type.
The values behind the heatmaps are in `tables/cell_type/cell_type_expression.tsv`
under `cv/` for CV-only runs or `model/` for full runs.

Full expression and amino-acid runs can also test cell-type enrichment. For
each OG, divide its CPM in a cell type by its total CPM across cell types.
The test compares the average of these shares for the selected OGs with
50,000 same-size draws from model-input OGs expressed in the atlas.
Draws are without replacement. Expression-mode draws are uniform. In
amino-acid mode, the draw weights reflect the number of retained sites per OG.
OGs with selected residue coefficients of both signs can enter both sets
when signs are tested separately. One-sided empirical P values are Holm-adjusted
across cell types within each coefficient group. Look under `model/tables/cell_type/`
for the observed shares, null summaries, and P values.
