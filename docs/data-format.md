# Input formats

Use the same sample IDs in the metadata, expression tables, alignments, and
tree. [`phenoradar_prep`](https://github.com/mkrg01/phenoradar_prep) can prepare
these files. For protein FASTA files and sequence-level TPMs, see the
[alignment formats](amino-acid.md#inputs).

## Metadata TSV

Use one row per sample with a unique ID. A trait value of `0` or `1` gives a
known state. An empty trait field identifies a sample to predict.

```tsv
species	trait	block	family
sample1	0	block1	family1
sample2	1	block1	family1
sample3	0	block2	family2
sample4	1	block2	family2
sample5	0		family3
sample6			family3
```

```yaml
dataset:
  metadata:
    path: data/metadata.tsv
    trait_state_col: trait
    split_group_col: block
    contrast_group_col: block
  orthogroup_tpm:
    path: data/tpm.tsv.gz
```

Leave-one-group-out validation holds out `block1` and `block2` in turn.
Because the split and contrast columns are both `block`, the labeled sample
with an empty block (`sample5`) goes to the separate test set. The unlabeled
`sample6` is an inference target. If the group columns differ, labeled
samples need a split group. Set `split.require_both_trait_states_per_group: true` to reserve
single-state groups for the test set. To remove samples from all stages,
specify a metadata column in `exclude_col` and flag them with `1`, `true`, or
`yes`.

For a saved-model `predict` run, the metadata can contain just sample IDs.

## Expression TSV

Supply a TSV or gzip-compressed TSV with one TPM value per sample and
orthogroup (OG). The first few rows might look like this.

```tsv
species	orthogroup	tpm
sample1	OG1	12.0
sample1	OG2	0.5
sample2	OG1	2.0
sample2	OG2	3.2
```

TPM values must be finite and nonnegative. Every sample being trained on,
evaluated, or predicted needs expression data. PhenoRadar sums duplicate
sample–OG rows. Pairs absent from the table default to zero. If absence
indicates an unavailable measurement, see
[missing expression](configuration.md#missing-expression).

The [expression template](../config_expression.yml) shows how to map
different column names with `sample_id_col`, `orthogroup_col`, and
`value_col`.

## Tree and OrthoDB annotations

A Newick tree is optional. Its tip labels must match the sample IDs used in
tree-based reports. [Phylogenetic imputation](phylogenetic-imputation.md)
requires a rooted tree containing the targets and known-trait references.

For OG names in results, set `dataset.orthodb_release` to the release used
for assignment, such as `v12.2`. PhenoRadar downloads the corresponding
annotations. Use `null` to leave OGs unannotated. For offline runs, place
the archive in `~/.cache/phenoradar/orthodb/` or in `phenoradar/orthodb/`
under `XDG_CACHE_HOME`. The archive for `v12.2` is `odb12v2_OGs.tab.gz`.
