# Input data

Use the outputs from one PhenoRadar Prep analysis, or prepare tables with the
layout below. IDs must match across metadata, expression tables, alignments,
and trees. See the [sequence guide](amino-acid.md#inputs) for alignments and
sequence-level TPMs.

## Metadata TSV

Use one row per sample and a unique, nonempty identifier. With the default
column names, `species` holds the identifier and `C4` holds the trait state.
Use `0` or `1` for known states and leave the trait blank for unclassified
samples. Choose a split group for each eligible labeled sample.

```tsv
species	C4	block	family
sample1	0	block1	family1
sample2	1	block1	family1
sample3	0	block2	family2
sample4	1	block2	family2
sample5	0		family3
sample6			family3
```

For this table, the following settings hold out whole blocks and reserve
`sample5` as a labeled test sample.

```yaml
dataset:
  metadata:
    path: data/metadata.tsv
    split_group_col: block
    contrast_group_col: block
  orthogroup_tpm:
    path: data/tpm.tsv.gz
```

A labeled sample with a blank group goes to the test set when the split and
contrast columns are the same. With a separate split column, fill in a group for
each eligible labeled sample. A blank trait marks an inference target regardless
of its group. Set `split.require_both_trait_states_per_group: true` to reserve
labeled groups that contain only one state. An optional `exclude_col` under
`dataset.metadata` removes flagged samples from every pool. Use `1`, `true`,
or `yes` to flag an exclusion.

The contrast group supplies paired comparisons for feature ranking.
The separate `summary_group_col` can use a taxonomic field such as `family`
for grouped results. During `predict`, a metadata table can contain just the
sample IDs to score.

## Expression TSV

Set `dataset.orthogroup_tpm.path` to a long-format TSV or a gzip-compressed TSV.
Each row gives the transcripts per million (TPM) for one sample and orthogroup (OG).
Here are the first few rows of an example.

```tsv
species	orthogroup	tpm
sample1	OG1	12.0
sample1	OG2	0.5
sample2	OG1	2.0
sample2	OG2	3.2
```

Supply finite, nonnegative TPMs. An expression `run` needs TPM rows for
every eligible metadata sample, including the test and inference sets.
`predict` needs rows for every requested target. The reader validates duplicate
sample–OG rows individually, then sums them. An absent sample–OG combination
is zero by default. Leave its row out if it should be treated as missing under the
[neutral expression policy](configuration.md#missing-expression).
TPM cells in rows that are present require a number.

If your files use other headers, set `sample_id_col` in the affected input,
`trait_state_col` in metadata, and `orthogroup_col` or `value_col` in
`dataset.orthogroup_tpm` as needed. Column mappings in the
[expression template](../config_expression.yml) show where these settings go.

## Tree and orthogroup names

Set `dataset.tree_path` to a Newick tree with tip labels matching the sample IDs.
Tree figures show the matching tips. [Phylogenetic imputation](phylogenetic-imputation.md)
also needs a rooted tree with known-trait references.

Set `dataset.orthodb_release` to the release used to assign your OGs, for example
`v12.2`. PhenoRadar fetches the matching annotation archive for feature labels.
For offline use, put the official archive in `~/.cache/phenoradar/orthodb/` or
the equivalent directory under `XDG_CACHE_HOME`. The filename for `v12.2` is
`odb12v2_OGs.tab.gz`.
