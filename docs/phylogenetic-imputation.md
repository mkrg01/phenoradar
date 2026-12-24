# Compare predictions with phylogeny

Compare expression- or sequence-based predictions with an estimate from the
tree and known trait states. A sample with a high model probability and a
low tree-based probability is a candidate for follow-up. The report is
available in expression and amino-acid runs during `full_run` or `predict`.

## Set up the comparison

Install the optional tree reader and make `nwkit` available on `PATH`. The
command below installs the revision used in integration tests.

```bash
pip install 'phenoradar[phylogeny]'
pip install 'nwkit @ git+https://github.com/kfuku52/nwkit.git@76b7a1725072cb51a58c8ad43182fd5529d1b39f'
```

Set `dataset.tree_path` to a rooted Newick tree containing the targets and
the observed references. By default, the comparison uses the input branch
lengths, the equal-rates model (`ER`), and an equal root prior.

```yaml
dataset:
  tree_path: data/species_tree.dated.nwk
report:
  phylogenetic_imputation:
    enabled: true
    branch_length_mode: input
```

The `input` mode uses the supplied branch lengths, for example from a
time-calibrated tree. The `unit` mode gives every branch the same length.
Check `run_metadata.json` if the report is missing.

Observed labels come from the metadata. Reserved labeled test samples can
serve as phylogenetic references. Expression and amino-acid bundles save
observed references for later use by `predict`. Reference labels provided in
prediction metadata must agree with the bundle for shared samples.

## Read the comparison

In `inference/tables/phylogenetic_comparison.tsv`, compare `prob` (the fitted
model) and `phylo_prob` (the estimate from the tree). A missing estimate is
recorded as `NA` alongside its status. The inputs to `nwkit asr` and its
version are in `inference/phylogenetic_imputation/`.

`phylogenetic_positive_candidates.tsv` lists model calls of state 1 that pass
any abstention rule and have a tree-based probability below 0.5.
`model_vs_phylogenetic_probability.pdf` shows all comparable targets.
`phylogenetic_positive_candidates.pdf` labels those candidates.
