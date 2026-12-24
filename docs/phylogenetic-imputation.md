# Compare predictions with phylogeny

For expression and amino-acid models, `full_run` and `predict` can estimate the
trait from known labels and a tree using `nwkit asr`. The two probabilities
help identify unclassified samples with strong model support and low support
from the tree.

## Set up the comparison

Install the optional tree reader and make a compatible `nwkit` executable
available. This revision of nwkit is used in integration tests.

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

Use `input` with a dated tree that has valid lengths on all non-root branches.
Use `unit` for a taxonomy tree when you want one unit per branch.
The probabilities are conditional on the supplied tree and branch treatment.
Set `enabled: false` to skip this analysis. If the tree or an executable
is missing, check the warnings in `run_metadata.json`.

Observed labels come from the metadata. Reserved labeled test samples can
serve as phylogenetic references. Expression and amino-acid bundles save
observed references for later use by `predict`. Reference labels provided in
prediction metadata must agree with the bundle for shared samples.

## Read the comparison

Look under `inference/tables/`. `phylogenetic_comparison.tsv` gives the
model probability (`prob`), phylogenetic probability (`phylo_prob`),
and their signed difference for each unknown target. Targets without an
estimate retain `NA` and a status. The fitted ASR inputs and tool version are
saved under `inference/phylogenetic_imputation/`.

`phylogenetic_positive_candidates.tsv` lists accepted positive model
calls with a phylogenetic probability below 0.5. Start with
`model_vs_phylogenetic_probability.pdf` for all comparable targets and
`phylogenetic_positive_candidates.pdf` for the labeled positive quadrant.
