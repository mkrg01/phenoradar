<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

**PhenoRadar** predicts binary traits across species using gene expression
profiles or aligned protein sequences. For each training species, provide
its [observed trait state and phylogenetic group](docs/input-format.md#metadata-and-training-subsets).

PhenoRadar fits a regularized logistic regression model. Within each
lineage, it compares species with and without the trait. By default,
expression or sequence differences that recur across lineages
[receive more weight](docs/methods.md#cross-block-feature-weights).

The [feature rankings](docs/methods.md#importance-and-enrichment) highlight
the orthogroups or amino acid sites most predictive of the trait. For
species with unknown phenotypes, PhenoRadar estimates the probability
that the trait is present and can show [which features contributed to
each prediction](docs/prediction.md#interpret-predictions).

## Get started

1. [Install PhenoRadar](docs/install.md) on Linux or macOS.
2. Use **[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)**
   to prepare sample metadata, orthogroup expression tables and protein
   alignments from RNA-seq data.
3. [Configure and run your analysis](docs/quickstart.md#use-your-own-data)
   with the resulting [`run.json`](docs/input-format.md#read-a-phenoradar_prep-analysis)
   or [your own input files](docs/input-format.md).

[Run the examples](docs/quickstart.md) · [User guide](docs/guide.md) · [Methods](docs/methods.md) · [License](LICENSE)
