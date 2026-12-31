<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

**PhenoRadar** uses gene expression or aligned protein sequences to predict
the presence or absence of a trait across species. The predictions can help
you decide which species to phenotype next.

During **training**, PhenoRadar compares related species with and without
the trait. By default, it gives [more weight](docs/methods.md#cross-block-feature-weights)
to differences that recur across lineages. It holds out one lineage at a
time to test how well the model generalizes.

For **prediction**, supply the same type of data for species with unknown
trait states. The model estimates the probability that each species has
the trait. You can [inspect the contributions](docs/prediction.md#interpret-predictions)
of individual orthogroups and, optionally, amino acid sites.

## Get started

1. [Install PhenoRadar](docs/install.md) on Linux or macOS.
2. Use **[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)**
   to prepare sample metadata, orthogroup expression tables and protein
   alignments from RNA-seq data.
3. [Configure and run your analysis](docs/quickstart.md#use-your-own-data)
   with the resulting [`run.json`](docs/input-format.md#read-a-phenoradar_prep-analysis)
   or [your own input files](docs/input-format.md).

[Run the examples](docs/quickstart.md) · [User guide](docs/guide.md) · [Methods](docs/methods.md) · [License](LICENSE)
