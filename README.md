<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

**PhenoRadar** predicts binary traits across species using gene expression
profiles or aligned protein sequences. It can also identify which orthogroups
or amino acid sites [contribute most to each prediction](docs/prediction.md#interpret-predictions).

During training, PhenoRadar compares related species with and without the
trait. By default, it [gives more weight](docs/methods.md#cross-block-feature-weights)
to differences that recur across lineages. For species with unknown
phenotypes, the model estimates the probability that the trait is present.

## Get started

1. [Install PhenoRadar](docs/install.md) on Linux or macOS.
2. Use **[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)**
   to prepare sample metadata, orthogroup expression tables and protein
   alignments from RNA-seq data.
3. [Configure and run your analysis](docs/quickstart.md#use-your-own-data)
   with the resulting [`run.json`](docs/input-format.md#read-a-phenoradar_prep-analysis)
   or [your own input files](docs/input-format.md).

[Run the examples](docs/quickstart.md) · [User guide](docs/guide.md) · [Methods](docs/methods.md) · [License](LICENSE)
