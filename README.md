<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

**PhenoRadar** helps discover previously unrecognized occurrences of a
trait across the tree of life.

The standard workflow uses [phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)
to prepare gene expression profiles or aligned protein sequences, together
with [trait labels and phylogenetic groups](docs/input-format.md#metadata-and-training-subsets).

PhenoRadar learns from molecular differences between related species with
and without the trait. Its [phylogenetically informed weighting scheme](docs/methods.md#cross-block-feature-weights)
emphasizes differences that recur across lineages when fitting a
regularized logistic regression model.

The resulting model highlights [informative orthogroups or amino acid sites](docs/methods.md#importance-and-enrichment)
and [predicts which species](docs/prediction.md#interpret-predictions)
in unexplored lineages may share the trait.

## Get started

1. [Install PhenoRadar](docs/install.md) on Linux or macOS.
2. Use **[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)**
   to prepare sample metadata, orthogroup expression tables and protein
   alignments from RNA-seq data.
3. [Configure and run your analysis](docs/quickstart.md#use-your-own-data)
   with the resulting [`run.json`](docs/input-format.md#read-a-phenoradar_prep-analysis)
   or [your own input files](docs/input-format.md).

[Run the examples](docs/quickstart.md) · [User guide](docs/guide.md) · [Methods](docs/methods.md) · [License](LICENSE)
