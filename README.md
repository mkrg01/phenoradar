<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

<p align="center">
  <a href="https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush"><img src="https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push" alt="CI on main"></a>
  <a href="https://github.com/mkrg01/phenoradar/releases/latest"><img src="https://img.shields.io/github/v/release/mkrg01/phenoradar?label=Release&amp;color=34688C" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/mkrg01/phenoradar?label=License&amp;color=64748B" alt="License"></a>
</p>

**PhenoRadar** uses RNA-seq data to search for hidden phenotypes.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/workflow-compact.svg">
  <img src="docs/images/workflow.svg" alt="PhenoRadar learns recurring patterns across lineages from gene expression, amino acid alignments, or both, then predicts trait probabilities for three species with unknown trait states.">
</picture>

Public archives hold RNA-seq data for many species. These data can be
reused to investigate traits that were not the focus of the original studies.
[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep) converts
archived RNA-seq reads into gene expression profiles and aligned protein
sequences. PhenoRadar can use these inputs [separately or together](docs/combine.md).

Within each phylogenetic group, PhenoRadar compares species with and
without the trait. It fits a regularized logistic regression model using
a [weighting scheme](docs/methods.md#cross-block-feature-weights) that
emphasizes molecular differences that recur across lineages.

The model ranks [orthogroups or amino acid sites by their predictive importance](docs/methods.md#importance-and-enrichment).
For each species, it [estimates the probability that the trait is present](docs/prediction.md),
even in lineages where the trait has not yet been reported.

## Getting started

1. Use **[phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)**
   to prepare orthogroup expression tables, protein alignments and
   [sample metadata](docs/input-format.md#metadata-and-training-subsets)
   with known trait labels and phylogenetic groups.
2. [Install PhenoRadar](docs/install.md) on Linux or macOS.
3. [Configure and run your analysis](docs/quickstart.md#use-your-own-data)
   with the resulting [`run.json`](docs/input-format.md#read-a-phenoradar_prep-analysis)
   or [your own input files](docs/input-format.md).

[Run the examples](docs/quickstart.md) · [User guide](docs/guide.md) · [Methods](docs/methods.md) · [License](LICENSE)
