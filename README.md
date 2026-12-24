# PhenoRadar

[![PyPI](https://img.shields.io/pypi/v/phenoradar.svg)](https://pypi.org/project/phenoradar/) [![CI](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml)

PhenoRadar predicts binary traits from gene expression, amino-acid alignments,
or both. It learns from species with known trait states and scores species
whose trait states are unknown. Cross-validation can hold out entire clades
to measure how well predictions transfer, and the fitted models identify
orthogroups or residues that contribute to the predictions.

## Example

With Python 3.12 or later, run the example in an empty directory. It generates
synthetic expression data, evaluates the model on held-out blocks, and predicts
trait states for unlabeled samples.

```bash
python -m pip install phenoradar
phenoradar dataset
cd demo
phenoradar run -c config.yml --execution-stage full_run
```

The last command prints the run directory. Open
`cv/figures/performance_metrics.pdf` for the cross-validation results and
`inference/tables/prediction_inference.tsv` for the unlabeled samples. The
`prob` column gives the predicted probability of state 1.

## Documentation

Use data prepared with [`phenoradar_prep`](https://github.com/mkrg01/phenoradar_prep)
or assemble the [input tables](docs/data-format.md) directly.

- [Training and prediction](docs/quickstart.md)
- [Amino-acid alignments and combined models](docs/amino-acid.md)
- [Configuration](docs/configuration.md)
- [Results](docs/output-artifacts.md)
- [Methods](docs/pipeline-details.md)
- [Prediction from phylogeny](docs/phylogenetic-imputation.md)

[Release notes](https://github.com/mkrg01/phenoradar/releases) · [License](LICENSE)
