# PhenoRadar

[![PyPI](https://img.shields.io/pypi/v/phenoradar.svg)](https://pypi.org/project/phenoradar/) [![CI](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml)

PhenoRadar learns molecular signatures of a trait from RNA-seq data and uses
them to predict which other species may share it.
The companion pipeline
[`phenoradar_prep`](https://github.com/mkrg01/phenoradar_prep) prepares the
input datasets for cross-species comparisons.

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

- [Training and prediction](docs/quickstart.md)
- [Input formats](docs/data-format.md)
- [Amino-acid alignments and combined models](docs/amino-acid.md)
- [Configuration](docs/configuration.md)
- [Results](docs/output-artifacts.md)
- [Methods](docs/pipeline-details.md)
- [Prediction from phylogeny](docs/phylogenetic-imputation.md)

[Release notes](https://github.com/mkrg01/phenoradar/releases) · [License](LICENSE)
