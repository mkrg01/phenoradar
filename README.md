# PhenoRadar

[![PyPI](https://img.shields.io/pypi/v/phenoradar.svg)](https://pypi.org/project/phenoradar/) [![CI](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml)

PhenoRadar uses gene expression or amino-acid alignments to predict binary
traits in species where those traits are unknown. It evaluates performance on
held-out groups, such as phylogenetic blocks, and identifies the orthogroups
or residues that contribute to each prediction.

## Expression analysis example

This example uses synthetic expression profiles for 48 samples in six
cross-validation blocks. With Python 3.12 or later, run the following commands
in an empty directory.

```bash
pip install phenoradar
phenoradar dataset
cd demo
phenoradar run -c config.yml
```

Open `cv/figures/performance_metrics.pdf` in the new directory under `runs/`
to see performance on the held-out blocks. The
[refitting guide](docs/quickstart.md#refit-and-predict) shows how to predict
trait states for unclassified samples.

## Analysis with your own data

Start with the [training and prediction guide](docs/quickstart.md) using
[PhenoRadar Prep](https://github.com/mkrg01/phenoradar_prep) outputs or
[your own input tables](docs/data-format.md).
The [configuration guide](docs/configuration.md) covers analysis choices, and
the [output guide](docs/output-artifacts.md) explains how to interpret the results.

- [Methods](docs/pipeline-details.md)
- [Amino-acid alignments and combined models](docs/amino-acid.md)
- [Functional and cell-type reports](docs/functional-reports.md)
- [Prediction from phylogeny](docs/phylogenetic-imputation.md)
- [Mapping selected sites onto protein structures](docs/site-structure-annotation.md)

[Release notes](https://github.com/mkrg01/phenoradar/releases) · [License](LICENSE)
