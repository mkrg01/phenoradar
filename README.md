# PhenoRadar

[![PyPI](https://img.shields.io/pypi/v/phenoradar.svg)](https://pypi.org/project/phenoradar/) [![CI](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml)

PhenoRadar uses gene expression or amino-acid alignments to predict binary
traits across species. It evaluates predictions on held-out groups, such as
phylogenetic blocks, and ranks the orthogroups or residues that contributed to
each prediction.

## Try it

With Python 3.12 or later, run these commands in an empty directory.

```bash
pip install phenoradar
phenoradar dataset
phenoradar config --out demo.yml
phenoradar run -c demo.yml
```

The example uses leaf RNA-seq data from plants with C₃ or C₄ photosynthesis.
Open `cv/figures/performance_metrics.pdf` in the new run under `runs/` to see
performance by held-out group.

## Use your data

The [training and prediction guide](docs/quickstart.md) starts with
[PhenoRadar Prep](https://github.com/mkrg01/phenoradar_prep) outputs.
You can also [supply your own tables](docs/data-format.md).
See how to [set up an analysis](docs/configuration.md),
[read the results](docs/output-artifacts.md), or [check the methods](docs/pipeline-details.md).

- [Amino-acid alignments and combined models](docs/amino-acid.md)
- [Functional and cell-type reports](docs/functional-reports.md)
- [Prediction from phylogeny](docs/phylogenetic-imputation.md)
- [Mapping selected sites onto protein structures](docs/site-structure-annotation.md)

[Release notes](https://github.com/mkrg01/phenoradar/releases) · [License](LICENSE)
