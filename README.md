# phenoradar

[![CI](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mkrg01/phenoradar/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/phenoradar.svg)](https://pypi.org/project/phenoradar/) [![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/) [![License](https://img.shields.io/github/license/mkrg01/phenoradar.svg)](LICENSE)

PhenoRadar looks for gene expression patterns that distinguish species with a
trait from those without it. It uses those patterns to estimate how likely
other species are to have the trait. The quickstart uses C4 photosynthesis in
plants as an example.

Use [phenoradar_prep](https://github.com/mkrg01/phenoradar_prep) to prepare the
species metadata and expression tables.

For prediction from orthogroup amino-acid alignments, alone or jointly with
expression, see [amino-acid and combined modes](docs/amino-acid.md).
The [amino-acid example](config_amino_acid.yml) uses TPM-weighted residue frequencies.

## Quickstart

Requires Python 3.12+.

```bash
pip install phenoradar
phenoradar dataset
phenoradar config --out demo.yml
phenoradar run -c demo.yml
```

This runs CV on the bundled example data and saves results under `runs/`.

## Documentation

- [Quickstart](docs/quickstart.md): own data, model export, and prediction.
- [Configuration](docs/configuration.md): settings, defaults, and condition comparisons.
- [Outputs and interpretation](docs/output-artifacts.md): results and how to read them.
- [All guides](docs/README.md): input formats, CLI, methods, and optional features.
- [Release notes](https://github.com/mkrg01/phenoradar/releases)
