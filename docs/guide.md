# PhenoRadar user guide

Start with the [two runnable examples](quickstart.md). For an earlier
Python analysis, follow the [v0.10.0 migration guide](migration.md).

| Task | Guide |
|---|---|
| Supply metadata, TPM or aligned FASTA | [Input formats](input-format.md) and [phenoradar_prep imports](input-format.md#read-a-phenoradar_prep-analysis) |
| Define training groups, holdouts and learning curves | [Training and model selection](configuration.md) |
| Check a fit, export a table or resume a run | [Results and saved runs](outputs.md) |
| Score new samples and check sensitivity to individual blocks | [Predictions](prediction.md) |
| Compare and combine two matched full runs | [Combined predictions](combine.md) |
| Adjust labels and colors or redraw a figure | [Figures and group profiles](figures.md) |
| Test functional annotations and cell types | [Enrichment](enrichment.md) |
| Infer ancestral states and plot a species tree | [Phylogeny](phylogeny.md) |
| Map sites to reference structures and draw them with PyMOL | [Protein structures](structures.md) |
| Describe the analysis in a manuscript | [Statistical methods](methods.md) |
| Choose solvers or manage memory and disk caches | [Implementation notes](implementation.md) |

The training templates fit one Weighted Elastic Net condition. Inner
cross-validation compares Ridge, intermediate Elastic Net models and
LASSO on the same folds. A custom condition with no `regularization`
field uses Ridge. See [conditions and penalties](configuration.md#conditions-and-penalties)
before editing the templates.

[Project overview](../README.md)
